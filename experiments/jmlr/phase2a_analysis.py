"""Risk frontiers, paired cluster intervals and the five-feature own-v2 replay."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import chain
import time

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments import benchmark as B
from experiments.jmlr import phase1_replay as P
from experiments.jmlr import phase2_public as L
from kan_gate.gate import ADJUST_LR_MAX, CONTINUE_MAX
from kan_gate.reference_policy import decision_to_score

STRICT_PATIENCE = "Patience (min_delta 0)"


def risk_scale(risk: str) -> int:
    return 100 if risk == "premature_rate_pct" else 1


def frontier_areas(saved: L.Array, risks: L.Array, caps: L.Array) -> L.Array:
    """Average the savings envelope on the original 201-point cap grid."""
    order = np.argsort(risks, axis=1)
    ordered_risk = np.take_along_axis(risks, order, axis=1)
    ordered_saved = np.take_along_axis(saved, order, axis=1)
    envelope = np.maximum.accumulate(np.maximum(ordered_saved, 0), axis=1)
    gains = np.diff(envelope, axis=1, prepend=0)
    eligible_caps = len(caps) - np.searchsorted(caps + 1e-12, ordered_risk)
    return np.sum(gains * eligible_caps, axis=1) / len(caps)


def savings_at_cap(saved: L.Array, risks: L.Array, cap: float) -> L.Array:
    return np.max(np.where(risks <= cap + 1e-12, saved, 0), axis=1, initial=0)


def analyze_frontier_fix(cohort: L.Cohort | L.ReportTarget, policies: dict[str, L.Array], n_boot: int,
                         rule_settings: dict[str, list] | None = None, *, multi: bool = False) -> dict:
    boot = L.bootstrap(cohort, policies, n_boot)
    rule_settings = rule_settings or {}
    tuned_names = {L.tuned_policy(risk) for risk in L.RISKS}
    oracle = L.ORACLE if multi else L.GRID
    learned = [name for name in policies if name not in tuned_names and name not in rule_settings
               and name != oracle and len(policies[name]) == len(P.calibrated_settings())]
    headline = [name for name in learned if not (multi and ", tau=" in name)]
    means = {name: L.finite_mean(values, axis=1) for name, values in policies.items()}
    fixed = {}
    for name, values in policies.items():
        if name not in learned and len(values) != 1:
            continue
        i = P.THRESHOLDS.index(ADJUST_LR_MAX) if name in learned else 0
        fixed[name] = {
            **L.summarize(values[i]),
            "test_accuracy_drop_pp": float(means[name][i, 5]),
            "capped_val_regret_pct": float(means[name][i, 6]),
            "premature_rate_pct": float(100 * means[name][i, 3]),
            "ci95": {metric: L.interval(boot[name][:, i, j])
                     for j, metric in enumerate(L.METRICS)
                     if metric not in ("premature_rate", "test_premature_rate")},
        }
        fixed[name]["ci95"]["premature_rate_pct"] = L.interval(100 * boot[name][:, i, 3])

    report, p_values = {}, {}
    for risk, (metric, max_cap) in L.RISKS.items():
        scale = risk_scale(risk)
        caps = np.linspace(0, max_cap, 201)
        reference = L.tuned_policy(risk)
        methods, areas = {}, {}
        comparable = np.isfinite(policies[L.FULL][0, :, metric])
        risk_means, risk_boot = means, boot
        index = metric
        if multi and risk == "test_accuracy_drop_pp":
            comparable &= cohort.complete_test_accuracy
            if comparable.any():
                eligible = np.flatnonzero(comparable)
                reduced = {name: values[:, eligible][:, :, [0, metric]]
                           for name, values in policies.items() if name not in tuned_names or name == reference}
                risk_means = {name: L.finite_mean(values, axis=1) for name, values in reduced.items()}
                risk_boot = L.bootstrap(L.restrict_target(cohort, eligible), reduced, n_boot)
                index = 1
        if multi and not comparable.any():
            report[risk] = {"cap_range": [0, max_cap], "eligible_curves": 0,
                            "unavailable": "No target curves with evaluable risk"}
            continue
        cap_points = (0, max_cap / 4, max_cap / 2, max_cap)
        matched_boot = {}
        for name, values in policies.items():
            if name in tuned_names and name != reference:
                continue
            # An eligible policy must supply a risk for every evaluable full-control curve.
            valid = np.isfinite(values[:, comparable, metric]).all(axis=1)
            avg = risk_means[name]
            valid &= np.isfinite(avg[:, index])
            saved = avg[valid, 0][None]
            risks = avg[valid, index][None] * scale
            bs = risk_boot[name][:, valid, 0]
            br = risk_boot[name][:, valid, index] * scale
            previous = np.flatnonzero(valid) < (len(P.THRESHOLDS) if name in learned else len(values))
            extended_area = frontier_areas(saved, risks, caps)[0]
            old_area = frontier_areas(saved[:, previous], risks[:, previous], caps)[0]
            area_boot = frontier_areas(bs, br, caps)
            old_boot = frontier_areas(bs[:, previous], br[:, previous], caps)
            if name == reference:
                settings = (L.TUNE_BUDGETS * max_cap).tolist()
            elif name == oracle:
                settings = L.PATIENCE
            elif name in learned:
                settings = P.calibrated_settings()
            else:
                settings = rule_settings.get(name, ["fixed"])
            methods[name] = {
                "old_grid_area": float(old_area),
                "old_grid_area_ci95": L.interval(old_boot),
                "extended_grid_area": float(extended_area),
                "extended_grid_area_ci95": L.interval(area_boot),
                "grid_extension_gain_ci95": L.interval(area_boot - old_boot),
                "points": [{"setting": setting, "saved_pct": float(row[0]), "risk": float(row[index] * scale),
                            "frontier_eligible": bool(ok)}
                           for setting, row, ok in zip(settings, avg, valid, strict=True)],
                "max_saved_at_caps": {
                    f"{cap:g}": {
                        "old_grid": float(savings_at_cap(saved[:, previous], risks[:, previous], cap)[0]),
                        "extended_grid": float(savings_at_cap(saved, risks, cap)[0]),
                        "extended_grid_ci95": L.interval(savings_at_cap(bs, br, cap)),
                    }
                    for cap in cap_points
                },
            }
            areas[name] = area_boot
            if multi and name in (P.KAN_H, L.tau_policy(P.KAN_H), P.KAN_R):
                matched_boot[name] = {f"{cap:g}": savings_at_cap(bs, br, cap) for cap in cap_points}
        for name, row in methods.items():
            for baseline in (reference, oracle):
                delta = row["extended_grid_area"] - methods[baseline]["extended_grid_area"]
                draws = areas[name] - areas[baseline]
                comparison = {"difference": delta, "ci95": L.interval(draws)}
                row.setdefault("paired_area_differences", {})[baseline] = comparison
                if multi and name in learned and baseline == reference:
                    # Center paired bootstrap differences at the observed contrast
                    # to approximate its two-sided null distribution.
                    finite = draws[np.isfinite(draws)]
                    p = (1 + np.count_nonzero(np.abs(finite - delta) >= abs(delta) - 1e-12)) / (len(finite) + 1)
                    comparison["p"] = p
                    p_values[risk, name] = p
        ranked = sorted(methods, key=lambda name: (-methods[name]["extended_grid_area"], name))
        report[risk] = {
            "cap_range": [0, max_cap], "tuned_patience": reference, "learned_methods": learned,
            "area_rank": ranked, "best_learned": next(name for name in ranked if name in headline),
            "methods": methods,
        }
        if multi:
            report[risk]["eligible_curves"] = int(comparable.sum())
            report[risk]["kan_hindsight_minus_rule"] = {
                name: {
                    "area_difference": methods[name]["extended_grid_area"] - methods[P.KAN_R]["extended_grid_area"],
                    "ci95": L.interval(areas[name] - areas[P.KAN_R]),
                    "matched_caps": {
                        cap: {
                            "difference": methods[name]["max_saved_at_caps"][cap]["extended_grid"]
                            - methods[P.KAN_R]["max_saved_at_caps"][cap]["extended_grid"],
                            "ci95": L.interval(draws - matched_boot[P.KAN_R][cap]),
                        }
                        for cap, draws in matched_boot[name].items()
                    },
                }
                for name in (P.KAN_H, L.tau_policy(P.KAN_H)) if name in matched_boot
            }
    for (risk, name), p in P.holm(p_values).items():
        reference = L.tuned_policy(risk)
        report[risk]["methods"][name]["paired_area_differences"][reference]["p_holm"] = p
    return {"frontiers": report, "operating_points": fixed}


def phase1_fold(groups: dict[str, list[dict]], cohort: L.Cohort, held_out: str,
                seed: int | None, n_seeds: int) -> tuple[L.Indices, dict[str, L.Array], dict]:
    torch.set_num_threads(1)
    runs = list(chain.from_iterable(groups.values()))
    if seed is None:
        train = np.concatenate([ix for w, ix in cohort.groups.items() if w != held_out])
        test = cohort.groups[held_out]
    else:
        ix = cohort.groups[held_out]
        held_out_seed = np.array([runs[i]["seed"] == seed for i in ix])
        train, test = ix[~held_out_seed], ix[held_out_seed]
    # Match benchmark.load_runs ordering before the seed-dependent fit split.
    group_order = {name: i for i, name in enumerate(groups)}
    train_runs = sorted((runs[i] for i in train),
                        key=lambda r: (group_order[r["workload"]], r["seed"], r["lr"], r["batch_size"]))
    test_runs = [runs[i] for i in test]
    thresholds: dict[str, list[list[float]]] = {}
    with threadpool_limits(limits=1):
        traces, model_info = P.split_traces(train_runs, test_runs, B.TAU, range(n_seeds),
                                            source_thresholds=thresholds)
    policies, choices = L.patience_folds(cohort, cohort, train, test, robust=True)
    for name, seed_traces in traces.items():
        policies[name] = np.mean([
            L.replay(cohort, test, np.concatenate([trace[cohort.ids[i]] for i in test]), levels)
            for trace, levels in zip(seed_traces, thresholds[name], strict=True)
        ], axis=0)
    families = [P.rule_families(run) for run in test_runs]
    settings = {name: list(params) for name, params in families[0].items() if name != "Patience x min_delta"}
    for name, levels in settings.items():
        stops = np.array([[family[name][setting] for family in families] for setting in levels])
        policies[name] = L.policy_outcomes(cohort, test, stops)
    median_stops = np.array([B.stop_median(run, [r for r in groups[held_out] if r["seed"] != run["seed"]])
                             for run in test_runs])
    policies[L.MEDIAN] = L.policy_outcomes(cohort, test, median_stops)[None]
    return test, policies, {"calibrated_thresholds": thresholds, "patience_choices": choices,
                            "models": model_info, "rule_settings": settings}


def own_replay(groups: dict[str, list[dict]], cohort: L.Cohort, n_seeds: int,
               n_boot: int, workers: int = 5) -> dict:
    for run in chain.from_iterable(groups.values()):
        run["points"] = B.decision_points(run["val_loss"], run["grad_norm"], tolerance=B.TAU)
        run["X"] = np.asarray([[point["features"][name] for name in P.FEATURE_NAMES]
                               for point in run["points"]], dtype=np.float32)
    print(f"Replaying own v2 via Phase 1 with all five features and {n_seeds} KAN seeds", flush=True)
    started = time.perf_counter()
    summaries = {}
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for protocol in ("lowo", "within"):
            folds = [(w, None) for w in groups] if protocol == "lowo" else [
                (w, seed) for w, runs in groups.items() for seed in sorted({r["seed"] for r in runs})
            ]
            tasks = {executor.submit(phase1_fold, groups, cohort, w, seed, n_seeds): (w, seed)
                     for w, seed in folds}
            results: dict[str, L.Array] = {}
            metadata = {}
            settings = {}
            for task in as_completed(tasks):
                workload, seed = tasks[task]
                test, policies, info = task.result()
                settings = info.pop("rule_settings")
                for name, values in policies.items():
                    if name not in results:
                        results[name] = np.full((len(values), len(cohort.ids), len(L.METRICS)), np.nan)
                    results[name][:, test] = values
                tag = workload if seed is None else f"{workload}/seed{seed}"
                metadata[tag] = info
                print(f"[{time.perf_counter() - started:7.1f}s] Phase 1 own v2/{protocol}/{tag} done",
                      flush=True)
            summary = analyze_frontier_fix(cohort, dict(sorted(results.items())), n_boot, settings)
            summary["folds"] = dict(sorted(metadata.items()))
            summaries[protocol] = summary
    return summaries


def label_statistics(labels: L.Array, val_regret: L.Array) -> dict:
    valid = np.isfinite(labels)
    stop = valid & (labels >= ADJUST_LR_MAX)
    adjust = valid & (labels >= CONTINUE_MAX) & ~stop
    count = int(valid.sum())
    return {
        "decision_points": count,
        "continue_count": int((valid & ~adjust & ~stop).sum()),
        "adjust_count": int(adjust.sum()),
        "stop_count": int(stop.sum()),
        "stop_pct": float(100 * stop.sum() / count) if count else None,
        "has_stop_label_curves": int(stop.any(axis=1).sum()),
        "premature_stop_labels": int((stop & (val_regret > 100 * B.REGRET_FAIL)).sum()),
        "zero_labels": int((valid & (labels == 0)).sum()),
        "hundred_labels": int((valid & (labels == 100)).sum()),
    }


def label_diagnostics(groups: dict[str, list[dict]], cohort: L.Cohort, own: bool) -> dict:
    runs = list(chain.from_iterable(groups.values()))
    best_epoch = np.array([next(i for i, v in enumerate(run["val_loss"], start=1)
                                if v == cohort.prefix_best[j, -1]) for j, run in enumerate(runs)])
    regret = cohort.outcomes[:, cohort.checks - 1, 1]
    labels = {"hindsight_5pct": cohort.y, **dict(zip(L.MODES, cohort.rule_y, strict=True))}
    if own:
        labels["phase1_five_feature_rule"] = np.array([
            [decision_to_score(P.reference_decision(point["features"])) for point in run["points"]]
            for run in runs
        ])
    for tau in L.HINDSIGHT_TAUS:
        labels.setdefault(f"hindsight_{100 * tau:g}pct", 100 * np.clip(1 - cohort.remaining_gain / tau, 0, 1))

    def describe(selection: L.Indices) -> dict:
        return {"curves": len(selection), "labels": {
            name: label_statistics(values[selection], regret[selection]) for name, values in labels.items()
        }}

    p8stop = cohort.patience[L.PATIENCE.index((8, 0.0))]
    p8 = L.policy_outcomes(cohort, np.arange(len(runs)), p8stop)[:, 1]
    top = np.argsort(p8)[-10:][::-1]
    return {
        "all": describe(np.arange(len(runs))),
        "best_after_epoch_40": describe(np.flatnonzero(best_epoch > 40)),
        "best_in_final_fifth": describe(np.flatnonzero(best_epoch > 0.8 * cohort.budget)),
        "by_workload": {name: describe(indices) for name, indices in cohort.groups.items()},
        "patience_8_tail": {
            "mean_pct": float(np.mean(p8)), "median_pct": float(np.median(p8)),
            "p99_pct": float(np.percentile(p8, 99)), "max_pct": float(np.max(p8)),
            "top_10_fraction_of_sum": float(p8[top].sum() / p8.sum()) if p8.sum() else None,
            "top_10": [{"run_id": cohort.ids[i], "regret_pct": float(p8[i])} for i in top],
        },
    }


def finish_report(result: dict, public_groups: dict[str, list[dict]], own_groups: dict[str, list[dict]],
                  public: L.Cohort, own: L.Cohort, n_seeds: int, n_boot: int) -> None:
    result["config"].update({
        "fixed_grid_tail": P.TAIL_THRESHOLDS, "training_score_percentiles": P.SCORE_PERCENTILES,
        "no_stop_threshold": P.NO_STOP_THRESHOLD,
        "own_v2_five_feature_gates_refit": True,
        "risk_cap_ranges": {risk: [0, cap] for risk, (_, cap) in L.RISKS.items()},
        "test_accuracy_drop": "Signed percentage-point drop versus the full-budget validation-selected checkpoint",
        "val_regret_clip_pct": 10,
        "patience_tuning": "21 source caps per risk, inclusive endpoints; maximize source saved epochs",
        "tau_sweep": list(L.HINDSIGHT_TAUS),
        "tau_selection": "Maximize calibrated mean-validation-regret area on source replay, tie to smaller tau",
    })
    result["phase1_own_v2"] = own_replay(own_groups, own, n_seeds, n_boot)
    result["diagnostics"] = {
        "lcbench": label_diagnostics(public_groups, public, own=False),
        "own_v2": label_diagnostics(own_groups, own, own=True),
    }
    variants = [(f"{protocol}/{mode}", report)
                for protocol, reports in result["protocols"].items() for mode, report in reports.items()]
    variants.extend((f"phase1_own_v2/{protocol}", report)
                    for protocol, report in result["phase1_own_v2"].items())
    for variant, report in variants:
        for risk, frontier in report["frontiers"].items():
            name = frontier["best_learned"]
            method = frontier["methods"][name]
            tuned = frontier["tuned_patience"]
            contrast = method["paired_area_differences"][tuned]
            print(f"{variant}/{risk}: leader={frontier['area_rank'][0]}; {name} "
                  f"{method['old_grid_area']:.6f} -> {method['extended_grid_area']:.6f}; "
                  f"minus tuned patience {contrast['difference']:+.6f} [95% CI {contrast['ci95']}]",
                  flush=True)
