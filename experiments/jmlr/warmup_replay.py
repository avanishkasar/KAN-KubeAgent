"""Replay the frozen fractional warm-up control on dense LOBO traces."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from itertools import product
from pathlib import Path
from typing import Callable, TypeVar

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from experiments import benchmark as B
from experiments.jmlr import phase2_public as L
from experiments.jmlr import phase2c as C
from experiments.jmlr import thinning_replay as T
from experiments.jmlr.fixedcap_common_risk import CAPPED_REGRET, best_savings
from experiments.jmlr.fixedcap_pd1_source_menu import INPUTS, LABELS, ORIGINAL, SOURCE, matched_grid
from experiments.jmlr.fixedcap_pd1_test_coverage import RISK_SCALE
from experiments.jmlr.fixedcap_resource_replay import clock_for
from experiments.jmlr.fixedcap_testacc import DROP, SAVED
from experiments.jmlr.fixedcap_weighting import Setting
from experiments.jmlr.operating_points import RESULTS_DIR, RISKS

PLAN_COMMIT = "194f940"
COUNTS = tuple(range(1, 21))
WARMUP_PCT = (0, 5, 10, 20, 30, 40, 50)
DELTAS = tuple(sorted({delta for _, delta in L.PATIENCE}))
GRID = list(product(COUNTS, (pct / 100 for pct in WARMUP_PCT), DELTAS))
WARMUP = "warmup"
POLICIES = {WARMUP: "Warm-up count", **LABELS}
NAMES = {"lcbench": "LCBench", "pd1": "PD1"}
CEILINGS = {"lcbench": 0.005, "pd1": 0.25}
EXTRA = {
    "wide": ("Wide fixed-count", "phase2c_widepat.json", C.PAT, "Every logged evaluation"),
    "ebm": ("Additive EBM", "phase2c_paired_both.json", L.EBM,
            f"Every {B.DEFAULT_CHECK_EVERY} evaluations from evaluation {B.DEFAULT_FIRST_CHECK}, "
            "before the final evaluation"),
}
SOURCE_REPORT = "fixedcap_pd1_source_menu.json"
OUTPUT = RESULTS_DIR / "warmup_replay.json"
REPORT = RESULTS_DIR / "figures" / "warmup_replay.md"
CACHE = RESULTS_DIR / "__pycache__" / "warmup_replay"
Result = TypeVar("Result")


def warmup_stops(loss: list[float]) -> L.Indices:
    """Track the regular patience state through the warm-up, including every reset."""
    budget = len(loss)
    deadlines = [(pct * budget + 99) // 100 for pct in WARMUP_PCT]
    stops = np.empty((len(COUNTS), len(deadlines), len(DELTAS)), dtype=np.int64)
    for d, delta in enumerate(DELTAS):
        since = np.zeros(budget, dtype=np.int64)
        best, count = loss[0], 0
        for index in range(1, budget):
            if loss[index] < best * (1 - delta):
                best, count = loss[index], 0
            else:
                count += 1
            since[index] = count
        for w, deadline in enumerate(deadlines):
            start = max(0, deadline - 1)
            # First passage in this suffix. A reset can postpone the stop beyond the deadline.
            maximum = np.maximum.accumulate(since[start:])
            hits = start + 1 + np.searchsorted(maximum, COUNTS)
            stops[:, w, d] = np.minimum(hits, budget)
    return stops


def get_grids(
    archives: dict[str, dict], groups: dict[str, list[dict]], folds: dict[str, list[C.PanelFold]],
) -> dict[str, dict[str, list[Setting]]]:
    primary = {name: [tuple(s) for s in archives[name]["config"]["patience_grid"]] for name in INPUTS}
    horizons = {group: {len(run["val_loss"]) for run in runs} for group, runs in groups.items()}
    if primary[ORIGINAL] != matched_grid(sorted(set.union(*horizons.values()))):
        raise ValueError("Dense horizons do not reproduce the archive-wide menu")
    grids = {}
    for target in T.TARGETS:
        (_, source_groups, _), = folds[f"lobo/{target}"]
        grids[target] = {**primary, SOURCE: matched_grid(sorted(set.union(
            *(horizons[group] for group in source_groups)
        )))}
    return grids


def exceedances(rows: list[dict], policy: str, field: str, *, displayed: bool = False) -> dict[str, int]:
    return {
        risk: sum(row["policies"][policy][field] > row["source_cap_pct"]
                  for row in rows if row["risk"] == risk and (not displayed or row["displayed"]))
        for risk, _ in RISKS
    }


def verify_comparators(reference: T.Condition, archives: dict[str, dict]) -> None:
    T.verify_stride_one(reference, {name: archives[name] for name in INPUTS})
    prior = archives["source_report"]["panels"]
    dense_archive = archives["thinning"]["conditions"][0]
    if (dense_archive["stride"], dense_archive["offset"]) != (1, 0):
        raise ValueError("Expected a dense stride-one reference")
    for target, panel in reference["panels"].items():
        if panel != dense_archive["panels"][target]:
            raise ValueError(f"{target}: exact dense archive mismatch, including source-only")
        rows = [row for row in panel["rows"] if target == "pd1" or row["displayed"]]
        for current, expected in zip(rows, prior[target]["rows"], strict=True):
            for field in ("risk", "source_cap_pct", "displayed"):
                if current[field] != expected[field]:
                    raise ValueError(f"{target}: source-only report {field} mismatch")
            for name in LABELS:
                actual, stored = current["policies"][name], expected["policies"][name]
                if actual["setting"] != stored["setting"]:
                    raise ValueError(f"{target}/{name}: source-menu selection mismatch")
                # The source-menu report used a different reduction layout.
                fields = {"mean_per_run_saved_pct": "mean_per_run_saved_pct",
                          "dense_risk_pct": "realized_risk_pct"}
                if target == "pd1":
                    fields["total_steps_saved_pct"] = "total_steps_saved_pct"
                for field, archived in fields.items():
                    np.testing.assert_allclose(actual[field], stored[archived], atol=1e-12, rtol=0)
    lc_rows = reference["panels"]["lcbench"]["rows"]
    if any(row["policies"][SOURCE] != row["policies"][ORIGINAL] for row in lc_rows):
        raise ValueError("The LCBench matched-count selections or outcomes differ")
    pd1_rows = reference["panels"]["pd1"]["rows"]
    for policy, expected in {SOURCE: (19, 16), ORIGINAL: (20, 19),
                             "fraction": (5, 17), "expanded": (5, 17)}.items():
        counts = exceedances(pd1_rows, policy, "dense_risk_pct")
        if tuple(counts.values()) != expected:
            raise ValueError(f"PD1/{policy}: cap exceedances {counts} differ from {expected}")


def covered_accuracy(run: dict) -> bool:
    accuracy = run.get("test_acc")
    return accuracy is not None and all(a is not None and np.isfinite(a) for a in accuracy)


def working_set_gib() -> float:
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**30


def replay_warmup(
    groups: dict[str, list[dict]], folds: dict[str, list[C.PanelFold]], reference: T.Condition,
) -> dict:
    pd1_rows = reference["panels"]["pd1"]["rows"]
    pd1_settings = list(dict.fromkeys(
        tuple(point["setting"]) for row in pd1_rows for point in row["policies"].values()
        if point["setting"] is not None
    ))
    comparator_indices = {setting: i for i, setting in enumerate(pd1_settings)}
    members = {}
    runs = []
    for group, cluster in groups.items():
        members[group] = np.arange(len(runs), len(runs) + len(cluster))
        runs.extend(cluster)
    outcomes = np.empty((len(GRID) + 1, len(runs), len(L.METRICS)))
    comparator_outcomes = np.empty((len(pd1_settings) + 1, len(runs), len(L.METRICS)))
    terminal_steps = np.zeros(len(runs))
    covered = np.zeros(len(runs), dtype=bool)
    for i, run in enumerate(runs):
        loss = run["val_loss"]
        budget = len(loss)
        if not np.isfinite(np.asarray(loss, dtype=float)).all():
            raise ValueError(f"{run['run_id']}: the frozen control requires finite validation traces")
        checks = np.arange(B.DEFAULT_FIRST_CHECK, budget, B.DEFAULT_CHECK_EVERY)
        stops = warmup_stops(loss)
        plain, _, _ = L.patience_replay(loss, L.PATIENCE, checks)
        np.testing.assert_array_equal(stops[:, 0, :].ravel(), plain,
                                      err_msg=f"{run['run_id']}: w=0 disagrees with plain patience")
        metrics = L.metrics_at_each_epoch(run)
        outcomes[:, i] = metrics[np.append(stops.ravel() - 1, budget - 1)]
        if "global_step" in run:
            terminal_steps[i] = clock_for(run, "pd1")[-1]
            covered[i] = covered_accuracy(run)
            if covered[i]:
                stops_pd1, _, _ = L.patience_replay(loss, pd1_settings, checks)
                comparator_outcomes[:, i] = metrics[np.append(stops_pd1 - 1, budget - 1)]

    panels = {}
    for target in T.TARGETS:
        (_, source_groups, target_groups), = folds[f"lobo/{target}"]
        train = np.concatenate([members[group] for group in source_groups])
        test = np.concatenate([members[group] for group in target_groups])
        source = np.ascontiguousarray(outcomes[:, train])
        subset = test[covered[test]] if target == "pd1" else None
        if target == "pd1" and (len(test) != 1398 or len(subset) != 800
                                or np.any(terminal_steps[test] <= 0)):
            raise ValueError("Expected 1,398 retained PD1 runs and 800 complete test trajectories")
        rows = []
        for risk, _ in RISKS:
            column, upper = L.RISKS[risk]
            scale = RISK_SCALE[risk]
            if not np.isfinite(outcomes[-1, test, column]).all():
                raise ValueError(f"{target}/{risk}: incomplete target validation coverage")
            saved, source_risk = C.source_risk_from_outcomes(source[:-1], source[-1], risk)
            _, fallback_risk = C.source_risk_from_outcomes(source[-1:], source[-1], risk)
            selected = C.select(saved, source_risk, upper)["full"]
            target_outcomes = outcomes[np.ix_(selected, test)]
            target_saved = L.finite_mean(target_outcomes[..., SAVED], axis=1)
            target_risk = L.finite_mean(target_outcomes[..., column] * scale, axis=1)
            totals = (np.average(target_outcomes[..., SAVED], axis=1, weights=terminal_steps[test])
                      if target == "pd1" else None)
            baselines = [row for row in reference["panels"][target]["rows"] if row["risk"] == risk]
            for j, (index, baseline) in enumerate(zip(selected, baselines, strict=True)):
                points = {name: dict(point) for name, point in baseline["policies"].items()}
                points[WARMUP] = {
                    "setting": list(GRID[index]) if index >= 0 else None,
                    "source_risk_pct": float(source_risk[index] if index >= 0 else fallback_risk[0]),
                    "mean_per_run_saved_pct": float(target_saved[j]),
                    "dense_risk_pct": float(target_risk[j]),
                    "observable_risk_pct": float(target_risk[j]),
                    "total_steps_saved_pct": float(totals[j]) if totals is not None else None,
                }
                if subset is not None:
                    for name, point in points.items():
                        if name == WARMUP:
                            sub_out = outcomes[index, subset]
                        else:
                            setting = point["setting"]
                            sub_index = -1 if setting is None else comparator_indices[tuple(setting)]
                            sub_out = comparator_outcomes[sub_index, subset]
                        point.update(
                            test_covered_risk_pct=float(L.finite_mean(sub_out[:, column] * scale, axis=0)),
                            test_covered_mean_per_run_saved_pct=float(L.finite_mean(sub_out[:, SAVED], axis=0)),
                            test_covered_total_steps_saved_pct=float(
                                np.average(sub_out[:, SAVED], weights=terminal_steps[subset])
                            ),
                            mean_test_accuracy_drop_pp=float(L.finite_mean(sub_out[:, DROP], axis=0)),
                        )
                rows.append({**baseline, "policies": points})
        panels[target] = {
            "source_runs": len(train), "target_runs": len(test),
            "test_covered_runs": len(subset) if subset is not None else None,
            "counts": {name: exceedances(rows, name, "dense_risk_pct") for name in POLICIES},
            "test_covered_counts": (
                {name: exceedances(rows, name, "test_covered_risk_pct") for name in POLICIES}
                if subset is not None else None
            ),
            "rows": rows,
        }
    return {"panels": panels, "working_set_gib": working_set_gib()}


def verify_subset(panel: dict, prior: dict) -> None:
    for row, archived in zip(panel["rows"], prior["rows"], strict=True):
        if not row["displayed"]:
            continue
        for policy in LABELS:
            for field in ("test_covered_risk_pct", "mean_test_accuracy_drop_pp"):
                np.testing.assert_allclose(row["policies"][policy][field],
                                           archived["policies"][policy][field], atol=1e-12, rtol=0)


def ceiling_point(
    saved: L.Array, risk: L.Array, caps: L.Array, ceiling: float, cadence: str,
) -> dict:
    best = best_savings(saved, risk, ceiling)
    # Record every tied positive-saving operating point under the same ceiling tolerance.
    selected = np.flatnonzero((saved == best) & (best > 0) & (risk <= ceiling + 1e-12))
    return {
        "mean_per_run_saved_pct": best,
        "operating_points": [{"source_cap_pct": float(caps[i]), "realized_risk_pct": float(risk[i])}
                             for i in selected],
        "cadence": cadence,
    }


def archived_ceilings(archives: dict[str, dict]) -> dict[str, dict]:
    policies = {}
    for name, (_, filename, method, cadence) in EXTRA.items():
        panel = archives[name]["panels"]["lobo/lcbench"]
        if archives[name]["config"]["excluded_workloads"] or panel["target_curves"] != 3500:
            raise ValueError(f"{filename}: expected full-source LCBench LOBO")
        sweep = panel["comparison"][CAPPED_REGRET]["policies"][f"{method} | {CAPPED_REGRET} | full"]["points"]
        caps = L.TUNE_BUDGETS * L.RISKS[CAPPED_REGRET][1]
        saved, risk = (np.asarray(sweep[key]) for key in ("saved", "risk"))
        if saved.shape != caps.shape or risk.shape != caps.shape or not np.isfinite([saved, risk]).all():
            raise ValueError(f"{filename}: invalid capped-regret sweep")
        policies[name] = {**ceiling_point(saved, risk, caps, CEILINGS["lcbench"], cadence),
                          "archive": filename}
    return policies


def common_risk(panels: dict, extras: dict) -> dict:
    result = {}
    for target, panel in panels.items():
        rows = [row for row in panel["rows"] if row["risk"] == CAPPED_REGRET]
        caps = np.array([row["source_cap_pct"] for row in rows])
        ceiling = CEILINGS[target]
        policies = {}
        for name in POLICIES:
            points = [row["policies"][name] for row in rows]
            saved = np.array([point["mean_per_run_saved_pct"] for point in points])
            risk = np.array([point["dense_risk_pct"] for point in points])
            policies[name] = ceiling_point(saved, risk, caps, ceiling, "Every logged evaluation")
            if target == "pd1":
                total = np.array([point["total_steps_saved_pct"] for point in points])
                policies[name]["best_total_steps_saved_pct"] = best_savings(total, risk, ceiling)
        if target == "lcbench":
            if tuple(round(policies[name]["mean_per_run_saved_pct"], 2)
                     for name in (ORIGINAL, "expanded")) != (9.99, 0.0):
                raise ValueError("LCBench archived common-risk anchors differ")
            policies.update(extras)
        result[target] = {"ceiling_pct": ceiling, "policies": policies}
    return result


def interpret(rows: list[dict]) -> dict:
    comparisons = []
    for row in rows:
        if row["displayed"]:
            warm = row["policies"][WARMUP]
            fraction = row["policies"]["fraction"]
            comparisons.append({
                "risk": row["risk"], "source_cap_pct": row["source_cap_pct"],
                "fraction_of_fraction_only_savings": (
                    warm["mean_per_run_saved_pct"] / fraction["mean_per_run_saved_pct"]
                ),
                "meets_release_average_cap": warm["dense_risk_pct"] <= row["source_cap_pct"],
            })
    ratios = [point["fraction_of_fraction_only_savings"] for point in comparisons]
    if min(ratios) >= 0.8 and all(point["meets_release_average_cap"] for point in comparisons):
        verdict = "Delaying the earliest stop explains most of the fractional advantage."
    elif sum(ratio < 0.5 for ratio in ratios) > len(ratios) / 2:
        verdict = "Budget-fraction patience does more than delay the first stop."
    elif all(0.5 <= ratio <= 0.8 for ratio in ratios):
        verdict = "Delaying the earliest stop partially explains the fractional advantage."
    else:
        verdict = "The observed pattern does not match a verdict in the frozen interpretation rule."
    return {"verdict": verdict, "comparisons": comparisons}


def markdown(result: dict) -> str:
    lines = [
        "# Fractional warm-up replay", "",
        f"**{result['interpretation']['verdict']}** This replay is exploratory.", "",
        "The 700 settings use counts 1–20, seven warm-up fractions and five minimum-improvement "
        "values. The patience counter tracks all logged evaluations from the first evaluation. "
        "Calibration uses the full source mixture, curve weighting and full-budget fallback.", "",
        "The replay exactly reproduced the archived dense comparator selections, mean savings and "
        "realized risks at all 42 caps per target. Zero warm-up reproduced every plain-patience "
        "stop across all 100 count/delta settings on all 5,242 runs.", "",
        "## Cap exceedances across the full sweeps", "",
        "| Target | Policy | Capped regret /21 | Premature stops /21 |",
        "|---|---|---:|---:|",
    ]
    risk_labels = dict(RISKS)
    for target, panel in result["panels"].items():
        for name, label in POLICIES.items():
            capped, premature = panel["counts"][name].values()
            lines.append(f"| {NAMES[target]} | {label} | {capped} | {premature} |")
    for name, label in POLICIES.items():
        capped, premature = result["panels"]["pd1"]["test_covered_counts"][name].values()
        lines.append(f"| PD1 test-covered | {label} | {capped} | {premature} |")
    lines += [
        "", "## Six displayed source caps", "",
        "Risk and savings are percentages. Mean savings weight runs equally. PD1 total savings "
        "weight runs by their recorded terminal optimizer steps. PD1 subset rows use the same choices "
        "and the 800 runs with complete test accuracy, drawn from the 1,398 retained PD1 runs.", "",
        "| Target | Risk | Cap (%) | Policy | Mean saved (%) | Realized risk (%) | Total steps saved (%) |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for target, panel in result["panels"].items():
        for row in panel["rows"]:
            if not row["displayed"]:
                continue
            for name, label in POLICIES.items():
                point = row["policies"][name]
                total = point["total_steps_saved_pct"]
                total_display = "—" if total is None else f"{total:.2f}"
                lines.append(f"| {NAMES[target]} | {risk_labels[row['risk']]} | {row['source_cap_pct']:.2f} | "
                             f"{label} | {point['mean_per_run_saved_pct']:.2f} | "
                             f"{point['dense_risk_pct']:.4f} | {total_display} |")
    lines += [
        "", "### PD1 test-covered subset", "",
        "| Risk | Cap (%) | Policy | Mean saved (%) | Realized risk (%) | Total steps saved (%) | Accuracy drop (pp) |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in result["panels"]["pd1"]["rows"]:
        if not row["displayed"]:
            continue
        for name, label in POLICIES.items():
            point = row["policies"][name]
            lines.append(f"| {risk_labels[row['risk']]} | {row['source_cap_pct']:.2f} | {label} | "
                         f"{point['test_covered_mean_per_run_saved_pct']:.2f} | "
                         f"{point['test_covered_risk_pct']:.4f} | "
                         f"{point['test_covered_total_steps_saved_pct']:.2f} | "
                         f"{point['mean_test_accuracy_drop_pp']:.4f} |")
    lines += [
        "", "## Retrospective common realized-risk ceilings", "",
        "Each row maximizes mean per-run savings across the 21 capped-regret source-cap selections "
        "using their realized target risk. The common-risk procedure assigns zero savings when no "
        "positive-saving selection qualifies. The PD1 secondary column maximizes total-step savings "
        "separately on the same sweep.", "",
        "| Target | Ceiling (%) | Policy | Mean saved (%) | Best total steps saved (%) | Decision cadence |",
        "|---|---:|---|---:|---:|---|",
    ]
    for target, result_at_ceiling in result["common_risk"].items():
        for policy, point in result_at_ceiling["policies"].items():
            label = POLICIES[policy] if policy in POLICIES else EXTRA[policy][0]
            total = point.get("best_total_steps_saved_pct")
            total_display = "—" if total is None else f"{total:.2f}"
            lines.append(f"| {NAMES[target]} | {result_at_ceiling['ceiling_pct']:.3f} | {label} | "
                         f"{point['mean_per_run_saved_pct']:.2f} | {total_display} | {point['cadence']} |")
    lines += [
        "", "The wide fixed-count and additive EBM rows are archive-only checks using "
        "`phase2c_widepat.json` and `phase2c_paired_both.json`.", "",
        "## Frozen interpretation rule", "",
        "| LCBench risk | Cap (%) | Warm-up savings as % of fraction-only savings | Meets cap |",
        "|---|---:|---:|---|",
    ]
    for point in result["interpretation"]["comparisons"]:
        meets = "Yes" if point["meets_release_average_cap"] else "No"
        lines.append(f"| {risk_labels[point['risk']]} | {point['source_cap_pct']:.2f} | "
                     f"{100 * point['fraction_of_fraction_only_savings']:.2f} | {meets} |")
    return "\n".join(lines) + "\n"


def checkpoint(path: Path, fingerprint: str, compute: Callable[[], Result]) -> Result:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["fingerprint"] == fingerprint:
            print(f"Resumed {path.stem}", flush=True)
            return saved["result"]
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError):
        pass
    result = compute()
    T.write_json(path, {"fingerprint": fingerprint, "result": result})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Verify comparators and archive ceilings")
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    if len(GRID) != 700 or list(product(COUNTS, DELTAS)) != L.PATIENCE:
        raise ValueError("The frozen warm-up grid disagrees with plain fixed-count patience")

    archives = {}
    signature = sha256(np.__version__.encode())
    filenames = {**INPUTS, **{name: spec[1] for name, spec in EXTRA.items()},
                 "source_report": SOURCE_REPORT, "thinning": T.OUTPUT.name}
    for name, filename in filenames.items():
        data = (RESULTS_DIR / filename).read_bytes()
        signature.update(data)
        archives[name] = json.loads(data)
        if name in INPUTS and archives[name]["config"]["excluded_workloads"]:
            raise ValueError(f"{filename}: expected full-source calibration")
    paths = [Path(__file__), Path(B.__file__)]
    paths.extend(Path(__file__).with_name(f"{name}.py") for name in (
        "phase1_replay", "phase2c", "phase2_public", "fixedcap_pd1_source_menu",
        "thinning_replay", "fixedcap_common_risk", "phase2a_analysis", "operating_points",
        "fixedcap_resource_replay", "fixedcap_testacc", "fixedcap_pd1_test_coverage",
    ))
    for path in paths:
        signature.update(path.read_bytes())
    groups, sources = C.load_groups()
    folds = C.lobo_panels(sources)
    grids = get_grids(archives, groups, folds)
    for group, runs in groups.items():
        signature.update(group.encode())
        for run in runs:
            signature.update(json.dumps(run, sort_keys=True).encode())
    fingerprint = signature.hexdigest()

    with threadpool_limits(limits=1):
        reference = checkpoint(args.cache_dir / "comparators.json", fingerprint,
                               lambda: T.replay_condition(1, 0, groups, folds, grids))
        verify_comparators(reference, archives)
        print("All four comparators match the dense archives exactly.", flush=True)
        extras = archived_ceilings(archives)
        for name, point in extras.items():
            print(f"LCBench 0.005%: {EXTRA[name][0]} {point['mean_per_run_saved_pct']:.2f}% saved. "
                  f"{point['cadence']}.", flush=True)
        if args.verify_only:
            return
        warmup = checkpoint(args.cache_dir / "warmup.json", fingerprint,
                            lambda: replay_warmup(groups, folds, reference))
        panels = warmup["panels"]
        verify_subset(panels["pd1"], archives["source_report"]["panels"]["pd1"])

    result = {
        "plan_commit": PLAN_COMMIT, "input_fingerprint": fingerprint, "archives": filenames,
        "comparator_archive_verified": True, "zero_warmup_verified": True,
        "warmup_grid_count_fraction_delta": GRID,
        "panels": panels, "common_risk": common_risk(panels, extras),
        "interpretation": interpret(panels["lcbench"]["rows"]),
        "resources": {"workers": 1, "peak_working_set_gib": max(warmup["working_set_gib"], working_set_gib())},
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    T.write_json(OUTPUT, result)
    REPORT.write_text(markdown(result), encoding="utf-8")
    print(f"Wrote {OUTPUT} and {REPORT}. Peak working set: {result['resources']['peak_working_set_gib']:.2f} GiB.")


if __name__ == "__main__":
    main()
