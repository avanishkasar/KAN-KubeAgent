"""Phase 2c: like-for-like comparison of learned stop gates and patience.

Phase 2a-fix/2b compared a target-evaluated envelope over learned thresholds
with source-selected patience. This module removes that asymmetry:

(B) headline, deployable: for every risk and each of 21 caps, a learned gate's
    threshold is selected on the SOURCE folds by exactly the rule used for
    patience (largest source saving with source risk <= cap; ties go to lower
    risk). Both selected policies are then replayed on the target. When no
    candidate meets a cap, both fall back the same way, either to the full
    budget ("full") or to the candidate with the least source risk
    ("least_risk").
(A) descriptive: the learned threshold-sweep envelope vs the 100-setting
    patience envelope, both evaluated on the target.

With --prechelt, the Phase 1 GL and UP rules enter both comparisons.
For a one-panel smoke run, use --panels lowo/own_v2 --seeds 1 --n-bootstrap 50
--no-ebm --crossfit 3 --patience-grid both --prechelt and a scratch --output.

Run from the repository root:
    python -m experiments.jmlr.phase2c --workers 3 --seeds 5
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from experiments import benchmark as B
from experiments import generalization as G
from experiments.jmlr import phase1_replay as P
from experiments.jmlr import phase2_public as L
from experiments.jmlr.operating_points import FIXED_CAP_KEY, reported_cap_indices
from experiments.jmlr.operating_points import RISKS as REPORTED_RISKS
from experiments.jmlr.phase2a_analysis import frontier_areas
from experiments.jmlr.replay_resources import wait_for_memory

OUT = P.OUT / "phase2c.json"
MODE = L.MODES.index("x5_div_budget")
PAT = "Patience x min_delta"
PRECHELT = "Prechelt GL/UP"
GL_ALPHAS = (0.5, 1, 2, 3, 5, 10, 20, 30, 50)
UP_SETTINGS = tuple(itertools.product((1, 2, 3, 5, 0.05, 0.1, 0.2), (1, 2, 3, 5)))
FALLBACKS = ("full", "least_risk")
TAU_LOW = 0.01
VETO = (20.0, 40.0, 60.0, 80.0)  # gate-score levels a patience stop must reach (--veto)
DELAYS = (0.05, 0.1, 0.2, 0.4)
FIXED_DELAY = "Patience + fixed delay"
RIDGE_VETO = "Patience + ridge veto"
KAN_VETO = "Patience + KAN veto"
# round(f*T) for f in the fraction grid and every archived horizon T (computed from the data, 12-15)
UNION = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22, 24, 25, 26, 30, 32, 38, 40, 50,
         60, 63, 71, 75, 80, 100, 125, 126, 141, 150, 200, 212, 250, 283, 354, 424, 566, 707)
WIDE = (25, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 700)  # epochs; max ~0.5 x longest PD1 budget
PanelFold = tuple[str, tuple[str, ...], tuple[str, ...]]


@dataclass(frozen=True)
class Job:
    panel: str
    tag: str
    source_groups: tuple[str, ...]
    target_groups: tuple[str, ...]
    seeds: int
    ebm: bool
    crossfit: int = 0
    veto: bool = False
    delay_control: bool = False


@dataclass
class Cohort(L.Cohort):
    prechelt: L.Indices | None = None  # candidate, config


_cohort: Cohort


def init_worker(fields: dict) -> None:
    global _cohort
    _cohort = Cohort(**{k: np.load(v, mmap_mode="r") if isinstance(v, Path) else v
                        for k, v in fields.items()})
    import torch

    torch.set_num_threads(1)


def prechelt_stops(groups: dict[str, list[dict]], cohort: L.Cohort) -> L.Indices:
    """Replay the Phase 1 rules on per-epoch losses, up to the first invalid observation."""
    stops = np.empty((len(GL_ALPHAS) + len(UP_SETTINGS), len(cohort.ids)), dtype=np.int64)
    for group, runs in groups.items():
        for i, run in zip(cohort.groups[group], runs, strict=True):
            val = np.asarray(run["val_loss"], dtype=float)
            invalid = np.flatnonzero(~np.isfinite(val))
            observed = val[:invalid[0]] if len(invalid) else val
            fallback = int(cohort.failure[i])
            if not len(observed):
                stops[:, i] = fallback
                continue

            # A zero best yields infinite GL on a subsequent positive loss.
            with np.errstate(divide="ignore", invalid="ignore"):
                gl = [P.stop_gl(observed, alpha, fallback=fallback) for alpha in GL_ALPHAS]
            up = [P.stop_up(observed, s, int(k) if k >= 1 else max(1, round(k * len(val))),
                            fallback=fallback) for k, s in UP_SETTINGS]
            stops[:, i] = gl + up
    return stops


def source_risk(source: L.Cohort, train, outs, risk: str):
    """Mean saved and mean risk on the source, exactly as patience_folds(multi=True)."""
    full = L.policy_outcomes(source, train, source.budgets[train])
    coverage = source.complete_test_accuracy[train] if risk == "test_accuracy_drop_pp" else None
    return source_risk_from_outcomes(outs, full, risk, coverage=coverage)


def source_risk_from_outcomes(
    outs: L.Array, full: L.Array, risk: str, *, coverage: np.ndarray | None = None,
) -> tuple[L.Array, L.Array]:
    metric, _ = L.RISKS[risk]
    scale = 100 if risk == "premature_rate_pct" else 1
    evaluable = np.isfinite(full[:, metric])
    if coverage is not None:
        evaluable &= coverage
    covered = outs[:, evaluable]
    if not covered.shape[1]:
        nan = np.full(len(outs), np.nan)
        return nan, nan
    return covered[..., 0].mean(axis=1), covered[..., metric].mean(axis=1) * scale


def select(saved, risk_v, cap_max: float) -> dict[str, list[int]]:
    """Indices chosen per cap; -1 means the full budget."""
    finite = np.flatnonzero(np.isfinite(risk_v))
    least = int(min(finite, key=lambda p: (risk_v[p], -saved[p]))) if len(finite) else -1
    chosen = {fb: [] for fb in FALLBACKS}
    for cap in L.TUNE_BUDGETS * cap_max:
        eligible = finite[risk_v[finite] <= cap]
        if len(eligible):
            idx = int(max(eligible, key=lambda p: (saved[p], -risk_v[p])))
            for fb in FALLBACKS:
                chosen[fb].append(idx)
        else:
            chosen["full"].append(-1)
            chosen["least_risk"].append(least)
    return chosen


def veto_stops(cohort, idx, scores, pstops) -> np.ndarray:
    """Patience proposes, the gate disposes. For each veto level t and patience setting:
    stop at the patience stop if the gate's latest check at or before it scores >= t,
    else at the next check whose score is >= t, else at the budget.
    scores: [curves * checks] panel layout; pstops: [settings, curves]. Returns [levels*settings, curves]."""
    checks = cohort.checks
    nc = len(checks)
    S = np.where(np.isfinite(scores), scores, -np.inf).reshape(len(idx), nc)
    budgets = cohort.budgets[idx]
    rows = np.arange(len(idx))
    out = []
    for t in VETO:
        ok = (S >= t) & (checks[None, :] < budgets[:, None])
        pos = np.where(ok, np.arange(nc)[None, :], nc)
        nxt = np.concatenate((np.minimum.accumulate(pos[:, ::-1], axis=1)[:, ::-1],
                              np.full((len(idx), 1), nc)), axis=1)
        for p in pstops:
            k0 = np.searchsorted(checks, p, side="right") - 1
            agree = (k0 >= 0) & ok[rows, np.maximum(k0, 0)]
            k1 = nxt[rows, k0 + 1]
            later = np.where(k1 < nc, checks[np.minimum(k1, nc - 1)], budgets)
            stop = np.where(p >= budgets, budgets, np.where(agree, p, later))
            out.append(np.minimum(stop, cohort.failure[idx]))
    return np.asarray(out, dtype=np.int64)


def delay_stops(cohort: L.Cohort, idx: L.Indices) -> L.Indices:
    """First check at or after patience plus a budget fraction, in delay-major order."""
    budgets = cohort.budgets[idx]
    patience = cohort.patience[:, idx]
    limit = np.minimum(budgets, cohort.failure[idx])
    # The extra entry handles a deadline beyond the last check (also an empty cadence).
    epochs = np.append(cohort.checks, np.iinfo(np.int64).max)
    return np.concatenate([
        np.minimum(epochs[np.searchsorted(cohort.checks, patience + delay * budgets)], limit)
        for delay in DELAYS
    ])


def evaluate(job: Job):
    started = time.process_time()
    source = target = _cohort
    train = np.concatenate([source.groups[g] for g in job.source_groups])
    test = np.concatenate([target.groups[g] for g in job.target_groups])
    valid = np.isfinite(source.y[train].reshape(-1))
    X = np.asarray(source.X[MODE, train]).reshape(-1, len(L.COLS))[valid]
    y = np.asarray(source.y[train]).reshape(-1)[valid]
    yr = np.asarray(source.rule_y[MODE, train]).reshape(-1)[valid]
    target_valid = np.isfinite(target.y[test].reshape(-1))
    Xt = np.asarray(target.X[MODE, test]).reshape(-1, len(L.COLS))[target_valid]
    predictors = np.concatenate((Xt, X))
    full_t = L.policy_outcomes(target, test, target.budgets[test])
    policies: dict[str, np.ndarray] = {L.FULL: full_t[None]}
    choices: dict[str, dict] = {}

    def put(name, value, denom):
        if name in policies:
            policies[name] += value / denom
        else:
            policies[name] = value / denom

    def calibrated(name, src_out, tgt_out, denom=1):
        for risk, (_, cap_max) in L.RISKS.items():
            saved, risk_v = source_risk(source, train, src_out, risk)
            for fb, idxs in select(saved, risk_v, cap_max).items():
                stack = np.stack([tgt_out[i] if i >= 0 else full_t for i in idxs])
                put(f"{name} | {risk} | {fb}", stack, denom)
                choices.setdefault(name, {}).setdefault(risk, {}).setdefault(fb, []).append(idxs)

    src_pat = L.policy_outcomes(source, train, source.patience[:, train])
    tgt_pat = L.policy_outcomes(target, test, target.patience[:, test])
    policies[f"{PAT} | envelope"] = tgt_pat
    calibrated(PAT, src_pat, tgt_pat)

    if source.prechelt is not None:
        src_out = L.policy_outcomes(source, train, source.prechelt[:, train])
        tgt_out = L.policy_outcomes(target, test, source.prechelt[:, test])
        put(f"{PRECHELT} | envelope", tgt_out, 1)
        calibrated(PRECHELT, src_out, tgt_out)

    def with_patience(name: str, src_stops: L.Indices, tgt_stops: L.Indices) -> None:
        src_out = np.concatenate((src_pat, L.policy_outcomes(source, train, src_stops)))
        tgt_out = np.concatenate((tgt_pat, L.policy_outcomes(target, test, tgt_stops)))
        put(f"{name} | envelope", tgt_out, 1)
        calibrated(name, src_out, tgt_out)

    if job.delay_control:
        with_patience(FIXED_DELAY, delay_stops(source, train), delay_stops(target, test))

    def vetoed(name, scores):
        """Candidates = the patience grid plus every (veto level, patience setting) pair."""
        held, src = np.split(np.clip(scores, 0, 100), [len(Xt)])
        panel_t = np.full(len(target_valid), -np.inf)
        panel_t[target_valid] = held
        panel_s = np.full(len(valid), -np.inf)
        panel_s[valid] = src
        with_patience(name, veto_stops(source, train, panel_s, source.patience[:, train]),
                      veto_stops(target, test, panel_t, target.patience[:, test]))

    def scored(name, scores, denom=1):
        held, src = np.split(np.clip(scores, 0, 100), [len(Xt)])
        thresholds = P.calibrated_thresholds(src)
        panel_t = np.full(len(target_valid), -np.inf)
        panel_t[target_valid] = held
        panel_s = np.full(len(valid), -np.inf)
        panel_s[valid] = src
        tgt_out = L.replay(target, test, panel_t, thresholds)
        src_out = L.replay(source, train, panel_s, thresholds)
        put(f"{name} | envelope", tgt_out, denom)
        calibrated(name, src_out, tgt_out, denom)

    gain = np.asarray(source.remaining_gain[train]).reshape(-1)[valid]
    y_low = (100 * np.clip(1 - gain / TAU_LOW, 0, 1)).astype(np.float32)
    # Source workload of every valid source decision point (for cross-fitting).
    per_curve = np.concatenate([np.full(len(source.groups[g]), k) for k, g in enumerate(job.source_groups)])
    row_group = np.repeat(per_curve, source.y.shape[1])[valid]
    n_folds = min(job.crossfit, len(job.source_groups)) if job.crossfit else 0
    fold_of = np.arange(len(job.source_groups)) % n_folds if n_folds else None

    def fit_predict(fn, labels):
        """fn(X_fit, y_fit, X_pred) -> scores. Returns target scores then source scores."""
        if not n_folds:
            return fn(X, labels, predictors)
        tgt = fn(X, labels, Xt)
        src = np.empty(len(X), dtype=float)
        for f in range(n_folds):
            hold = fold_of[row_group] == f
            src[hold] = fn(X[~hold], labels[~hold], X[hold])
        return np.concatenate((tgt, src))

    def ridge(cols=None):
        c = slice(None) if cols is None else cols
        return lambda A, b, Z: Ridge(alpha=1e-3).fit(A[:, c], b).predict(Z[:, c])

    def kan(seed):
        return lambda A, b, Z: L.fit_kan(A, b, Z, seed, score_spline=False)[1]

    with threadpool_limits(limits=1):
        ridge_scores = fit_predict(ridge(), y)
        scored(L.RIDGE, ridge_scores)
        if job.veto:
            vetoed(RIDGE_VETO, ridge_scores)
        scored(f"{L.RIDGE}, tau=1%", fit_predict(ridge(), y_low))
        scored(L.X5_RIDGE, fit_predict(ridge([L.X5]), y))
        if job.ebm:
            from interpret.glassbox import ExplainableBoostingRegressor

            def ebm(A, b, Z):
                return ExplainableBoostingRegressor(interactions=0, n_jobs=1, max_rounds=500,
                                                    random_state=0).fit(A, b).predict(Z)
            scored(L.EBM, fit_predict(ebm, y))
        kan_mean = 0.0
        for seed in range(job.seeds):
            kan_scores = fit_predict(kan(seed), y)
            kan_mean = kan_mean + kan_scores / job.seeds
            scored(P.KAN_H, kan_scores, job.seeds)
            scored(f"{P.KAN_H}, tau=1%", fit_predict(kan(seed), y_low), job.seeds)
            scored(P.KAN_R, fit_predict(kan(seed), yr), job.seeds)
    if job.veto:
        vetoed(KAN_VETO, kan_mean)
    info = {"cpu_seconds": time.process_time() - started, "training_curves": len(train),
            "target_curves": len(test), "choices": choices}
    return test, policies, info


def boot_means(cohort, arrays: dict[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    """Paired workload-then-configuration bootstrap of per-row means. arrays: name -> [rows, curves]."""
    rng = np.random.default_rng(0)
    names = list(arrays)
    values = np.concatenate([arrays[k].T for k in names], axis=1)
    ok = np.isfinite(values)
    values = np.where(ok, values, 0.0)
    out = np.empty((n, values.shape[1]))
    for start in range(0, n, 128):
        counts = L.resample_units(cohort, min(128, n - start), rng)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[start:start + len(counts)] = (counts @ values) / (counts @ ok)
    cuts = np.cumsum([0] + [arrays[k].shape[0] for k in names])
    return {k: out[:, cuts[i]:cuts[i + 1]] for i, k in enumerate(names)}


def area(saved: np.ndarray, risk: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """saved/risk: [draws, rows] -> area per draw; non-finite risk rows are ineligible."""
    risk = np.where(np.isfinite(risk) & np.isfinite(saved), risk, np.inf)
    saved = np.where(np.isfinite(saved), saved, 0.0)
    return frontier_areas(saved, risk, caps)


def analyse(target: L.ReportTarget, policies: dict[str, np.ndarray], n_boot: int) -> dict:
    report = {}
    methods = sorted({k.split(" | ")[0] for k in policies if " | " in k} - {PAT})
    for risk, (metric, cap_max) in L.RISKS.items():
        scale = 100 if risk == "premature_rate_pct" else 1
        caps = np.linspace(0, cap_max, 201)
        comparable = np.isfinite(policies[L.FULL][0, :, metric])
        if risk == "test_accuracy_drop_pp":
            comparable &= target.complete_test_accuracy
        if not comparable.any():
            report[risk] = {"unavailable": "No target curves with evaluable risk"}
            continue
        ix = np.flatnonzero(comparable)
        sub = L.restrict_target(target, ix)
        names = [f"{m} | {risk} | {fb}" for m in [PAT, *methods] for fb in FALLBACKS] + \
                [f"{m} | envelope" for m in [PAT, *methods]]
        names = [n for n in names if n in policies]
        arrays = {}
        for n in names:
            arrays[f"{n}#s"] = policies[n][:, ix, 0]
            arrays[f"{n}#r"] = policies[n][:, ix, metric] * scale
        draws = boot_means(sub, arrays, n_boot)
        point = {n: area(L.finite_mean(arrays[f"{n}#s"], axis=1)[None],
                         L.finite_mean(arrays[f"{n}#r"], axis=1)[None], caps)[0] for n in names}
        boot = {n: area(draws[f"{n}#s"], draws[f"{n}#r"], caps) for n in names}
        rows, p_values = {}, {}
        for n in names:
            parts = n.split(" | ")
            ref = f"{PAT} | {' | '.join(parts[1:])}"
            row = {"area": float(point[n]), "area_ci95": L.interval(boot[n]),
                   "points": {"saved": L.finite_mean(arrays[f"{n}#s"], axis=1).tolist(),
                              "risk": L.finite_mean(arrays[f"{n}#r"], axis=1).tolist()}}
            if parts[0] != PAT and ref in point:
                delta = point[n] - point[ref]
                d = boot[n] - boot[ref]
                d = d[np.isfinite(d)]
                p = (1 + np.count_nonzero(np.abs(d - delta) >= abs(delta) - 1e-12)) / (len(d) + 1)
                row["minus_patience"] = {"difference": float(delta), "ci95": L.interval(d), "p": float(p)}
                p_values[n] = p
            rows[n] = row
        # Holm within each comparison family: (B) per fallback, (A) envelopes.
        for family in [f"| {risk} | {fb}" for fb in FALLBACKS] + ["| envelope"]:
            fam = {n: p for n, p in p_values.items() if n.endswith(family)}
            for n, p in P.holm(fam).items():
                rows[n]["minus_patience"]["p_holm_within_family"] = p
        report[risk] = {"curves": int(len(ix)), "cap_range": [0, cap_max], "policies": rows}
    # Holm across all four risks for the headline (B, full fallback).
    fam = {(r, n): v["minus_patience"]["p"] for r, rep in report.items() if "policies" in rep
           for n, v in rep["policies"].items() if "minus_patience" in v and n.endswith("| full")}
    for (r, n), p in P.holm(fam).items():
        report[r]["policies"][n]["minus_patience"]["p_holm_all_risks"] = p
    return report


def selection_usage(folds: dict, patience_count: int) -> dict:
    """Per-cap fraction of full-fallback choices in the appended grid, including -1 in the denominator."""
    usage = {}
    for risk, (_, cap_max) in L.RISKS.items():
        row = {"caps": (L.TUNE_BUDGETS * cap_max).tolist()}
        for policy in (KAN_VETO, RIDGE_VETO, FIXED_DELAY):
            choices = [indices for fold in folds.values() if policy in fold["choices"]
                       for indices in fold["choices"][policy][risk]["full"]]
            if choices:
                row[policy] = (np.asarray(choices) >= patience_count).mean(axis=0).tolist()
        usage[risk] = row
    return usage


def fixed_cap_outcomes(
    target: L.ReportTarget, policies: dict[str, np.ndarray]
) -> dict[str, list[dict]]:
    """Archive the full-fallback decisions on the operating-point report's curve sets."""
    saved_metric = L.METRICS.index("saved_pct")
    regret_metric = L.METRICS.index("val_regret_pct")
    report = {}
    for risk, _ in REPORTED_RISKS:
        metric, upper = L.RISKS[risk]
        comparable = np.isfinite(policies[L.FULL][0, :, metric])
        outcomes = policies[f"{PAT} | {risk} | full"]
        caps = (L.TUNE_BUDGETS * upper).tolist()
        rows = []
        for index in reported_cap_indices(caps, upper):
            workloads = {}
            for name, members in target.groups.items():
                curves = members[comparable[members]]
                if not len(curves):
                    continue
                savings = outcomes[index, curves, saved_metric]
                regrets = outcomes[index, curves, regret_metric]
                workloads[name] = {
                    "mean_saved_pct": float(savings.mean()),
                    "val_regret_pct": {target.ids[i]: float(regret)
                                       for i, regret in zip(curves, regrets, strict=True)},
                }
            rows.append({"source_cap_pct": caps[index], "workloads": workloads})
        report[risk] = rows
    return report


def run_panel(name, jobs, cohort, shared, workers, n_boot, *, record_fixed_caps: bool = False) -> dict:
    targets = tuple(dict.fromkeys(g for j in jobs for g in j.target_groups))
    target_ix = np.concatenate([cohort.groups[g] for g in targets])
    target = L.restrict_target(cohort, target_ix)
    pos = {int(i): k for k, i in enumerate(target_ix)}
    policies, meta, cpu = {}, {}, 0.0
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker, initargs=(shared,)) as ex:
        pending = {ex.submit(evaluate, j): j for j in jobs}
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                job = pending.pop(fut)
                test, res, info = fut.result()
                cols = [pos[int(i)] for i in test]
                for k, v in res.items():
                    if k not in policies:
                        policies[k] = np.full((len(v), len(target_ix), len(L.METRICS)), np.nan)
                    policies[k][:, cols] = v
                meta[job.tag] = info
                cpu += info["cpu_seconds"]
                print(f"  {name}/{job.tag} done ({info['cpu_seconds']:.0f}s CPU)", flush=True)
    panel = {"status": "complete", "fold_cpu_seconds": cpu, "target_curves": len(target_ix),
             "folds": meta, "comparison": analyse(target, policies, n_boot)}
    if jobs[0].veto:
        panel["selection_usage"] = selection_usage(meta, len(cohort.patience))
    if record_fixed_caps:
        panel[FIXED_CAP_KEY] = fixed_cap_outcomes(target, policies)
    return panel


def load_groups(exclude: str = "") -> tuple[dict[str, list[dict]], dict[str, tuple[str, ...]]]:
    """Load the replay cohorts in archive order, grouped by workload."""
    own = {}
    for w in G.WORKLOAD_LABELS:
        path = B.REPO_ROOT / "experiments" / "data_v2" / f"curves_{w}.jsonl"
        runs = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        own[w] = [{**r, "run_id": f"{w}/{r['run_id']}"} for r in runs]
    sources = {"own_v2": tuple(f"own_v2/{n}" for n in own)}
    groups = dict(zip(sources["own_v2"], own.values()))
    for bench, path in (("lcbench", L.OUTPUT), ("nb201", L.NB201_OUTPUT), ("pd1", L.PD1_OUTPUT)):
        workloads, _ = L.read_public(path, bench)
        sources[bench] = tuple(f"{bench}/{n}" for n in workloads)
        groups.update(zip(sources[bench], workloads.values()))
    drop = {w for w in exclude.split(",") if w}
    if drop - set(groups):
        raise SystemExit(f"unknown workloads: {sorted(drop - set(groups))}")
    groups = {k: v for k, v in groups.items() if k not in drop}
    sources = {b: tuple(w for w in ws if w not in drop) for b, ws in sources.items()}
    return groups, sources


def lobo_panels(sources: dict[str, tuple[str, ...]]) -> dict[str, list[PanelFold]]:
    all_workloads = tuple(w for workloads in sources.values() for w in workloads)
    return {f"lobo/{b}": [(b, tuple(w for w in all_workloads if w not in held), held)]
            for b, held in sources.items()}


def build(exclude: str = "", *, prechelt: bool = False) -> tuple[
    Cohort, dict[str, tuple[str, ...]], dict[str, list[PanelFold]]
]:
    """Cohort, workloads per benchmark and panel definitions (shared with patience_per_source)."""
    groups, sources = load_groups(exclude)
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        base = L.prepare(groups)
    cohort = Cohort(**vars(base), prechelt=prechelt_stops(groups, base) if prechelt else None)
    panels = lobo_panels(sources)
    pooled = [tuple(w for names in sources.values() for w in names[i::5]) for i in range(5)]
    panels["pooled"] = [(f"fold_{i}", tuple(w for w in groups if w not in h), h) for i, h in enumerate(pooled)]
    for b in ("own_v2", "lcbench", "pd1"):
        panels[f"lowo/{b}"] = [(w, tuple(s for s in sources[b] if s != w), (w,)) for w in sources[b]]
    return cohort, sources, panels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--no-ebm", action="store_true")
    ap.add_argument("--panels", default="lowo/own_v2,lobo/own_v2,lobo/lcbench,lobo/nb201,lobo/pd1,pooled,lowo/pd1,lowo/lcbench")
    ap.add_argument("--output", type=Path, help="JSON output path (defaults to phase2c.json or phase2c_prechelt.json)")
    ap.add_argument("--exclude", default="", help="Comma-separated workload names to drop entirely, e.g. pd1/translate_wmt__xformer_translate__64")
    ap.add_argument("--crossfit", type=int, default=0, help="K>0: source scores out-of-fold over K groups of source workloads")
    ap.add_argument("--patience-grid", choices=("abs", "both", "wide", "rel", "fixed10", "union"), default="abs",
                    help="abs: 1-20 epochs x min_delta; both: plus 5-50%% of each run's budget x min_delta; "
                         "wide: 1-20 plus 25-700 epochs (same max reach as 'both'); rel: budget fractions only; fixed10: the single untuned 10%%-of-budget rule; union: absolute counts = every count the fraction grid induces on any archived horizon")
    ap.add_argument("--veto", action="store_true", help="add patience+gate-veto policies (ridge; KAN seed-mean score)")
    ap.add_argument("--delay-control", action="store_true", help="add score-free fixed delays after patience (requires --veto)")
    ap.add_argument("--prechelt", action="store_true", help="add the source-calibrated Prechelt GL/UP baseline")
    ap.add_argument("--record-fixed-caps", action="store_true",
                    help="archive workload savings and curve regrets for the reported patience caps")
    args = ap.parse_args()
    if args.delay_control and not args.veto:
        ap.error("--delay-control requires --veto")
    if args.output is None:
        args.output = OUT.with_name("phase2c_prechelt.json") if args.prechelt else OUT
    if args.patience_grid == "both":
        from experiments.jmlr.patience_per_source import REL
        L.PATIENCE[:] = list(L.PATIENCE) + REL
    elif args.patience_grid == "rel":
        from experiments.jmlr.patience_per_source import REL
        L.PATIENCE[:] = list(REL)
    elif args.patience_grid == "fixed10":
        L.PATIENCE[:] = [(0.1, 0.0)]  # prior-work precedent: patience = 10% of budget, no tuning
    elif args.patience_grid == "union":
        L.PATIENCE[:] = list(itertools.product(UNION, (0.0, 0.001, 0.005, 0.01, 0.02)))
    elif args.patience_grid == "wide":
        L.PATIENCE[:] = list(L.PATIENCE) + list(itertools.product(WIDE, (0.0, 0.001, 0.005, 0.01, 0.02)))
    if args.workers > 3:
        ap.error("at most 3 workers (RAM budget)")
    result = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {}
    delay_control = {"policy": FIXED_DELAY, "budget_fractions": list(DELAYS)} if args.delay_control else None
    drop = {w for w in args.exclude.split(",") if w}
    requested_panels = args.panels.split(",")
    prechelt = {
        "policy": PRECHELT,
        "gl_rule": "At each epoch, stop if 100 * (val_loss / best_so_far - 1) > alpha",
        "up_rule": "At each k-epoch strip end, stop after s consecutive strict increases in strip-end loss",
        "strip_length": "k >= 1 is epochs; k < 1 is max(1, round(k * run_budget)) epochs",
        "no_trigger": "Run budget, or the cohort failure stop if the validation trace becomes invalid",
        "candidates": ([{"rule": "GL", "alpha": alpha} for alpha in GL_ALPHAS]
                       + [{"rule": "UP", "k": k, "s": s} for k, s in UP_SETTINGS]),
    } if args.prechelt else None
    config = {
        "x5": "x5_div_budget", "features": L.COLS, "gate_seeds": args.seeds,
        "methods": "Ridge (tau 5%, 1%), x5-only ridge, EBM, KAN hindsight (tau 5%, 1%), KAN rule labels; PySR omitted",
        "selection_rule": "Per risk and per 21 caps: max source saving s.t. source risk <= cap; ties lower risk",
        "fallbacks": {"full": "full budget", "least_risk": "least source-risk candidate"},
        "source_scores": (f"Cross-fitted: source scores out-of-fold over {args.crossfit} groups of source workloads; target scores from the full-source fit"
                          if args.crossfit else "In-sample: learned scores on source decision points come from the gate fitted on them"),
        "excluded_workloads": sorted(drop),
        "veto": {"levels": list(VETO), "rule": "stop at patience stop if latest gate check >= level, else next check >= level, else budget; candidates = patience grid + all (level, setting) pairs"} if args.veto else None,
        "patience_grid": [list(x) for x in L.PATIENCE],
        "bootstrap": f"{args.n_bootstrap} paired workload-then-configuration draws",
        "holm": "within (B, risk, fallback) and (A) families; plus across all risks for (B, full)",
        "panels": sorted(set(requested_panels)),
        "ebm": not args.no_ebm,
        "record_fixed_caps": args.record_fixed_caps,
    }
    if prechelt is not None:
        config["prechelt"] = prechelt
    if delay_control is not None:
        config["delay_control"] = delay_control
    if result:
        stored = result.get("config", {})
        if not isinstance(stored, dict):
            ap.error("existing output has invalid config; choose a separate --output")
        changed = sorted((stored.keys() ^ config.keys()) |
                         {k for k in stored.keys() & config.keys() if stored[k] != config[k]})
        if changed:
            ap.error(f"existing output has different or missing config fields: {', '.join(changed)}; "
                     "choose a separate --output")
        completed = [p for p in result.get("panels", {}).values() if p.get("status") == "complete"]
        if any((FIXED_CAP_KEY in p) != args.record_fixed_caps for p in completed):
            ap.error("existing panels use a different --record-fixed-caps setting; choose a separate --output")
    result.setdefault("config", config)
    result.setdefault("panels", {})
    cohort, _, panels = build(args.exclude, prechelt=args.prechelt)
    started = time.perf_counter()
    with TemporaryDirectory(prefix="phase2c-") as tmp:
        shared = vars(cohort).copy()
        for k, v in shared.items():
            if isinstance(v, np.ndarray) and v.nbytes >= 2**20:
                p = Path(tmp) / f"{k}.npy"
                np.save(p, v, allow_pickle=False)
                shared[k] = p
        for name in requested_panels:
            if result["panels"].get(name, {}).get("status") == "complete":
                panel = result["panels"][name]
                if args.veto and "selection_usage" not in panel:
                    panel["selection_usage"] = selection_usage(panel["folds"], len(config["patience_grid"]))
                    L.write_result(args.output, result)
                print(f"Skipping completed {name}", flush=True)
                continue
            wait_for_memory()
            jobs = [Job(name, t, s, h, args.seeds, not args.no_ebm, args.crossfit, args.veto, args.delay_control)
                    for t, s, h in panels[name]]
            print(f"[{time.perf_counter() - started:7.0f}s] {name}: {len(jobs)} folds", flush=True)
            result["panels"][name] = run_panel(
                name, jobs, cohort, shared, args.workers, args.n_bootstrap,
                record_fixed_caps=args.record_fixed_caps,
            )
            L.write_result(args.output, result)
    print(f"Wrote {args.output} after {time.perf_counter() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
