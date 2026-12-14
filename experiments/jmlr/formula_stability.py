"""Stability of the symbolic KAN stop rules saved by Phase 2b (phase2_nb201_pd1.json).

For every fitted formula (panel x x5 scaling x fold x seed x label type) this
reports the features it uses, the direction and size of each feature's effect,
and how similar formulas are across seeds (same fold) and across folds (same
panel). Formulas are evaluated on a fixed reference sample of the unit
hypercube of the four gate features (all features lie in [0, 1]).

    python -m experiments.jmlr.formula_stability                   # unit hypercube
    python -m experiments.jmlr.formula_stability --reference real    # observed decision points
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict

import numpy as np
import sympy
from scipy.stats import spearmanr

from experiments.jmlr import phase1_replay as P

SRC = P.OUT / "phase2_nb201_pd1.json"
OUT = P.OUT / "formula_stability.json"
FEATURES = ["loss_plateau_score", "lr_decay_benefit", "gpu_hours_remaining_vs_budget", "epochs_since_improvement"]
SYMS = sympy.symbols(FEATURES)
GRID = np.random.default_rng(0).random((4000, len(FEATURES)))
EFFECT_MIN = 5.0  # score points (0-100 scale) over the feature's full range


def compile_formula(text: str):
    expr = sympy.sympify(text, locals=dict(zip(FEATURES, SYMS)))
    fn = sympy.lambdify(SYMS, expr, "numpy")
    used = sorted(str(s) for s in expr.free_symbols)
    terms = len(sympy.Add.make_args(sympy.expand(expr)))
    return fn, used, terms


def evaluate(fn, X):
    out = np.asarray(fn(*X.T), dtype=float)
    return np.clip(np.broadcast_to(out, len(X)), 0, 100)


def effects(fn, grid=GRID, lo_v=None, hi_v=None) -> dict[str, float]:
    """Partial-dependence range: mean score at feature=hi minus at feature=lo, others from grid."""
    lo_v = np.zeros(len(FEATURES)) if lo_v is None else lo_v
    hi_v = np.ones(len(FEATURES)) if hi_v is None else hi_v
    res = {}
    for j, name in enumerate(FEATURES):
        hi, lo = grid.copy(), grid.copy()
        hi[:, j], lo[:, j] = hi_v[j], lo_v[j]
        res[name] = float(evaluate(fn, hi).mean() - evaluate(fn, lo).mean())
    return res


def collect(result):
    rows = []
    for panel, modes in result["protocols"].items():
        if not isinstance(modes, dict):
            continue
        for mode, block in modes.items():
            if not isinstance(block, dict) or "folds" not in block:
                continue
            for fold, entry in flatten(block["folds"]):
                for k, fit in enumerate(entry.get("kan", [])):
                    for label in ("hindsight", "rule"):
                        meta = fit.get(label) or {}
                        rows.append({"panel": panel, "mode": mode, "fold": fold,
                                     "seed": meta.get("seed", k), "label": label,
                                     "formula": meta.get("formula")})
    return rows


def flatten(folds, prefix=""):
    for name, entry in folds.items():
        if isinstance(entry, dict) and "kan" in entry:
            yield prefix + name, entry
        elif isinstance(entry, dict):
            yield from flatten(entry, prefix + name + "/")


def pairwise_spearman(scores: list[np.ndarray]) -> list[float]:
    vals = []
    for a, b in itertools.combinations(scores, 2):
        if a.std() == 0 or b.std() == 0:
            continue
        vals.append(float(spearmanr(a, b).statistic))
    return vals


def real_reference(per_bench: int = 1000) -> dict[str, tuple]:
    """Per x5 mode: observed decision points (per_bench per benchmark, seed 0) and the
    5th/95th feature percentiles used as the low/high settings for partial dependence."""
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO

    from experiments import benchmark as B
    from experiments import generalization as G
    from experiments.jmlr import phase2_public as L
    assert L.COLS == FEATURES
    groups = {}
    for w in G.WORKLOAD_LABELS:
        path = B.REPO_ROOT / "experiments" / "data_v2" / f"curves_{w}.jsonl"
        groups[f"own_v2/{w}"] = [{**json.loads(x), "run_id": f"{w}/{json.loads(x)['run_id']}"}
                                 for x in path.open(encoding="utf-8") if x.strip()]
    for bench, path in (("lcbench", L.OUTPUT), ("nb201", L.NB201_OUTPUT), ("pd1", L.PD1_OUTPUT)):
        workloads, _ = L.read_public(path, bench)
        groups.update({f"{bench}/{n}": v for n, v in workloads.items()})
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        cohort = L.prepare(groups)
    rng = np.random.default_rng(0)
    out = {}
    for m, mode in enumerate(L.MODES):
        parts = []
        for bench in ("own_v2", "lcbench", "nb201", "pd1"):
            ix = np.concatenate([cohort.groups[g] for g in groups if g.startswith(bench + "/")])
            valid = np.isfinite(cohort.y[ix].reshape(-1))
            X = np.asarray(cohort.X[m, ix]).reshape(-1, len(FEATURES))[valid]
            parts.append(X[rng.choice(len(X), size=min(per_bench, len(X)), replace=False)])
        grid = np.concatenate(parts)
        out[mode] = (grid, np.percentile(grid, 5, axis=0), np.percentile(grid, 95, axis=0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", choices=("unit", "real"), default="unit")
    args = ap.parse_args()
    ref = real_reference() if args.reference == "real" else None
    out_path = OUT if ref is None else OUT.with_name("formula_stability_real.json")
    rows = collect(json.loads(SRC.read_text(encoding="utf-8")))
    for r in rows:
        if r["formula"] is None:
            continue
        fn, used, terms = compile_formula(r["formula"])
        grid, lo_v, hi_v = ref[r["mode"]] if ref else (GRID, None, None)
        r["scores"] = evaluate(fn, grid)
        r["used"], r["terms"], r["effects"] = used, terms, effects(fn, grid, lo_v, hi_v)
    reference = ("4,000 uniform points in [0,1]^4, seed 0" if ref is None else
                 "observed decision points, 1,000 per benchmark (own v2, LCBench, NB201, PD1), seed 0, "
                 "per x5 mode; effects = feature at its 95th minus 5th percentile")
    summary = {"n_fits": len(rows), "reference": reference,
               "percentiles_5_95": {m: [lo.tolist(), hi.tolist()] for m, (_, lo, hi) in ref.items()} if ref else None,
               "effect_threshold": EFFECT_MIN, "by_label": {}}
    for label in ("hindsight", "rule"):
        sub = [r for r in rows if r["label"] == label]
        ok = [r for r in sub if "scores" in r]
        direction = {f: {"positive": 0, "negative": 0, "negligible": 0} for f in FEATURES}
        size = defaultdict(list)
        for r in ok:
            for f, e in r["effects"].items():
                size[f].append(e)
                direction[f]["positive" if e >= EFFECT_MIN else "negative" if e <= -EFFECT_MIN else "negligible"] += 1
        seed_rho, fold_rho, per_panel = [], [], {}
        groups = defaultdict(list)
        for r in ok:
            groups[(r["panel"], r["mode"], r["fold"])].append(r)
        panel_means = defaultdict(list)
        for (panel, mode, fold), members in groups.items():
            seed_rho += pairwise_spearman([m["scores"] for m in members])
            panel_means[(panel, mode)].append(np.mean([m["scores"] for m in members], axis=0))
        for (panel, mode), means in panel_means.items():
            rho = pairwise_spearman(means)
            fold_rho += rho
            if rho:
                per_panel[f"{panel}/{mode}"] = {"folds": len(means), "median_rho": float(np.median(rho)),
                                               "min_rho": float(np.min(rho))}
        cross_rho = []  # across panels, within one x5 mode (the reference grid is per mode)
        for mode in {m for _, m in panel_means}:
            cross_rho += pairwise_spearman([np.mean(v, axis=0) for (_, m), v in panel_means.items() if m == mode])
        q = lambda v: [float(x) for x in np.percentile(v, [10, 50, 90])] if v else None
        summary["by_label"][label] = {
            "fits": len(sub), "fully_symbolic": len(ok),
            "terms_median": float(np.median([r["terms"] for r in ok])) if ok else None,
            "features_used_share": {f: sum(f in r["used"] for r in ok) / len(ok) for f in FEATURES} if ok else None,
            "effect_direction_counts": direction,
            "effect_size_p10_p50_p90": {f: q(size[f]) for f in FEATURES},
            "seed_spearman_p10_p50_p90": q(seed_rho),
            "fold_spearman_p10_p50_p90": q(fold_rho),
            "cross_panel_spearman_p10_p50_p90": q(cross_rho),
            "per_panel": per_panel,
        }
    out_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_panel"}
                      for k, v in summary["by_label"].items()}, indent=1))


if __name__ == "__main__":
    main()
