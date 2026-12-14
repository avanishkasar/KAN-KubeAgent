"""Phase 1b: learned and extrapolation baselines on the recorded curves.

    .venv-p1/Scripts/python -m experiments.jmlr.phase1_learned [--no-pysr]

EBM (InterpretML) and PySR are fitted to the same hindsight labels as the
KAN gate and replayed at the same threshold sweep. The learning-curve
extrapolation rule follows Domhan et al. (IJCAI 2015) in spirit but uses a
least-squares fit of a small parametric family ensemble instead of MCMC
(documented approximation). Writes experiments/results/jmlr/phase1_learned.json.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
from scipy.optimize import curve_fit

from experiments import benchmark as B
from experiments import generalization as G
from experiments.jmlr.phase1_replay import (THRESHOLDS, REGRET_BUDGETS, Clusters, agg, frontier_area,
                                            frontier_best, outcomes_from_stops, stop_threshold, T, OUT)
from kan_gate.train import rows_to_tensors

warnings.filterwarnings("ignore")

# ---- Domhan-style parametric families (loss decreasing in epoch x >= 1)
FAMS = {
    "pow3": (lambda x, c, a, al: c + a * x ** (-al), [0.1, 1.0, 0.5]),
    "exp3": (lambda x, c, a, b: c + a * np.exp(-b * x), [0.1, 1.0, 0.1]),
    "logpower": (lambda x, c, a, b: c + a / (1 + (x / np.exp(b)) ** 1.0), [0.1, 1.0, 1.0]),
    "janoschek": (lambda x, c, a, b: c + a * np.exp(-b * x ** 0.5), [0.1, 1.0, 0.3]),
    "hill-like": (lambda x, c, a, b: c + a / (1 + b * x), [0.1, 1.0, 0.1]),
}


def predicted_best_future(val, t):
    x = np.arange(1, t + 1, dtype=float)
    y = np.asarray(val[:t], dtype=float)
    xf = np.arange(t + 1, T + 1, dtype=float)
    preds = []
    for f, p0 in FAMS.values():
        try:
            p, _ = curve_fit(f, x, y, p0=[min(y) * 0.9, max(y) - min(y) + 1e-3, p0[2]], maxfev=4000)
            yp = f(xf, *p)
            if np.all(np.isfinite(yp)):
                preds.append(float(np.min(yp)))
        except Exception:
            pass
    return preds


def stop_extrapolation(run, tau, mode):
    """Stop at the first decision epoch where the extrapolated best future
    loss improves on the best so far by less than tau (relative). mode:
    'mean' uses the ensemble mean, 'all' requires every family to agree."""
    val = run["val_loss"]
    for p in run["points"]:
        t = p["epochs_seen"]
        preds = predicted_best_future(val, t)
        if not preds:
            continue
        best = min(val[:t])
        gains = [(best - q) / best for q in preds]
        g = np.mean(gains) if mode == "mean" else max(gains)
        if g < tau:
            return t
    return T


def learned_traces(data, proto, use_pysr):
    from interpret.glassbox import ExplainableBoostingRegressor
    folds = []
    if proto == "lowo":
        for w in data:
            folds.append(([r for v in data if v != w for r in data[v]], data[w], w))
    else:
        for w, runs in data.items():
            for s in sorted({r["seed"] for r in runs}):
                folds.append(([r for r in runs if r["seed"] != s], [r for r in runs if r["seed"] == s], f"{w}/s{s}"))
    tr, info = {}, {}
    for train, test, tag in folds:
        rows = B.rows_from(train, B.TAU)
        X, y = rows_to_tensors(rows)
        X, y = X.numpy(), y.numpy()[:, 0]
        models = {
            "EBM, no interactions (hindsight)": ExplainableBoostingRegressor(interactions=0, random_state=0),
            "EBM, default interactions (hindsight)": ExplainableBoostingRegressor(random_state=0),
        }
        if use_pysr and proto == "lowo":
            from pysr import PySRRegressor
            models["PySR {+,-,*,sin} (hindsight)"] = PySRRegressor(
                binary_operators=["+", "-", "*"], unary_operators=["sin"], niterations=40,
                maxsize=25, random_state=0, deterministic=True, parallelism="serial",
                progress=False, verbosity=0, temp_equation_file=True)
        for name, m in models.items():
            t0 = time.time()
            m.fit(X, y)
            fit_s = time.time() - t0
            d = tr.setdefault(name, {})
            for r in test:
                d[r["run_id"]] = np.clip(m.predict(r["X"]), 0, 100)
            meta = {"fold": tag, "fit_seconds": fit_s}
            if "PySR" in name:
                best = m.get_best()
                meta.update({"formula": str(best["sympy_format"]), "complexity": int(best["complexity"])})
            info.setdefault(name, []).append(meta)
        print(f"  {proto} {tag} done", flush=True)
    return tr, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pysr", action="store_true")
    a = ap.parse_args()
    data = G.load_workloads()
    C = Clusters(data)
    ids = C.ids
    by_id = {r["run_id"]: r for w in data for r in data[w]}
    res = {"notes": "Extrapolation = least-squares ensemble of 5 parametric families (approximation of Domhan et al. 2015, no MCMC); "
                    "learned gates replayed with the paper's threshold rule; single fit per fold (deterministic seeds)."}

    # extrapolation rules need no training: identical in both protocols
    ex = {}
    t0 = time.time()
    for mode in ("mean", "all"):
        for tau in (0.005, 0.01, 0.02, 0.05):
            ex[(mode, tau)] = {i: stop_extrapolation(by_id[i], tau, mode) for i in ids}
    print(f"extrapolation done {time.time() - t0:.0f}s", flush=True)
    pts = {m: [] for m in ("mean", "all")}
    res["extrapolation"] = {}
    for (mode, tau), stops in ex.items():
        o = agg(outcomes_from_stops(by_id, stops), ids)
        res["extrapolation"][f"{mode}, tau={tau}"] = o
        pts[mode].append((o["saved_pct"], o["regret_pct"]))
    res["extrapolation_frontier"] = {m: {**{f"max_saved_at_regret<={b}%": frontier_best(v, b) for b in REGRET_BUDGETS},
                                         "area_saved_up_to_1pct": frontier_area(v)} for m, v in pts.items()}

    for proto in ("lowo", "within"):
        tr, info = learned_traces(data, proto, not a.no_pysr)
        P = {}
        for name, d in tr.items():
            frontier = []
            for thr in THRESHOLDS:
                o = agg(outcomes_from_stops(by_id, {i: stop_threshold(by_id[i], d[i], thr) for i in ids}), ids)
                frontier.append((o["saved_pct"], o["regret_pct"]))
            at75 = agg(outcomes_from_stops(by_id, {i: stop_threshold(by_id[i], d[i], 75) for i in ids}), ids)
            sv = {i: 100 * (1 - stop_threshold(by_id[i], d[i], 75) / T) for i in ids}
            P[name] = {"at_threshold_75": at75, "saved_ci": C.boot(sv)[1:],
                       **{f"max_saved_at_regret<={b}%": frontier_best(frontier, b) for b in REGRET_BUDGETS},
                       "area_saved_up_to_1pct": frontier_area(frontier), "fits": info[name]}
        res[proto] = P
        print(f"analysed {proto}", flush=True)
    json.dump(res, open(OUT / "phase1_learned.json", "w"), indent=1, default=float)
    print("wrote", OUT / "phase1_learned.json", flush=True)


if __name__ == "__main__":
    main()
