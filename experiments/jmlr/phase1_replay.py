"""Phase 1 (JMLR revision): replay-only analyses on the 144 recorded curves.

Run from the repository root:
    python -m experiments.jmlr.phase1_replay --stage fit      # refit gates, store score traces
    python -m experiments.jmlr.phase1_replay --stage analyse  # statistics, baselines, sweeps
    python -m experiments.jmlr.phase1_replay --stage all

Nothing here changes the paper's existing pipeline; it reuses its features,
hindsight labels, replay and regret definitions (experiments/benchmark.py,
experiments/generalization.py) and writes to experiments/results/jmlr/.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import itertools
import json
from os import devnull
import pickle
import statistics
import time

import numpy as np
import sympy
import torch
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Lasso, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor

from experiments import benchmark as B
from experiments import generalization as G
from experiments.jmlr.replay_resources import wait_for_memory
from kan_gate.features import FEATURE_NAMES
from kan_gate.gate import ADJUST_LR_MAX, KANGate
from kan_gate.reference_policy import reference_decision
from kan_gate.train import rows_to_tensors

OUT = B.RESULTS_DIR / "jmlr"
OUT.mkdir(parents=True, exist_ok=True)
TRACES = OUT / "phase1_traces.pkl"
RESULT = OUT / "phase1_replay.json"

T = 40
SEEDS = list(range(10))
TAU_SEEDS = list(range(5))
TAUS = [0.02, 0.03, 0.05, 0.075, 0.10]
THRESHOLDS = [50 + 2.5 * i for i in range(19)]          # 50 .. 95
TAIL_THRESHOLDS = [96.0, 97.0, 98.0, 99.0, 99.5, 99.9, 100.0]
SCORE_PERCENTILES = [50, 60, 70, 80, 90, 95, 97, 98, 99, 99.5, 99.9, 100]
NO_STOP_THRESHOLD = 101.0
REGRET_BUDGETS = [0.25, 0.5, 1.0]                       # percent
SUBSAMPLE_N = [9, 18, 36, 72, 108]
SUBSAMPLE_REPEATS = 5
N_BOOT = 10000
X5 = FEATURE_NAMES.index("epochs_since_improvement")
SYMS = [sympy.Symbol(n) for n in FEATURE_NAMES]

KAN_H = "KAN (hindsight)"
KAN_SPLINE = "KAN spline, before symbolic fixing (hindsight)"
KAN_R = "KAN (rule labels)"


def calibrated_thresholds(training_scores: np.ndarray) -> np.ndarray:
    """Common slots across folds, with numerical quantiles set on source scores."""
    if not training_scores.size or not np.isfinite(training_scores).all():
        raise ValueError("Calibration requires finite training-fold scores")
    scores = np.clip(training_scores, 0, 100)
    return np.concatenate((THRESHOLDS, TAIL_THRESHOLDS,
                           np.percentile(scores, SCORE_PERCENTILES), [NO_STOP_THRESHOLD]))


def calibrated_settings() -> list[float | str]:
    return [*THRESHOLDS, *TAIL_THRESHOLDS,
            *(f"source p{q:g}" for q in SCORE_PERCENTILES), "full budget"]


# ----------------------------------------------------------------------------- fitting

def fit_kan_full(rows: Sequence[tuple[dict[str, float], float | str]], seed: int, X_test: np.ndarray,
                 *, source_symbolic: bool = True) -> tuple[KANGate, np.ndarray, np.ndarray, dict]:
    """Score the pre-fixing spline and the gate symbolized on source training activations."""
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(rows), generator=g).tolist()
    rows = [rows[i] for i in order]
    split = int(len(rows) * 0.8)
    X_tr, y_tr = rows_to_tensors(rows[:split])
    X_va, y_va = rows_to_tensors(rows[split:])
    gate = KANGate(seed=seed)
    t0 = time.time()
    gate.fit(X_tr, y_tr, steps=B.KAN_STEPS, lamb=0.01, test_X=X_va, test_y=y_va)
    fit_s = time.time() - t0
    xt = torch.tensor(X_test, dtype=torch.float32)
    with torch.no_grad():
        spline = gate.model(xt).numpy()[:, 0]
        if source_symbolic:
            # auto_symbolic fits on the cached activations from the last forward pass.
            gate.model(X_tr)
    formula = gate.formula()
    with torch.no_grad():
        symbolic = gate.model(xt).numpy()[:, 0]
    n_params = int(sum(p.numel() for p in gate.model.parameters() if p.requires_grad))
    t1 = time.time()
    with torch.no_grad():
        for _ in range(200):
            gate.model(xt[:1])
    infer_us = (time.time() - t1) / 200 * 1e6
    return gate, np.clip(spline, 0, 100), np.clip(symbolic, 0, 100), {
        "formula": formula, "fit_seconds": fit_s, "n_params": n_params, "infer_us": infer_us}


def formula_structure(formula: str) -> dict:
    rhs = formula.split("=", 1)[1].strip()
    try:
        expr = sympy.expand(sympy.sympify(rhs, locals={n: s for n, s in zip(FEATURE_NAMES, SYMS)}))
    except Exception:
        return {"parsed": False}
    terms = sympy.Add.make_args(expr)
    mixed = [str(t) for t in terms if len(t.free_symbols) > 1]
    used = sorted({str(s) for s in expr.free_symbols})
    return {"parsed": True, "n_terms": len(terms), "additive": not mixed,
            "n_mixed_terms": len(mixed), "features_used": used}


def split_traces(train_runs, test_runs, tau, seeds, full=True, *,
                 source_thresholds: dict[str, list[list[float]]] | None = None):
    """Score held-out decision points and optionally calibrate on source scores."""
    rows = B.rows_from(train_runs, tau)
    X_tr, y_tr = rows_to_tensors(rows)
    X, y = X_tr.numpy(), y_tr.numpy()[:, 0]
    Xt = np.concatenate([r["X"] for r in test_runs])
    calibrate = source_thresholds is not None
    evaluation = np.concatenate((Xt, X)) if calibrate else Xt
    sizes = [len(r["X"]) for r in test_runs]
    cuts = np.cumsum([0] + sizes)
    per_run = lambda s: {r["run_id"]: s[cuts[i]:cuts[i + 1]] for i, r in enumerate(test_runs)}  # noqa: E731
    yt = np.concatenate([[p["target"] for p in B.decision_points(
        r["val_loss"], r["grad_norm"], B.DEFAULT_CHECK_EVERY, B.DEFAULT_FIRST_CHECK, tau)]
        for r in test_runs])

    tr: dict[str, list[dict]] = {}
    info: dict[str, list[dict]] = {}

    def add(name, scores, meta=None):
        if source_thresholds is not None:
            source_thresholds.setdefault(name, []).append(calibrated_thresholds(scores[len(Xt):]).tolist())
        tr.setdefault(name, []).append(per_run(np.clip(scores[:len(Xt)], 0, 100)))
        if meta is not None:
            info.setdefault(name, []).append(meta)

    def timed(model, Xfit, yfit, cols=None):
        t0 = time.time()
        model.fit(Xfit if cols is None else Xfit[:, cols], yfit)
        fit_s = time.time() - t0
        pred = model.predict(evaluation if cols is None else evaluation[:, cols])
        return pred, fit_s

    for seed in seeds:
        _, spline, symbolic, meta = fit_kan_full(rows, seed, evaluation)
        sp, sy = spline[:len(Xt)], symbolic[:len(Xt)]
        b_sp, b_sy = B.banded(sp), B.banded(sy)
        meta.update(formula_structure(meta["formula"]))
        meta.update({
            "heldout_band_agreement": float((b_sp == b_sy).mean()),
            "heldout_stop_agreement": float(((sp >= ADJUST_LR_MAX) == (sy >= ADJUST_LR_MAX)).mean()),
            "heldout_mae_spline_vs_symbolic": float(np.abs(sp - sy).mean()),
            "heldout_mae_symbolic_vs_target": float(np.abs(sy - yt).mean()),
            "heldout_mae_spline_vs_target": float(np.abs(sp - yt).mean()),
        })
        add(KAN_H, symbolic, meta)
        add(KAN_SPLINE, spline)
        if not full:
            continue
        rule_rows = [(f, reference_decision(f)) for f, _ in rows]
        _, _, sym_r, meta_r = fit_kan_full(rule_rows, seed, evaluation)
        meta_r.update(formula_structure(meta_r["formula"]))
        add(KAN_R, sym_r, meta_r)
        mlp = MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=3000, random_state=seed,
                           early_stopping=True)
        p, s = timed(mlp, X, y)
        add("MLP 32-32 (hindsight)", p, {"fit_seconds": s, "n_params": int(
            sum(c.size for c in mlp.coefs_) + sum(c.size for c in mlp.intercepts_))})
        mlp3 = MLPRegressor(hidden_layer_sizes=(3,), max_iter=5000, random_state=seed,
                            early_stopping=True)
        p, s = timed(mlp3, X, y)
        add("MLP 5-3-1, KAN-sized (hindsight)", p, {"fit_seconds": s, "n_params": 22})

    if full:
        det = {
            "Ridge (hindsight)": (Ridge(alpha=1e-3), None),
            "L1-sparse linear (hindsight)": (Lasso(alpha=0.5, max_iter=20000), None),
            "Tree depth-3 (hindsight)": (DecisionTreeRegressor(max_depth=3, random_state=0), None),
            "Stump, depth-1 tree (hindsight)": (DecisionTreeRegressor(max_depth=1, random_state=0), None),
            "x5 only, ridge (hindsight)": (Ridge(alpha=1e-3), [X5]),
            "x5 only, isotonic (hindsight)": (IsotonicRegression(increasing=True, out_of_bounds="clip"), X5),
        }
        for k in range(5):
            if k != X5:
                det[f"x5 + x{k + 1}, ridge (hindsight)"] = (Ridge(alpha=1e-3), [X5, k])
        for name, (model, cols) in det.items():
            if isinstance(model, IsotonicRegression):
                t0 = time.time()
                model.fit(X[:, cols], y)
                s = time.time() - t0
                p = model.predict(evaluation[:, cols])
                n_par = int(len(model.X_thresholds_) * 2)
            else:
                p, s = timed(model, X, y, cols)
                n_par = int(np.count_nonzero(getattr(model, "coef_", [])) + 1) if hasattr(model, "coef_") \
                    else int(model.tree_.node_count)
            for _ in seeds:            # deterministic: same trace for every seed slot
                add(name, p, {"fit_seconds": s, "n_params": n_par})
    return tr, info


def headline_folds(data: dict[str, list[dict]]) -> list[tuple[str, str, list[dict], list[dict]]]:
    folds = [
        ("lowo", workload, [r for w in data if w != workload for r in data[w]], runs)
        for workload, runs in data.items()
    ]
    for workload, runs in data.items():
        for seed in sorted({run["seed"] for run in runs}):
            train = [run for run in runs if run["seed"] != seed]
            test = [run for run in runs if run["seed"] == seed]
            folds.append(("within", f"{workload}/seed{seed}", train, test))
    return folds


def fit_headline_fold(train: list[dict], test: list[dict], tau: float, seeds: list[int],
                      quiet: bool) -> tuple[dict, dict]:
    if quiet:
        with open(devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            return split_traces(train, test, tau, seeds)
    return split_traces(train, test, tau, seeds)


def save_headline_traces(store: dict) -> None:
    temp = TRACES.with_suffix(".pkl.part")
    try:
        with temp.open("wb") as stream:
            pickle.dump(store, stream)
        temp.replace(TRACES)
    finally:
        temp.unlink(missing_ok=True)


def stage_fit(data: dict[str, list[dict]], *, headline_only: bool = False, workers: int = 1,
              resume: bool = False) -> None:
    store = {"within": {"traces": {}, "info": {}}, "lowo": {"traces": {}, "info": {}},
             "tau": {}, "subsample": []}
    if resume and TRACES.is_file():
        with TRACES.open("rb") as stream:
            store = pickle.load(stream)

    def merge(proto, tr, info, tag):
        for name, lst in tr.items():
            dst = store[proto]["traces"].setdefault(name, [dict() for _ in lst])
            for d, s in zip(dst, lst):
                d.update(s)
        for name, lst in info.items():
            store[proto]["info"].setdefault(name, []).extend({**m, "split": tag} for m in lst)

    t0 = time.time()
    folds = headline_folds(data)
    for protocol in ("lowo", "within"):
        targets = [(tag, train, test) for kind, tag, train, test in folds if kind == protocol]
        if protocol in store.get("completed_protocols", ()):
            print(f"Skipping completed {protocol}", flush=True)
            continue
        if headline_only:
            wait_for_memory()
        if workers == 1:
            for tag, train, test in targets:
                traces, info = fit_headline_fold(train, test, B.TAU, SEEDS, headline_only)
                merge(protocol, traces, info, tag)
                print(f"[{time.time() - t0:6.0f}s] {protocol} {tag}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as executor:
                pending = [executor.submit(fit_headline_fold, train, test, B.TAU, SEEDS, headline_only)
                           for _, train, test in targets]
                for (tag, _, _), future in zip(targets, pending, strict=True):
                    traces, info = future.result()
                    merge(protocol, traces, info, tag)
                    print(f"[{time.time() - t0:6.0f}s] {protocol} {tag}", flush=True)
        store.setdefault("completed_protocols", []).append(protocol)
        save_headline_traces(store)
    if headline_only:
        return

    # tau sweep (LOWO; KAN only, learned with tau labels; baselines cheap)
    for tau in TAUS:
        acc = {}
        for w in data:
            tr, _ = split_traces([r for v in data if v != w for r in data[v]], data[w], tau,
                                 TAU_SEEDS, full=False)
            for name, lst in tr.items():
                dst = acc.setdefault(name, [dict() for _ in lst])
                for d, s in zip(dst, lst):
                    d.update(s)
            # ridge and x5-only for the same tau (deterministic)
            rows = B.rows_from([r for v in data if v != w for r in data[v]], tau)
            Xr, yr = rows_to_tensors(rows)
            Xr, yr = Xr.numpy(), yr.numpy()[:, 0]
            for name, cols in (("Ridge (hindsight)", None), ("x5 only, ridge (hindsight)", [X5])):
                m = Ridge(alpha=1e-3).fit(Xr if cols is None else Xr[:, cols], yr)
                d = acc.setdefault(name, [dict()])[0]
                for r in data[w]:
                    d[r["run_id"]] = np.clip(m.predict(r["X"] if cols is None else r["X"][:, cols]), 0, 100)
        store["tau"][tau] = acc
        print(f"[{time.time() - t0:6.0f}s] tau {tau}", flush=True)
    pickle.dump(store, open(TRACES, "wb"))

    # gate quality vs number of training curves (LOWO, KAN seed 0, ridge)
    rng = np.random.default_rng(0)
    for n in SUBSAMPLE_N:
        for rep in range(SUBSAMPLE_REPEATS):
            acc = {}
            for w in data:
                pool = [r for v in data if v != w for r in data[v]]
                pick = [pool[i] for i in rng.choice(len(pool), size=n, replace=False)]
                tr, _ = split_traces(pick, data[w], B.TAU, [rep], full=False)
                rows = B.rows_from(pick, B.TAU)
                Xr, yr = rows_to_tensors(rows)
                m = Ridge(alpha=1e-3).fit(Xr.numpy(), yr.numpy()[:, 0])
                tr["Ridge (hindsight)"] = [{r["run_id"]: np.clip(m.predict(r["X"]), 0, 100) for r in data[w]}]
                for name, lst in tr.items():
                    if name == KAN_SPLINE:
                        continue
                    acc.setdefault(name, {}).update(lst[0])
            store["subsample"].append({"n": n, "rep": rep, "traces": acc})
        print(f"[{time.time() - t0:6.0f}s] subsample n={n}", flush=True)
    pickle.dump(store, open(TRACES, "wb"))
    print(f"fit stage done in {time.time() - t0:.0f}s", flush=True)


# ----------------------------------------------------------------------------- stop rules

def stop_threshold(run, scores, thr):
    for p, s in zip(run["points"], scores):
        if s >= thr:
            return p["epochs_seen"]
    return T


def stop_patience_delta(val, patience, delta, ema=None):
    v = val
    if ema is not None:
        v, m = [], val[0]
        for x in val:
            m = ema * m + (1 - ema) * x
            v.append(m)
    best, since = v[0], 0
    for e in range(2, len(v) + 1):
        if v[e - 1] < best * (1 - delta):
            best, since = v[e - 1], 0
        else:
            since += 1
        if since >= patience:
            return e
    return len(v)


def stop_gl(val: Sequence[float] | NDArray[np.float64], alpha: float, *,
            fallback: int | None = None) -> int:
    best = val[0]
    for e in range(1, len(val) + 1):
        best = min(best, val[e - 1])
        if 100 * (val[e - 1] / best - 1) > alpha:
            return e
    return len(val) if fallback is None else fallback


def stop_pq(val, trn, alpha, k=5):
    best = val[0]
    for e in range(1, len(val) + 1):
        best = min(best, val[e - 1])
        if e % k == 0:
            strip = trn[e - k:e]
            prog = 1000 * (sum(strip) / (k * min(strip)) - 1)
            gl = 100 * (val[e - 1] / best - 1)
            if prog > 0 and gl / prog > alpha:
                return e
    return len(val)


def stop_up(val: Sequence[float] | NDArray[np.float64], s: int, k: int = 5, *,
            fallback: int | None = None) -> int:
    ups, prev = 0, None
    for e in range(k, len(val) + 1, k):
        if prev is not None:
            ups = ups + 1 if val[e - 1] > prev else 0
            if ups >= s:
                return e
        prev = val[e - 1]
    return len(val) if fallback is None else fallback


def rule_families(run):
    """Every parameterised non-learned rule: {family: {param: stop_epoch}}."""
    val, trn = run["val_loss"], run["train_loss"]
    out = {
        "Patience (min_delta 0)": {p: B.stop_patience(run, p) for p in range(1, 21)},
        "Patience x min_delta": {(p, d): stop_patience_delta(val, p, d) for p in range(1, 21)
                                 for d in (0.0, 0.001, 0.005, 0.01, 0.02)},
        "Patience on EMA loss": {(p, a): stop_patience_delta(val, p, 0.0, ema=a) for p in range(1, 21)
                                 for a in (0.3, 0.6)},
        "Prechelt GL": {a: stop_gl(val, a) for a in (0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30)},
        "Prechelt PQ": {a: stop_pq(val, trn, a) for a in (0.1, 0.25, 0.5, 0.75, 1, 2, 3, 5)},
        "Prechelt UP": {s: stop_up(val, s) for s in (1, 2, 3, 4)},
        "Fixed epoch budget": {e: e for e in range(4, 41, 2)},
    }
    return out


# ----------------------------------------------------------------------------- statistics

class Clusters:
    def __init__(self, data):
        self.ids = [r["run_id"] for w in data for r in data[w]]
        self.wl = {r["run_id"]: w for w in data for r in data[w]}
        self.sd = {r["run_id"]: r["seed"] for w in data for r in data[w]}
        self.workloads = list(data)
        self.seeds = sorted({r["seed"] for w in data for r in data[w]})

    def cluster_means(self, per_run: dict, ids=None):
        ids = ids or self.ids
        M = np.full((len(self.workloads), len(self.seeds)), np.nan)
        for wi, w in enumerate(self.workloads):
            for si, s in enumerate(self.seeds):
                v = [per_run[i] for i in ids if self.wl[i] == w and self.sd[i] == s]
                if v:
                    M[wi, si] = np.mean(v)
        return M

    def boot(self, per_run: dict, n=N_BOOT, seed=0, ids=None):
        """Two-stage cluster bootstrap: workloads with replacement, then seeds
        within each drawn workload with replacement. Equal cluster sizes, so
        the mean of runs equals the mean of cluster means (nan-aware when a
        run was excluded)."""
        M = self.cluster_means(per_run, ids)
        rng = np.random.default_rng(seed)
        W, S = M.shape
        wi = rng.integers(0, W, size=(n, W))
        si = rng.integers(0, S, size=(n, W, S))
        draws = M[wi[:, :, None], si]
        stats = np.nanmean(draws.reshape(n, -1), axis=1)
        return float(np.nanmean(M)), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))

    def signflip_p(self, diff: dict, ids=None):
        """Exact paired sign-flip test on the 12 (workload, seed) cluster mean
        differences (two-sided, statistic = mean)."""
        M = self.cluster_means(diff, ids).ravel()
        M = M[~np.isnan(M)]
        obs = abs(M.mean())
        cnt = 0
        signs = list(itertools.product((1, -1), repeat=len(M)))
        for sg in signs:
            if abs((M * np.array(sg)).mean()) >= obs - 1e-15:
                cnt += 1
        return cnt / len(signs)


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * p[k]))
        out[k] = run
    return out


def outcomes_from_stops(runs_by_id, stops: dict) -> dict:
    return {i: _outcome_v2(runs_by_id[i], s) for i, s in stops.items()}


def _outcome_v2(run, stop_epoch):
    """Paper outcome plus regret on the disjoint test split: the checkpoint is
    the best-validation epoch seen up to the stop; the reference is the
    best-validation checkpoint of the full run (what training to T keeps)."""
    o = _outcome_v1(run, stop_epoch)
    if "test_loss" in run:
        val, test = run["val_loss"], run["test_loss"]
        ck = val.index(min(val[:stop_epoch]))
        ref = val.index(min(val))
        o["test_regret"] = (test[ck] - test[ref]) / test[ref]
    return o


_outcome_v1 = B.outcome


def agg(outs: dict, ids) -> dict:
    reg = np.array([outs[i]["regret"] for i in ids]) * 100
    stop = np.array([outs[i]["stop_epoch"] for i in ids])
    k = int(sum(outs[i]["regret"] > B.REGRET_FAIL for i in ids))
    srt = np.sort(reg)
    cut = int(round(0.1 * len(srt)))
    extra = {}
    if all("test_regret" in outs[i] for i in ids):
        tr = np.array([outs[i]["test_regret"] for i in ids]) * 100
        extra = {"test_regret_pct": float(tr.mean()), "test_regret_median_pct": float(np.median(tr)),
                 "test_premature_k": int((tr > 100 * B.REGRET_FAIL).sum())}
    return {**extra, "saved_pct": float(100 * (1 - stop.mean() / T)), "regret_pct": float(reg.mean()),
            "regret_median_pct": float(np.median(reg)),
            "regret_trimmed10_pct": float(srt[cut:len(srt) - cut].mean()),
            "regret_max_pct": float(reg.max()), "premature_k": k, "n": len(ids)}


def seed_avg(per_seed_outs: list[dict]) -> dict:
    ids = per_seed_outs[0].keys()
    out = {}
    for i in ids:
        out[i] = {"regret": statistics.mean(o[i]["regret"] for o in per_seed_outs),
                  "stop_epoch": statistics.mean(o[i]["stop_epoch"] for o in per_seed_outs)}
        if "test_regret" in per_seed_outs[0][i]:
            out[i]["test_regret"] = statistics.mean(o[i]["test_regret"] for o in per_seed_outs)
    return out


def frontier_best(points, budget):
    """Max savings among (saved, regret) points with regret <= budget (percent)."""
    ok = [s for s, r in points if r <= budget + 1e-12]
    return max(ok) if ok else None


def frontier_area(points, cap=1.0):
    """Area under the step frontier max-savings(regret <= r) for r in [0, cap],
    normalised by cap (= mean achievable savings over that regret range)."""
    grid = np.linspace(0, cap, 201)
    vals = [frontier_best(points, g) or 0.0 for g in grid]
    return float(np.mean(vals))


def regime(run):
    v = run["val_loss"]
    best = min(v)
    be = v.index(best) + 1
    if best >= 0.95 * v[0]:
        return "no-train (best >= 0.95 x epoch-1 loss)"
    if be >= T - 4:
        return "still improving (best in last 5 epochs)"
    if v[-1] >= 1.10 * best:
        return "overfit/unstable (final >= 1.1 x best)"
    return "converged plateau"


def stage_analyse(data):
    store = pickle.load(open(TRACES, "rb"))
    C = Clusters(data)
    by_id = {r["run_id"]: r for w in data for r in data[w]}
    ids = C.ids
    res = {"config": {"seeds": SEEDS, "taus": TAUS, "thresholds": THRESHOLDS, "n_boot": N_BOOT,
                      "source_symbolic": True,
                      "regret_budgets_pct": REGRET_BUDGETS, "deployed_threshold": ADJUST_LR_MAX,
                      "bootstrap": "two-stage cluster percentile (workload, then seed within workload)",
                      "test": "exact paired sign-flip over 12 (workload, seed) cluster means, Holm-adjusted"}}

    # ---- every policy's per-run outcomes at its deployed setting
    fam = {i: rule_families(by_id[i]) for i in ids}
    fixed = {
        "No early stopping": {i: T for i in ids},
        "Hindsight oracle": {i: B.stop_oracle(by_id[i]) for i in ids},
        "Patience-3": {i: B.stop_patience(by_id[i], 3) for i in ids},
        "Patience-5": {i: B.stop_patience(by_id[i], 5) for i in ids},
        "Patience-8": {i: B.stop_patience(by_id[i], 8) for i in ids},
        "Median stopping rule": {i: B.stop_median(by_id[i], [r for r in data[by_id[i]["workload"]]
                                                              if r["seed"] != by_id[i]["seed"]]) for i in ids},
    }

    # outlier: the run with the highest Patience-8 regret (the paper's 19.9% run)
    p8 = outcomes_from_stops(by_id, fixed["Patience-8"])
    outlier = max(ids, key=lambda i: p8[i]["regret"])
    res["outlier_run"] = {"id": outlier, "patience8_regret_pct": 100 * p8[outlier]["regret"]}
    ids_wo = [i for i in ids if i != outlier]

    for proto in ("lowo", "within"):
        P = {}
        traces = store[proto]["traces"]
        # learned gates at the deployed threshold, per seed
        per_seed = {name: [outcomes_from_stops(by_id, {i: stop_threshold(by_id[i], tr[i], ADJUST_LR_MAX)
                                                       for i in ids}) for tr in lst]
                    for name, lst in traces.items()}
        for name, so in fixed.items():
            per_seed[name] = [outcomes_from_stops(by_id, so)]

        # nested tuning of rule families on the training workloads (lowo) / training seeds (within)
        tuned_choice = {}
        for family in next(iter(fam.values())):
            params = list(fam[ids[0]][family])
            for bud in REGRET_BUDGETS:
                stops, chosen = {}, {}
                folds = data.keys() if proto == "lowo" else [(w, s) for w in data for s in C.seeds]
                for f in folds:
                    if proto == "lowo":
                        tr_ids = [i for i in ids if C.wl[i] != f]
                        te_ids = [i for i in ids if C.wl[i] == f]
                    else:
                        w, s = f
                        tr_ids = [i for i in ids if C.wl[i] == w and C.sd[i] != s]
                        te_ids = [i for i in ids if C.wl[i] == w and C.sd[i] == s]
                    best = None
                    for prm in params:
                        o = agg(outcomes_from_stops(by_id, {i: fam[i][family][prm] for i in tr_ids}), tr_ids)
                        if o["regret_pct"] <= bud and (best is None or o["saved_pct"] > best[0]):
                            best = (o["saved_pct"], prm)
                    prm = best[1] if best else params[-1] if family == "Fixed epoch budget" else max(
                        params, key=lambda q: agg(outcomes_from_stops(by_id, {i: fam[i][family][q] for i in tr_ids}),
                                                  tr_ids)["regret_pct"] * -1)
                    chosen[str(f)] = str(prm)
                    for i in te_ids:
                        stops[i] = fam[i][family][prm]
                key = f"{family}, tuned to train regret <= {bud}%"
                per_seed[key] = [outcomes_from_stops(by_id, stops)]
                tuned_choice[key] = chosen

        # summaries
        kan_avg = seed_avg(per_seed[KAN_H])
        raw_p, rows_out = {}, {}
        for name, so in per_seed.items():
            avg = seed_avg(so)
            row = {"all": agg(avg, ids),
                   "without_outlier": agg(avg, ids_wo),
                   "n_gate_seeds": len(so)}
            # premature counts per seed (k/n), seed SD of savings/regret
            per = [agg(o, ids) for o in so]
            row["seed_sd_saved"] = float(np.std([p["saved_pct"] for p in per]))
            row["seed_sd_regret"] = float(np.std([p["regret_pct"] for p in per]))
            row["premature_k_per_seed_mean"] = float(np.mean([p["premature_k"] for p in per]))
            for sub, sid in (("all", ids), ("without_outlier", ids_wo)):
                sv = {i: 100 * (1 - avg[i]["stop_epoch"] / T) for i in ids}
                rg = {i: 100 * avg[i]["regret"] for i in ids}
                row[sub]["saved_ci"] = C.boot(sv, ids=sid)[1:]
                row[sub]["regret_ci"] = C.boot(rg, seed=1, ids=sid)[1:]
            if name != KAN_H:
                d_reg = {i: 100 * (kan_avg[i]["regret"] - avg[i]["regret"]) for i in ids}
                d_sav = {i: -100 * (kan_avg[i]["stop_epoch"] - avg[i]["stop_epoch"]) / T for i in ids}
                row["kan_minus_this"] = {
                    "regret_diff_pp": C.boot(d_reg, seed=2), "saved_diff_pp": C.boot(d_sav, seed=3),
                    "regret_diff_pp_wo_outlier": C.boot(d_reg, seed=2, ids=ids_wo),
                    "p_regret": C.signflip_p(d_reg), "p_saved": C.signflip_p(d_sav),
                    "p_regret_wo_outlier": C.signflip_p(d_reg, ids=ids_wo)}
                raw_p[name + "|regret"] = row["kan_minus_this"]["p_regret"]
                raw_p[name + "|saved"] = row["kan_minus_this"]["p_saved"]
            rows_out[name] = row
        adj = holm(raw_p)
        for k, v in adj.items():
            name, what = k.split("|")
            rows_out[name]["kan_minus_this"][f"p_{what}_holm"] = v
        P["policies"] = rows_out
        P["tuned_choices"] = tuned_choice

        # threshold sweeps / frontiers
        fr = {}
        for name, lst in traces.items():
            pts = []
            for thr in THRESHOLDS:
                so = [outcomes_from_stops(by_id, {i: stop_threshold(by_id[i], tr[i], thr) for i in ids}) for tr in lst]
                a = agg(seed_avg(so), ids)
                pts.append((a["saved_pct"], a["regret_pct"]))
            fr[name] = pts
        for family in next(iter(fam.values())):
            pts = []
            for prm in fam[ids[0]][family]:
                a = agg(outcomes_from_stops(by_id, {i: fam[i][family][prm] for i in ids}), ids)
                pts.append((a["saved_pct"], a["regret_pct"]))
            fr[family] = pts
        P["frontier_points"] = {k: [[round(s, 3), round(r, 4)] for s, r in v] for k, v in fr.items()}
        P["frontier_summary"] = {k: {**{f"max_saved_at_regret<={b}%": frontier_best(v, b) for b in REGRET_BUDGETS},
                                     "area_saved_up_to_1pct": frontier_area(v)} for k, v in fr.items()}

        # LR regimes
        reg = {i: regime(by_id[i]) for i in ids}
        P["regimes"] = {}
        for name in (KAN_H, "Ridge (hindsight)", "x5 only, ridge (hindsight)", "Patience-8", "Median stopping rule"):
            avg = seed_avg(per_seed[name])
            P["regimes"][name] = {g: agg(avg, [i for i in ids if reg[i] == g]) for g in sorted(set(reg.values()))}
        P["regime_counts"] = {g: sum(1 for i in ids if reg[i] == g) for g in sorted(set(reg.values()))}

        # KAN gate structure and spline-vs-symbolic fidelity
        inf = store[proto]["info"]
        P["kan_structure"] = {}
        for name in (KAN_H, KAN_R):
            ms = inf.get(name, [])
            if not ms:
                continue
            P["kan_structure"][name] = {
                "n_gates": len(ms),
                "n_additive": sum(1 for m in ms if m.get("additive")),
                "n_parsed": sum(1 for m in ms if m.get("parsed")),
                "terms_median": float(np.median([m["n_terms"] for m in ms if m.get("parsed")])),
                "terms_max": int(max(m["n_terms"] for m in ms if m.get("parsed"))),
                "n_params_median": float(np.median([m["n_params"] for m in ms])),
                "fit_seconds_mean": float(np.mean([m["fit_seconds"] for m in ms])),
                "infer_us_mean": float(np.mean([m["infer_us"] for m in ms])),
                **({k: float(np.mean([m[k] for m in ms])) for k in (
                    "heldout_band_agreement", "heldout_stop_agreement", "heldout_mae_spline_vs_symbolic",
                    "heldout_mae_symbolic_vs_target", "heldout_mae_spline_vs_target")} if name == KAN_H else {}),
            }
            if name == KAN_H:
                P["kan_structure"][name]["heldout_stop_agreement_min"] = float(
                    min(m["heldout_stop_agreement"] for m in ms))
        P["complexity"] = {n: {"n_params": float(np.median([m["n_params"] for m in v])),
                               "fit_seconds_mean": float(np.mean([m["fit_seconds"] for m in v]))}
                           for n, v in inf.items() if v and "n_params" in v[0]}

        # cost: break-even
        if proto == "lowo":
            k = rows_out[KAN_H]["all"]
            saved_epochs = k["saved_pct"] / 100 * T
            P["break_even"] = {"recorded_epochs_per_fold": 108 * T, "saved_epochs_per_new_job": saved_epochs,
                               "jobs_to_break_even": 108 * T / saved_epochs if saved_epochs else None}
        res[proto] = P
        print(f"analysed {proto}", flush=True)

    # tau sweep frontiers (LOWO)
    res["tau_sweep"] = {}
    for tau, acc in store["tau"].items():
        out = {}
        for name, lst in acc.items():
            pts = []
            for thr in THRESHOLDS:
                so = [outcomes_from_stops(by_id, {i: stop_threshold(by_id[i], tr[i], thr) for i in ids}) for tr in lst]
                a = agg(seed_avg(so), ids)
                pts.append((a["saved_pct"], a["regret_pct"]))
            at75 = agg(seed_avg([outcomes_from_stops(by_id, {i: stop_threshold(by_id[i], tr[i], 75) for i in ids})
                                 for tr in lst]), ids)
            out[name] = {"at_threshold_75": at75,
                         **{f"max_saved_at_regret<={b}%": frontier_best(pts, b) for b in REGRET_BUDGETS},
                         "area_saved_up_to_1pct": frontier_area(pts)}
        res["tau_sweep"][str(tau)] = out

    # gate quality vs number of training curves
    sub = {}
    for e in store["subsample"]:
        for name, tr in e["traces"].items():
            a = agg(outcomes_from_stops(by_id, {i: stop_threshold(by_id[i], tr[i], 75) for i in ids}), ids)
            sub.setdefault(name, {}).setdefault(e["n"], []).append(a)
    res["n_curves"] = {name: {str(n): {"saved_mean": float(np.mean([a["saved_pct"] for a in v])),
                                       "saved_sd": float(np.std([a["saved_pct"] for a in v])),
                                       "regret_mean": float(np.mean([a["regret_pct"] for a in v])),
                                       "regret_sd": float(np.std([a["regret_pct"] for a in v])),
                                       "premature_k_mean": float(np.mean([a["premature_k"] for a in v]))}
                              for n, v in d.items()} for name, d in sub.items()}

    # median rule and successive halving in the tuning-job view
    tv = {}
    for name in ("Median stopping rule", "No early stopping", "Patience-8"):
        groups, killed, hp = {}, 0, []
        for i in ids:
            groups.setdefault((C.wl[i], C.sd[i]), []).append(i)
        for g, gi in groups.items():
            bestall = min(min(by_id[i]["val_loss"]) for i in gi)
            found = min(min(by_id[i]["val_loss"][:fixed[name][i]]) for i in gi)
            hp.append(100 * (found - bestall) / bestall)
            bi = min(gi, key=lambda i: min(by_id[i]["val_loss"]))
            killed += min(by_id[bi]["val_loss"][:fixed[name][bi]]) > min(by_id[bi]["val_loss"]) + 1e-12
        tv[name] = {"groups": len(groups), "groups_best_config_lost": int(killed),
                    "tuning_regret_mean_pct": float(np.mean(hp)), "tuning_regret_max_pct": float(np.max(hp)),
                    "saved_pct": float(100 * (1 - np.mean([fixed[name][i] for i in ids]) / T))}
    sh_found, sh_trained = [], 0
    for (w, s) in {(C.wl[i], C.sd[i]) for i in ids}:
        gruns = [by_id[i] for i in ids if C.wl[i] == w and C.sd[i] == s]
        out = B.successive_halving(gruns)
        bestall = min(min(r["val_loss"]) for r in gruns)
        found = min(min(r["val_loss"][:out["trained"][r["run_id"]]]) for r in gruns) \
            if "trained" in out else None
        if found is not None:
            sh_found.append(100 * (found - bestall) / bestall)
            sh_trained += sum(out["trained"].values())
    if sh_found:
        tv["Successive halving (4,12,36; eta 3)"] = {
            "groups": len(sh_found), "tuning_regret_mean_pct": float(np.mean(sh_found)),
            "tuning_regret_max_pct": float(np.max(sh_found)),
            "saved_pct": float(100 * (1 - sh_trained / (len(ids) * T)))}
    res["tuning_view"] = tv

    temp = RESULT.with_suffix(".json.part")
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(res, stream, indent=1, default=float)
        temp.replace(RESULT)
    finally:
        temp.unlink(missing_ok=True)
    print(f"wrote {RESULT}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "analyse", "all"], default="all")
    ap.add_argument("--quick", action="store_true", help="2 workloads x 2 seeds smoke test")
    ap.add_argument("--headline-only", action="store_true", help="Refit LOWO and within only, to separate output files")
    ap.add_argument("--workers", type=int, default=1, help="Parallel headline training folds")
    ap.add_argument("--resume", action="store_true", help="Reuse completed source-symbolic headline stages")
    ap.add_argument("--data", choices=["v1", "v2"], default="v1",
                    help="v2 = re-recorded curves with a disjoint test split (experiments/data_v2)")
    a = ap.parse_args()
    if a.workers < 1:
        ap.error("--workers must be positive")
    if a.headline_only and a.workers > 3:
        ap.error("The headline replay uses at most three workers")
    if a.resume and not a.headline_only:
        ap.error("--resume requires --headline-only")
    global SEEDS, TAU_SEEDS, TAUS, SUBSAMPLE_N, SUBSAMPLE_REPEATS, TRACES, RESULT, N_BOOT
    if a.data == "v2":
        import experiments.collect_curves as CC
        v2 = B.REPO_ROOT / "experiments" / "data_v2"
        G.curves_path = lambda w: v2 / f"curves_{w}.jsonl"  # noqa: E731
        CC.curves_path = G.curves_path
        TRACES, RESULT = OUT / "phase1_traces_v2.pkl", OUT / "phase1_replay_v2.json"
    data = G.load_workloads()
    if a.quick:
        SEEDS, TAU_SEEDS, TAUS, SUBSAMPLE_N, SUBSAMPLE_REPEATS, N_BOOT = [0, 1], [0], [0.05], [36], 1, 500
        TRACES, RESULT = OUT / "quick_traces.pkl", OUT / "quick_replay.json"
    if a.headline_only:
        TRACES = TRACES.with_stem(TRACES.stem + "_source_symbolic")
        RESULT = RESULT.with_stem(RESULT.stem + "_source_symbolic")
    if a.stage in ("fit", "all"):
        stage_fit(data, headline_only=a.headline_only, workers=a.workers, resume=a.resume)
    if a.stage in ("analyse", "all") and not (a.resume and a.stage == "all" and RESULT.is_file()):
        if a.headline_only:
            wait_for_memory()
        stage_analyse(data)


if __name__ == "__main__":
    main()
