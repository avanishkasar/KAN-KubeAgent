"""Replay four-feature stopping gates on measured learning curves and in transfer.

Run from the repository root with `python -m experiments.jmlr.phase2_public`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from io import StringIO
import itertools
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import torch

from experiments import benchmark as B
from experiments import generalization as G
from experiments.jmlr import phase1_replay as P
from experiments.jmlr.lcbench_convert import BUDGET, OUTPUT
from experiments.jmlr.nb201_convert import OUTPUT as NB201_OUTPUT
from experiments.jmlr.pd1_convert import OUTPUT as PD1_OUTPUT
from experiments.jmlr.replay_resources import wait_for_memory
from kan_gate.features import FEATURE_NAMES, _epochs_since_improvement
from kan_gate.gate import ADJUST_LR_MAX, KANGate
from kan_gate.reference_policy import decision_to_score, reference_decision

COLS = [name for name in FEATURE_NAMES if name != "gradient_trend"]
# Optional budget-relative patience signals (env var so spawned workers agree):
# epochs since a >=0.5% / >=2% relative improvement, as a fraction of the budget, and
# the relative improvement of the best loss over the last 10% of the budget (x10, clipped to [0, 1]).
EXTRA = ("since_improve_0.5pct_div_budget", "since_improve_2pct_div_budget", "recent_gain_10pct")
if os.environ.get("KAN_EXTRA_FEATURES") == "1":
    COLS = COLS + list(EXTRA)
X5 = COLS.index("epochs_since_improvement")
MODES = ("x5_div30", "x5_div_budget")
BATCH = 512
TUNE_BUDGETS = np.linspace(0, 1, 21)
PATIENCE = list(itertools.product(range(1, 21), (0.0, 0.001, 0.005, 0.01, 0.02)))
PATIENCE_K = (3, 5, 8, 10)
TUNED = "Patience x min_delta (training-tuned)"
GRID = "Patience x min_delta (held-out sweep)"
ORACLE = "Patience x min_delta (target-selected oracle envelope)"
MEDIAN = "Median stopping rule"
FULL = "No early stopping"
RIDGE = "Ridge (hindsight)"
X5_RIDGE = "x5 only, ridge (hindsight)"
EBM = "EBM additive (hindsight)"
PYSR = "PySR (hindsight)"
METRICS = ("saved_pct", "val_regret_pct", "test_regret_pct", "premature_rate", "test_premature_rate",
           "test_accuracy_drop_pp", "capped_val_regret_pct")
RISKS = {"val_regret_pct": (1, 1.0), "premature_rate_pct": (3, 5.0),
         "test_accuracy_drop_pp": (5, 0.5), "capped_val_regret_pct": (6, 1.0)}
HINDSIGHT_TAUS = (0.01, 0.02, B.TAU)
RESULT = P.OUT / "phase2_lcbench.json"
MULTI_RESULT = P.OUT / "phase2_nb201_pd1.json"

Array = NDArray[np.float64]
Indices = NDArray[np.int64]


@dataclass
class Cohort:
    groups: dict[str, Indices]
    ids: list[str]
    units: list[list[Indices]]
    checks: Indices
    X: NDArray[np.float32]  # mode, config, check, feature
    y: NDArray[np.float32]  # config, check
    rule_y: NDArray[np.float32]  # mode, config, check
    remaining_gain: Array
    outcomes: Array  # config, epoch, metric
    patience: Indices  # parameter, config
    prefix_average: Array
    prefix_best: Array
    failure: Indices
    budgets: Indices
    complete_test_accuracy: NDArray[np.bool_]

    @property
    def budget(self) -> int:
        return self.outcomes.shape[1]


@dataclass
class ReportTarget:
    groups: dict[str, Indices]
    ids: list[str]
    units: list[list[Indices]]
    complete_test_accuracy: NDArray[np.bool_]


def restrict_target(cohort: Cohort | ReportTarget, ix: Indices) -> ReportTarget:
    positions = {int(i): row for row, i in enumerate(ix)}
    groups, units = {}, []
    for (name, group), group_units in zip(cohort.groups.items(), cohort.units, strict=True):
        members = [positions[int(i)] for i in group if int(i) in positions]
        if not members:
            continue
        groups[name] = np.asarray(members)
        units.append([np.asarray(run) for unit in group_units
                      if (run := [positions[int(i)] for i in unit if int(i) in positions])])
    return ReportTarget(groups, [cohort.ids[i] for i in ix], units, cohort.complete_test_accuracy[ix])


def read_public(path: Path, benchmark: str = "lcbench") -> tuple[dict[str, list[dict]], dict]:
    audit = json.loads((path / "conversion_audit.json").read_text(encoding="utf-8"))
    groups = {}
    for dataset, meta in sorted(audit["datasets"].items()):
        with (path / f"curves_{dataset}.jsonl").open(encoding="utf-8") as source:
            records = [json.loads(line) for line in source if line.strip()]
        if sorted(r["config_id"] for r in records) != meta["selected_ids"]:
            raise ValueError(f"{dataset}: conversion audit and configuration IDs differ")
        if any(r["workload"] != f"{benchmark}_{dataset}" or
               (benchmark == "lcbench" and len(r["val_loss"]) != BUDGET) for r in records):
            raise ValueError(f"{dataset}: workload or budget mismatch")
        groups[dataset] = records
    return groups, audit


def regret_at(
    loss: list[float | None], best: int, full: int, *, reference: list[float | None] | None = None,
) -> float:
    if reference is None:
        reference = loss
    if best < 0 or full < 0 or loss[best] is None or reference[full] is None:
        return np.nan
    if (reference is loss and best == full) or loss[best] == reference[full]:
        return 0.0
    if reference[full] <= 0:
        return np.nan
    return (loss[best] - reference[full]) / reference[full]


def best_validation_index(loss: list[float | None]) -> int:
    return min((i for i, v in enumerate(loss) if v is not None and np.isfinite(v)),
               key=loss.__getitem__, default=-1)


def metrics_at_each_epoch(run: dict, *, validation_reference: list[float | None] | None = None) -> Array:
    val, test = run["val_loss"], run["test_loss"]
    accuracy = run.get("test_acc")
    budget = len(val)
    result = np.empty((budget, len(METRICS)), dtype=float)
    # The first minimum is the checkpoint used in Phase 1. For PD1 measure
    # compute using recorded training steps, including the shorter final interval.
    steps = np.asarray(run.get("global_step", range(1, budget + 1)), dtype=float)
    saved = 100 * (1 - steps / steps[-1])
    full = best_validation_index(val)
    reference_index = full if validation_reference is None else best_validation_index(validation_reference)
    best = -1
    for i in range(budget):
        if val[i] is not None and np.isfinite(val[i]) and (best < 0 or val[i] < val[best]):
            best = i
        vr = regret_at(val, best, reference_index, reference=validation_reference)
        tr = regret_at(test, best, full)
        acc_drop = np.nan
        if accuracy is not None and best >= 0 and full >= 0:
            if accuracy[best] is not None and accuracy[full] is not None:
                acc_drop = 100 * (accuracy[full] - accuracy[best])
        result[i] = [saved[i], 100 * vr, 100 * tr,
                     vr > B.REGRET_FAIL if np.isfinite(vr) else np.nan,
                     tr > B.REGRET_FAIL if np.isfinite(tr) else np.nan,
                     acc_drop, min(100 * vr, 10.0)]
    return result


def patience_replay(
    loss: list[float | None], settings: list[tuple[int | float, float]], checks: Indices,
) -> tuple[Indices, Array, int]:
    """Patience stops, finite-loss prefix input, and the common failure stop."""
    budget = len(loss)
    observed = np.asarray([v is not None and np.isfinite(v) for v in loss])
    raw = np.where(observed, np.asarray(loss, dtype=float), np.inf)
    failure = budget
    values = loss
    if not observed.all():
        first_invalid = int(np.flatnonzero(~observed)[0]) + 1
        after_failure = checks[(checks >= first_invalid) & (checks < budget)]
        failure = int(after_failure[0]) if len(after_failure) else budget
        values = raw
    stops = np.empty(len(settings), dtype=np.int64)
    for j, (k, delta) in enumerate(settings):
        k = k if k >= 1 else max(1, int(round(k * budget)))
        stops[j] = min(P.stop_patience_delta(values, k, delta), failure)
    return stops, raw, failure


def prepare(groups: dict[str, list[dict]]) -> Cohort:
    runs = [run for cluster in groups.values() for run in cluster]
    ids = [r["run_id"] for r in runs]
    if not runs or len(set(ids)) != len(ids):
        raise ValueError("Empty cohort or duplicate run IDs")
    budgets = np.asarray([len(run["val_loss"]) for run in runs])
    max_budget = int(budgets.max())
    checks = np.arange(B.DEFAULT_FIRST_CHECK, max_budget, B.DEFAULT_CHECK_EVERY)
    if any(len(run["test_loss"]) != budget or budget <= B.DEFAULT_FIRST_CHECK
           for run, budget in zip(runs, budgets)):
        raise ValueError("Missing aligned test loss slots or no gate checks")
    if any(run.get("test_acc") is not None and len(run["test_acc"]) != budget
           for run, budget in zip(runs, budgets)):
        raise ValueError("Test accuracy does not align with validation loss")
    indices, units = {}, []
    start = 0
    for dataset, cluster in groups.items():
        indices[dataset] = np.arange(start, start + len(cluster))
        by_config: dict[int | str | tuple, list[int]] = {}
        for i, run in zip(indices[dataset], cluster):
            config = run["config_id"] if "config_id" in run else (run["lr"], run["batch_size"])
            by_config.setdefault(config, []).append(i)
        units.append([np.asarray(ix) for ix in by_config.values()])
        start += len(cluster)

    X = np.zeros((len(MODES), len(runs), len(checks), len(COLS)), dtype=np.float32)
    rule_y = np.full(X.shape[:-1], np.nan, dtype=np.float32)
    y = np.full(X.shape[1:-1], np.nan, dtype=np.float32)
    remaining_gain = np.full(y.shape, np.nan)
    patience = np.empty((len(PATIENCE), len(runs)), dtype=np.int64)
    failure = budgets.copy()
    outcome = np.full((len(runs), max_budget, len(METRICS)), np.nan)
    prefix_average = np.full((len(runs), max_budget), np.nan)
    prefix_best = np.full_like(prefix_average, np.nan)
    complete_test_accuracy = np.zeros(len(runs), dtype=bool)
    for i, run in enumerate(runs):
        val = run["val_loss"]
        budget = budgets[i]
        extra = None
        steps = run.get("global_step")
        accuracy = run.get("test_acc")
        complete_test_accuracy[i] = accuracy is not None and all(
            a is not None and np.isfinite(a) for a in accuracy
        )
        patience[:, i], raw, failure[i] = patience_replay(val, PATIENCE, checks)
        prefix_average[i, :budget] = np.cumsum(raw) / np.arange(1, budget + 1)
        prefix_best[i, :budget] = np.minimum.accumulate(raw)
        outcome[i, :budget] = metrics_at_each_epoch(run)

        # Invalid checkpoints never enter the gate's fit or prediction. At the
        # first scheduled check that observes a failure, replay stops directly.
        # Fill future invalid losses with +inf for the hindsight minimum only.
        points = B.decision_points(raw.tolist(), [], tolerance=B.TAU)
        for j, point in enumerate(points):
            seen = point["epochs_seen"]
            if seen >= failure[i]:
                continue
            y[i, j] = point["target"]
            remaining_gain[i, j] = point["remaining_gain"]
            feat = point["features"]
            if steps is not None:
                feat["gpu_hours_remaining_vs_budget"] = 1 - steps[seen - 1] / steps[-1]
            if len(COLS) > 4:
                if extra is None:
                    extra = _extra_features(raw, budget)
                for name, values in extra.items():
                    feat[name] = float(values[seen - 1])
            for m, mode in enumerate(MODES):
                if mode == "x5_div_budget":
                    feat[COLS[X5]] = _epochs_since_improvement(val[:seen], normalise_by=budget)
                X[m, i, j] = [feat[name] for name in COLS]
                rule_y[m, i, j] = decision_to_score(reference_decision(feat))
    return Cohort(indices, ids, units, checks, X, y, rule_y, remaining_gain, outcome, patience,
                  prefix_average, prefix_best, failure, budgets, complete_test_accuracy)


def _extra_features(raw: NDArray, budget: int) -> dict[str, NDArray]:
    """Per-epoch values (index e-1 = after e epochs) of the EXTRA features; raw has +inf for invalid."""
    out = {}
    for name, delta in ((EXTRA[0], 0.005), (EXTRA[1], 0.02)):
        since = np.zeros(len(raw))
        best, count = raw[0], 0
        for e in range(1, len(raw)):
            if raw[e] < best * (1 - delta):
                best, count = raw[e], 0
            else:
                count += 1
            since[e] = count
        out[name] = since / budget
    best = np.minimum.accumulate(raw)
    lag = max(1, int(round(0.1 * budget)))
    prev = np.concatenate((np.full(lag, best[0]), best[:-lag]))[:len(best)]
    with np.errstate(invalid="ignore", divide="ignore"):
        gain = np.where(np.isfinite(prev) & (np.abs(prev) > 0), (prev - best) / np.abs(prev), 0.0)
    out[EXTRA[2]] = np.clip(np.nan_to_num(gain * 10, nan=0.0, posinf=1.0, neginf=0.0), 0, 1)
    return out


def fit_kan(X: NDArray, y: NDArray, Xt: NDArray, seed: int,
            score_spline: bool) -> tuple[Array | None, Array, dict]:
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed)).numpy()
    split = int(len(order) * 0.8)
    fit, val = order[:split], order[split:]
    batch = min(BATCH, len(val))
    inputs = torch.from_numpy(X)
    targets = torch.from_numpy(y[:, None])
    data = {"train_input": inputs[fit], "train_label": targets[fit],
            "test_input": inputs[val], "test_label": targets[val]}
    xt = torch.from_numpy(Xt)
    started = time.perf_counter()
    with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
        gate = KANGate(width=[len(COLS), 3, 1], seed=seed)
        gate.model.fit(data, opt="Adam", steps=B.KAN_STEPS, lamb=0.01, lamb_entropy=2.0, batch=batch)
        gate.model = gate.model.prune()
        gate.model.fit(data, opt="Adam", steps=max(20, B.KAN_STEPS // 5), lamb=0.01,
                       update_grid=False, batch=batch)
        with torch.no_grad():
            spline = predict_kan(gate, xt) if score_spline else None
            # Refresh the activation cache with source data before symbolic fitting.
            gate.model(inputs[fit[:batch]])
            gate.model.auto_symbolic(lib=["x", "x^2", "x^3", "sin"], verbose=0)
            symbolic = predict_kan(gate, xt)
            symbolic_edges = sum(int(layer.mask.count_nonzero()) for layer in gate.model.symbolic_fun)
            spline_edges = sum(int(layer.mask.count_nonzero()) for layer in gate.model.act_fun)
            formula = (str(gate.model.symbolic_formula(var=COLS)[0][0]) if spline_edges == 0 else None)
    return spline, symbolic, {
        "seed": seed, "fit_and_score_seconds": time.perf_counter() - started,
        "fit_batch": batch, "symbolic_edges": symbolic_edges,
        "remaining_spline_edges": spline_edges, "formula": formula,
    }


def predict_kan(gate: KANGate, points: torch.Tensor) -> Array:
    cache = gate.model.save_act
    gate.model.save_act = False
    try:
        scores = torch.cat([gate.model(chunk)[:, 0] for chunk in points.split(4096)]).numpy()
    finally:
        gate.model.save_act = cache
    if not np.isfinite(scores).all():
        raise ValueError("KAN produced non-finite decision scores")
    return np.clip(scores, 0, 100)


def policy_outcomes(target: Cohort, test: Indices, stop: Indices) -> Array:
    return target.outcomes[test, stop - 1]


def replay(target: Cohort, test: Indices, scores: Array,
           thresholds: Array | list[float] = P.THRESHOLDS) -> Array:
    scores = scores.reshape(len(test), len(target.checks))
    levels = np.asarray(thresholds)
    budgets = target.budgets[test]
    stops = np.empty((len(levels), len(test)), dtype=np.int64)
    for budget in np.unique(budgets):
        matching = np.flatnonzero(budgets == budget)
        checks = target.checks[:np.searchsorted(target.checks, budget)]
        observed = scores[matching, :len(checks)]
        clipped = np.where(np.isfinite(observed), np.clip(observed, 0, 100), -np.inf)
        hit = clipped[None] >= levels[:, None, None]
        stop = np.where(hit.any(axis=2), checks[hit.argmax(axis=2)], budget)
        stops[:, matching] = np.minimum(stop, target.failure[test[matching]])
    stops[levels == P.NO_STOP_THRESHOLD] = budgets
    return policy_outcomes(target, test, stops)


def tuned_policy(risk: str) -> str:
    return TUNED if risk == "val_regret_pct" else f"{TUNED}, {risk}"


def patience_folds(source: Cohort, target: Cohort, train: Indices, test: Indices,
                   robust: bool = False, multi: bool = False) -> tuple[dict, dict]:
    train_out = policy_outcomes(source, train, source.patience[:, train])
    grid_out = policy_outcomes(target, test, target.patience[:, test])
    full_out = policy_outcomes(target, test, target.budgets[test])
    baseline = {FULL: full_out[None], ORACLE if multi else GRID: grid_out}
    for k in PATIENCE_K:
        baseline[f"Patience-{k}"] = grid_out[[PATIENCE.index((k, 0.0))]]
    choices = {}
    risks = RISKS if robust else {"val_regret_pct": RISKS["val_regret_pct"]}
    for risk, (metric, cap_max) in risks.items():
        name = tuned_policy(risk)
        scale = 100 if risk == "premature_rate_pct" else 1
        full = policy_outcomes(source, train, source.budgets[train])
        evaluable = np.isfinite(full[:, metric])
        if multi and risk == "test_accuracy_drop_pp":
            evaluable &= source.complete_test_accuracy[train]
        covered = train_out
        if multi or not np.isfinite(train_out[..., metric]).all():
            covered = train_out[:, evaluable]
        train_risk = covered[..., metric].mean(axis=1) * scale if covered.shape[1] else np.full(len(PATIENCE), np.nan)
        if multi and covered.shape[1]:
            saved = covered[..., 0].mean(axis=1)
        else:
            saved = train_out[..., 0].mean(axis=1)
        tuned, selections = [], []
        for cap in TUNE_BUDGETS * cap_max:
            eligible = np.flatnonzero(np.isfinite(train_risk) & (train_risk <= cap))
            if not len(eligible):
                tuned.append(full_out)
                selections.append({"training_budget": float(cap), "patience": None})
                continue
            idx = max(eligible, key=lambda p: (saved[p], -train_risk[p]))
            tuned.append(grid_out[idx])
            selections.append({"training_budget": float(cap), "patience": PATIENCE[idx][0],
                               "min_delta": PATIENCE[idx][1], "training_risk": float(train_risk[idx]),
                               "training_saved_pct": float(saved[idx])})
        baseline[name] = np.stack(tuned)
        choices[risk] = selections
    checks = target.checks[target.checks <= source.budget]
    if len(checks):
        panel = source.prefix_average[np.ix_(train, checks - 1)]
        reference = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else np.inf
                              for col in panel.T])
        hits = ((target.prefix_best[np.ix_(test, checks - 1)] > reference) &
                (checks < target.budgets[test, None]))
        stops = np.where(hits.any(axis=1), checks[hits.argmax(axis=1)], target.budgets[test])
    else:
        stops = target.budgets[test]
    baseline[MEDIAN] = policy_outcomes(target, test, np.minimum(stops, target.failure[test]))[None]
    return baseline, choices


@dataclass(frozen=True)
class Settings:
    seeds: int
    ebm: bool
    pysr: bool
    frontier_fix: bool = False


_cohorts: dict[str, Cohort] = {}
_settings: Settings


def init_worker(cohorts: dict[str, Cohort], settings: Settings) -> None:
    global _cohorts, _settings
    _cohorts = cohorts
    _settings = settings
    torch.set_num_threads(1)


def init_shared_worker(fields: dict, settings: Settings) -> None:
    cohort = Cohort(**{key: np.load(value, mmap_mode="r") if isinstance(value, Path) else value
                       for key, value in fields.items()})
    init_worker({"pooled": cohort}, settings)


@dataclass(frozen=True)
class Fold:
    protocol: str
    held_out: str | None
    mode: int
    source_groups: tuple[str, ...] = ()
    target_groups: tuple[str, ...] = ()


def evaluate_fold(fold: Fold) -> tuple[Indices, dict, dict]:
    started = time.perf_counter()
    cpu_started = time.process_time()
    multi = bool(fold.source_groups)
    if multi:
        source = target = _cohorts["pooled"]
        train = np.concatenate([source.groups[name] for name in fold.source_groups])
        test = np.concatenate([target.groups[name] for name in fold.target_groups])
    else:
        source = _cohorts["own" if fold.protocol == "own_to_lcbench" else "public"]
        target = _cohorts["own" if fold.protocol == "lcbench_to_own" else "public"]
        train = np.concatenate([ix for name, ix in source.groups.items() if name != fold.held_out])
        test = target.groups[fold.held_out] if fold.held_out is not None else np.arange(len(target.ids))
    valid = np.isfinite(source.y[train].reshape(-1))
    X = source.X[fold.mode, train].reshape(-1, len(COLS))[valid]
    y = source.y[train].reshape(-1)[valid]
    yr = source.rule_y[fold.mode, train].reshape(-1)[valid]
    target_valid = np.isfinite(target.y[test].reshape(-1))
    Xt = target.X[fold.mode, test].reshape(-1, len(COLS))[target_valid]
    policies, choices = patience_folds(source, target, train, test, robust=_settings.frontier_fix, multi=multi)
    if not _settings.frontier_fix:
        choices = [
            {"training_budget_pct": c["training_budget"], "patience": c["patience"],
             **({"min_delta": c["min_delta"], "training_regret_pct": c["training_risk"]}
                if c["patience"] is not None else {})}
            for c in choices["val_regret_pct"]
        ]
    info: dict = {"training_curves": len(train), "target_curves": len(test), "training_points": len(X),
                  "patience_choices": choices, "kan": [], "fixed_by_seed": {}}
    fixed = P.THRESHOLDS.index(ADJUST_LR_MAX)
    calibrated = _settings.frontier_fix
    predictors = np.concatenate((Xt, X)) if calibrated else Xt
    tau_sweep = calibrated and (multi or fold.protocol == "lowo")
    source_areas: dict[str, dict[float, float]] = {P.KAN_H: {}, RIDGE: {}}

    def add(method: str, scores: Array, denominator: int = 1,
            tau: float | None = None) -> Array | None:
        if calibrated:
            heldout_scores, source_scores = np.split(scores, [len(Xt)])
            thresholds = P.calibrated_thresholds(source_scores)
            info.setdefault("calibrated_thresholds", {}).setdefault(method, []).append(thresholds.tolist())
        else:
            heldout_scores, thresholds = scores, P.THRESHOLDS
        target_panel = np.full(len(target_valid), -np.inf)
        target_panel[target_valid] = heldout_scores
        output = replay(target, test, target_panel, thresholds)
        if method not in policies:
            policies[method] = output / denominator
        else:
            policies[method] += output / denominator
        info["fixed_by_seed"].setdefault(method, []).append(summarize(output[fixed]))
        if tau_sweep and tau is not None:
            source_panel = np.full(len(valid), -np.inf)
            source_panel[valid] = source_scores
            return finite_mean(replay(source, train, source_panel, thresholds), axis=1)
        return None

    with threadpool_limits(limits=1):
        for name, columns in ((RIDGE, list(range(len(COLS)))), (X5_RIDGE, [X5])):
            model = Ridge(alpha=1e-3).fit(X[:, columns], y)
            means = add(name, model.predict(predictors[:, columns]),
                        tau=B.TAU if name == RIDGE else None)
            if means is not None:
                source_areas[RIDGE][B.TAU] = P.frontier_area(means[:, :2])
        if _settings.ebm:
            from interpret.glassbox import ExplainableBoostingRegressor

            model = ExplainableBoostingRegressor(interactions=0, n_jobs=1, max_rounds=500, random_state=0)
            begin = time.perf_counter()
            add(EBM, model.fit(X, y).predict(predictors))
            info["ebm_seconds"] = time.perf_counter() - begin
        if _settings.pysr:
            from pysr import PySRRegressor

            begin = time.perf_counter()
            sample = np.random.default_rng(0).choice(len(y), min(len(y), 2048), replace=False)
            model = PySRRegressor(
                binary_operators=["+", "-", "*"], unary_operators=["sin"], niterations=20,
                maxsize=25, random_state=0, deterministic=True, parallelism="serial",
                progress=False, verbosity=0, temp_equation_file=True,
            )
            add(PYSR, model.fit(X[sample], y[sample]).predict(predictors))
            info["pysr"] = {"seconds": time.perf_counter() - begin,
                            "formula": str(model.get_best()["sympy_format"])}
        kan_means = []
        for seed in range(_settings.seeds):
            try:
                spline, symbolic, h_meta = fit_kan(X, y, predictors, seed, score_spline=True)
                _, rule, r_meta = fit_kan(X, yr, predictors, seed, score_spline=False)
            except (RuntimeError, ValueError) as exc:
                raise RuntimeError(f"{fold}, seed {seed}: {exc}") from exc
            if spline is None:
                raise ValueError("Missing pre-fixing spline scores")
            means = add(P.KAN_H, symbolic, _settings.seeds, tau=B.TAU)
            if means is not None:
                kan_means.append(means)
            add(P.KAN_SPLINE, spline, _settings.seeds)
            add(P.KAN_R, rule, _settings.seeds)
            h_meta["heldout_band_agreement"] = float(np.mean(
                B.banded(spline[:len(Xt)]) == B.banded(symbolic[:len(Xt)])))
            info["kan"].append({"hindsight": h_meta, "rule": r_meta})
        if tau_sweep:
            source_areas[P.KAN_H][B.TAU] = P.frontier_area(np.mean(kan_means, axis=0)[:, :2])
            gain = source.remaining_gain[train].reshape(-1)[valid]
            for tau in HINDSIGHT_TAUS:
                if tau == B.TAU:
                    continue
                labels = (100 * np.clip(1 - gain / tau, 0, 1)).astype(np.float32)
                ridge = Ridge(alpha=1e-3).fit(X, labels)
                means = add(tau_policy(RIDGE, tau), ridge.predict(predictors), tau=tau)
                source_areas[RIDGE][tau] = P.frontier_area(means[:, :2])
                kan_means = []
                for seed in range(_settings.seeds):
                    _, scores, _ = fit_kan(X, labels, predictors, seed, score_spline=False)
                    kan_means.append(add(tau_policy(P.KAN_H, tau), scores, _settings.seeds, tau=tau))
                source_areas[P.KAN_H][tau] = P.frontier_area(np.mean(kan_means, axis=0)[:, :2])
            info["tau_selection"] = {}
            for name, areas in source_areas.items():
                tau = max(HINDSIGHT_TAUS, key=lambda t: (areas[t], -t))
                selected = tau_policy(name, tau)
                alias = tau_policy(name)
                policies[alias] = policies[selected]
                for key in ("calibrated_thresholds", "fixed_by_seed"):
                    info[key][alias] = info[key][selected]
                info["tau_selection"][name] = {"training_areas": {str(t): a for t, a in areas.items()},
                                               "selected_tau": tau}
    info["wall_seconds"] = time.perf_counter() - started
    info["cpu_seconds"] = time.process_time() - cpu_started
    if multi:
        info.update(source_workloads=list(fold.source_groups), target_workloads=list(fold.target_groups))
    return test, policies, info


def tau_policy(name: str, tau: float | None = None) -> str:
    if tau == B.TAU:
        return name
    suffix = f"tau={tau:.0%}" if tau is not None else "tau selected on source"
    return f"{name}, {suffix}"


def finite_mean(values: Array, axis: int) -> Array:
    valid = np.isfinite(values)
    n = valid.sum(axis=axis)
    total = np.where(valid, values, 0).sum(axis=axis)
    return np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)


def summarize(values: Array) -> dict:
    means = finite_mean(values, axis=0)
    result = {name: float(m) for name, m in zip(METRICS[:3], means)}
    result.update({"n": len(values), "val_n": int(np.isfinite(values[:, 1]).sum()),
                   "test_n": int(np.isfinite(values[:, 2]).sum()),
                   "premature_mean_count": float(np.nansum(values[:, 3])),
                   "test_premature_mean_count": float(np.nansum(values[:, 4]))})
    for i, name in ((1, "val"), (2, "test")):
        finite = values[np.isfinite(values[:, i]), i]
        result[f"{name}_regret_median_pct"] = float(np.median(finite)) if len(finite) else None
        result[f"{name}_regret_max_pct"] = float(finite.max()) if len(finite) else None
    return result


def resample_units(cohort: Cohort | ReportTarget, n: int, rng: np.random.Generator) -> Array:
    """Paired two-stage bootstrap, preserving repeats of a config within a workload."""
    n_groups = len(cohort.units)
    groups = rng.integers(0, n_groups, size=(n, n_groups))
    counts = np.zeros((n, len(cohort.ids)))
    for g, units in enumerate(cohort.units):
        rows, _ = np.where(groups == g)
        pick = rng.integers(0, len(units), size=(len(rows), len(units)))
        sizes = {len(unit) for unit in units}
        if len(sizes) == 1:
            runs = np.stack(units)[pick].reshape(len(rows), len(units) * next(iter(sizes)))
            np.add.at(counts, (rows[:, None], runs), 1)
        else:
            for row, unit_indices in zip(rows, pick):
                np.add.at(counts[row], np.concatenate([units[j] for j in unit_indices]), 1)
    return counts


def bootstrap(cohort: Cohort | ReportTarget, policies: dict[str, Array], n: int) -> dict[str, Array]:
    rng = np.random.default_rng(0)
    width = next(iter(policies.values())).shape[2]
    stacks = [x.transpose(1, 0, 2).reshape(len(cohort.ids), -1) for x in policies.values()]
    values = np.concatenate(stacks, axis=1)
    valid = np.isfinite(values)
    missing = not valid.all()
    if missing:
        values = np.where(valid, values, 0)
        _, unique, inverse = np.unique(np.packbits(valid.T, axis=1), axis=0, return_index=True,
                                      return_inverse=True)
        masks = valid[:, unique].astype(float)
    slices = np.cumsum([0] + [x.shape[1] for x in stacks])
    draws = np.empty((n, values.shape[1]))
    with threadpool_limits(limits=2):
        for start in range(0, n, 128):
            counts = resample_units(cohort, min(128, n - start), rng)
            totals = counts @ values
            denominators = (counts @ masks)[:, inverse] if missing else counts.sum(axis=1, keepdims=True)
            draws[start:start + len(counts)] = np.divide(totals, denominators,
                                                        out=np.full_like(totals, np.nan),
                                                        where=denominators > 0)
    return {name: draws[:, slices[i]:slices[i + 1]].reshape(n, -1, width)
            for i, name in enumerate(policies)}


def frontier_samples(means: Array) -> Array:
    """The exact 201-point Phase 1 frontier integration on each bootstrap draw."""
    grid = np.linspace(0, 1, 201)
    envelope = np.zeros((len(means), len(grid)))
    for s, r in zip(means[:, :, 0].T, means[:, :, 1].T):
        np.maximum(envelope, np.where(r[:, None] <= grid + 1e-12, s[:, None], 0), out=envelope)
    return envelope.mean(axis=1)


def interval(values: Array) -> list[float] | None:
    finite = values[np.isfinite(values)]
    return np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None


def paired_p(cohort: Cohort, values: Array) -> float:
    groups = np.asarray([finite_mean(values[idx], axis=0) for idx in cohort.groups.values()])
    groups = groups[np.isfinite(groups)]
    observed = abs(groups.sum())
    if not len(groups):
        return np.nan
    if len(groups) <= 12:
        signs = np.array(list(itertools.product((-1, 1), repeat=len(groups))))
        return float(np.mean(np.abs(signs @ groups) >= observed - 1e-12))
    signs = np.random.default_rng(0).choice((-1, 1), size=(50000, len(groups)))
    return float((1 + np.count_nonzero(np.abs(signs @ groups) >= observed - 1e-12)) / 50001)


def analyze(cohort: Cohort, policies: dict[str, Array], n_boot: int) -> dict:
    draws = bootstrap(cohort, policies, n_boot)
    fixed = P.THRESHOLDS.index(ADJUST_LR_MAX)
    full_valid = np.isfinite(policies[FULL][0, :, 1])
    operating_points, frontiers, areas, fixed_values = {}, {}, {}, {}
    for name, values in policies.items():
        if name != GRID:
            if name == TUNED:
                items = [(f"{TUNED}, train cap {cap:g}%", i) for i, cap in enumerate(TUNE_BUDGETS)
                         if any(np.isclose(cap, b) for b in P.REGRET_BUDGETS)]
            else:
                items = [(name, fixed if len(values) == len(P.THRESHOLDS) else 0)]
            for label, i in items:
                point = summarize(values[i])
                point["ci95"] = {m: interval(draws[name][:, i, j]) for j, m in enumerate(METRICS[:3])}
                point["ci95"]["premature_count"] = interval(draws[name][:, i, 3] * len(cohort.ids))
                point["ci95"]["test_premature_count"] = interval(draws[name][:, i, 4] * len(cohort.ids))
                operating_points[label] = point
                fixed_values[label] = (values[i], draws[name][:, i])
        if name not in (GRID, TUNED) and len(values) == 1:
            continue
        settings = PATIENCE if name == GRID else TUNE_BUDGETS.tolist() if name == TUNED else P.THRESHOLDS
        valid = np.isfinite(values[:, :, 1])[:, full_valid].all(axis=1)
        summaries = [summarize(v) for v in values]
        points = [(p["saved_pct"], p["val_regret_pct"]) for p, ok in zip(summaries, valid) if ok]
        points.insert(0, (0.0, 0.0))
        base = draws[name][:, valid]
        areas[name] = frontier_samples(base)
        frontiers[name] = {"points": [{"setting": s, "frontier_eligible": bool(ok), **p}
                                      for s, p, ok in zip(settings, summaries, valid)],
                           "area": P.frontier_area(points), "area_ci95": interval(areas[name]),
                           "max_saved": {f"{cap:g}": P.frontier_best(points, cap) for cap in P.REGRET_BUDGETS}}
    p_values, comparisons = {}, {}
    h_values, h_draws = fixed_values[P.KAN_H]
    for name, (value, draw) in fixed_values.items():
        if name == P.KAN_H:
            continue
        comparison = {}
        for i, metric in enumerate(METRICS[:3]):
            diff = h_values[:, i] - value[:, i]
            p = paired_p(cohort, diff)
            p_values[name, metric] = p
            comparison[metric] = {"difference": float(finite_mean(diff, axis=0)),
                                  "ci95": interval(h_draws[:, i] - draw[:, i]), "p": p}
        comparisons[name] = comparison
    adjusted = P.holm({key: p for key, p in p_values.items() if np.isfinite(p)})
    for (name, metric), p in adjusted.items():
        comparisons[name][metric]["p_holm"] = p
    area_comparisons = {}
    for left, right in [(m, TUNED) for m in frontiers if m not in (TUNED, GRID)] + [
        (P.KAN_H, P.KAN_R), (P.KAN_H, P.KAN_SPLINE),
    ]:
        area_comparisons[f"{left} minus {right}"] = {
            "area_difference": frontiers[left]["area"] - frontiers[right]["area"],
            "ci95": interval(areas[left] - areas[right]),
        }
    return {"operating_points": operating_points, "frontiers": frontiers,
            "area_comparisons": area_comparisons, "fixed_kan_h_minus_policy": comparisons}


def clean_json(value: object) -> object:
    if isinstance(value, dict):
        return {key: clean_json(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_result(output: Path, result: dict) -> None:
    temp = output.with_suffix(".json.part")
    try:
        temp.write_text(json.dumps(clean_json(result), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def report_multi(cohort: Cohort, folds: list[Fold], shared: dict, settings: Settings, workers: int,
                 n_boot: int, started: float, reserve_cpu: float) -> dict:
    from experiments.jmlr.phase2a_analysis import analyze_frontier_fix

    targets = tuple(dict.fromkeys(group for fold in folds for group in fold.target_groups))
    target_ix = np.concatenate([cohort.groups[group] for group in targets])
    target = restrict_target(cohort, target_ix)
    positions = {int(i): j for j, i in enumerate(target_ix)}
    policies: dict[str, Array] = {}
    metadata = {}
    cpu = 0.0
    with ProcessPoolExecutor(max_workers=workers, initializer=init_shared_worker,
                             initargs=(shared, settings)) as executor:
        remaining = iter(folds)
        panel = {executor.submit(evaluate_fold, fold): fold for fold in itertools.islice(remaining, workers)}
        while panel:
            finished, _ = wait(panel, return_when=FIRST_COMPLETED)
            for future in finished:
                fold = panel.pop(future)
                test, result, info = future.result()
                tag = str(fold.held_out)
                metadata[tag] = info
                column = [positions[int(i)] for i in test]
                for name, values in result.items():
                    if name not in policies:
                        policies[name] = np.full((len(values), len(target_ix), len(METRICS)), np.nan)
                    policies[name][:, column] = values
                cpu += info["cpu_seconds"]
                print(f"[{time.perf_counter() - started:7.1f}s] {fold.protocol}/{MODES[fold.mode]}/{tag} "
                      f"done ({info['cpu_seconds']:.1f}s CPU)", flush=True)
            if cpu < reserve_cpu:
                for fold in itertools.islice(remaining, workers - len(panel)):
                    panel[executor.submit(evaluate_fold, fold)] = fold
    status = {"folds": dict(sorted(metadata.items())), "fold_cpu_seconds": cpu,
              "target_curves": len(target_ix), "target_workloads": list(targets)}
    if len(metadata) != len(folds):
        return {**status, "status": "time_box", "completed_folds": len(metadata),
                "planned_folds": len(folds)}
    return {**status, "status": "complete",
            **analyze_frontier_fix(target, dict(sorted(policies.items())), n_boot, multi=True)}


def phase2b(own_groups: dict[str, list[dict]], args: argparse.Namespace, started: float) -> None:
    wait_for_memory()
    output = args.output or MULTI_RESULT
    sources = {"own_v2": tuple(f"own_v2/{name}" for name in own_groups)}
    groups = dict(zip(sources["own_v2"], own_groups.values(), strict=True))
    audits = {}
    missing = {}
    for benchmark, path in (("lcbench", args.curves), ("nb201", args.nb201_curves), ("pd1", args.pd1_curves)):
        if not (path / "conversion_audit.json").is_file():
            if benchmark == "lcbench":
                raise FileNotFoundError(path / "conversion_audit.json")
            missing[benchmark] = "No conversion audit available"
            continue
        workloads, audits[benchmark] = read_public(path, benchmark)
        if not workloads:
            missing[benchmark] = "No eligible workloads in the conversion audit"
            continue
        sources[benchmark] = tuple(f"{benchmark}/{name}" for name in workloads)
        groups.update(zip(sources[benchmark], workloads.values(), strict=True))
    cohort = prepare(groups)
    settings = Settings(args.seeds, not args.no_ebm, args.pysr, frontier_fix=True)
    result = {
        "config": {
            "features": COLS, "gate_seeds": list(range(settings.seeds)), "x5_normalizations": MODES,
            "threshold_settings": P.calibrated_settings(), "tau_candidates": HINDSIGHT_TAUS,
            "tau_selection": "Highest source mean-validation-regret frontier area; ties select smaller tau",
            "check_every": B.DEFAULT_CHECK_EVERY, "first_check": B.DEFAULT_FIRST_CHECK,
            "risk_caps": {risk: cap for risk, (_, cap) in RISKS.items()},
            "bootstrap_replicates": args.n_bootstrap, "bootstrap_seed": 0,
            "bootstrap": "Paired target workload then configuration draws; own recording seeds stay together",
            "frontier_p": "Two-sided centered paired bootstrap with add-one Monte Carlo correction",
            "holm_family": "All learned-minus-source-tuned area comparisons across available risks per panel",
            "pd1_axis": "Recorded global steps for resource usage; evaluation count for gate checks and patience",
            "test_accuracy_coverage": "Savings and risk use the same curves with complete recorded test accuracy",
            "pooled_split": "Five deterministic workload-disjoint folds; each benchmark distributes workloads round-robin",
            "fold_cpu_hour_limit": args.cpu_hours,
            "methods": {"ebm": settings.ebm, "pysr": settings.pysr, "kan_steps": B.KAN_STEPS, "kan_batch": BATCH},
        },
        "conversion": audits, "unavailable_benchmarks": missing,
        "benchmarks": {name: {w: {"curves": len(groups[w]),
                                   "evaluations": sorted({len(run["val_loss"]) for run in groups[w]})}
                              for w in names} for name, names in sources.items()},
        "protocols": {},
    }
    panels: dict[str, list[tuple[str, tuple[str, ...], tuple[str, ...]]]] = {}
    for name, held_out in sources.items():
        train = tuple(w for b, workloads in sources.items() if b != name for w in workloads)
        panels[f"lobo/{name}"] = [(name, train, held_out)]
    all_workloads = tuple(groups)
    pooled = [tuple(workload for names in sources.values() for workload in names[i::5]) for i in range(5)]
    panels["pooled"] = [(f"fold_{i}", tuple(w for w in all_workloads if w not in held_out), held_out)
                        for i, held_out in enumerate(pooled) if held_out]
    for name in ("own_v2", "nb201", "pd1", "lcbench"):
        workloads = sources.get(name, ())
        spec = f"lowo/{name}"
        if len(workloads) < 2:
            result["protocols"][spec] = {"status": "unavailable", "reason": "Fewer than two eligible workloads"}
            continue
        panels[spec] = [(w, tuple(source for source in workloads if source != w), (w,)) for w in workloads]
    print(f"Phase 2b: {len(cohort.ids)} curves across {len(groups)} workloads, "
          f"{args.seeds} seeds, {args.workers} workers", flush=True)
    if args.resume and output.is_file():
        prior = json.loads(output.read_text(encoding="utf-8"))
        prior_config = prior["config"].copy()
        prior_config["fold_cpu_hour_limit"] = args.cpu_hours
        if prior_config != clean_json(result["config"]):
            raise ValueError("Existing Phase 2b config differs. Use a new output path to start a new run.")
        for key in ("conversion", "benchmarks"):
            if prior[key] != clean_json(result[key]):
                raise ValueError(f"Existing Phase 2b {key} differs. Use a new output path to start a new run.")
        result["protocols"].update(prior["protocols"])
        result["fold_cpu_seconds"] = prior.get("fold_cpu_seconds", 0.0)
    cpu = result.get("fold_cpu_seconds", 0.0)
    write_result(output, result)
    with TemporaryDirectory(prefix="phase2b-curves-") as directory:
        # Windows starts a fresh interpreter per worker. Map the large immutable
        # arrays in each worker instead of copying the padded PD1 curves.
        shared = vars(cohort).copy()
        for key, value in shared.items():
            if isinstance(value, np.ndarray) and value.nbytes >= 2**20:
                path = Path(directory) / f"{key}.npy"
                np.save(path, value, allow_pickle=False)
                shared[key] = path
        for protocol, definitions in panels.items():
            variants = result["protocols"].setdefault(protocol, {})
            for i, mode in enumerate(MODES):
                if variants.get(mode, {}).get("status") == "complete":
                    print(f"Skipping completed {protocol}/{mode}", flush=True)
                    continue
                folds = [Fold(protocol, tag, i, train, test) for tag, train, test in definitions]
                if cpu >= args.cpu_hours * 3600:
                    variants.setdefault(mode, {"status": "time_box", "completed_folds": 0,
                                               "planned_folds": len(folds)})
                    continue
                wait_for_memory()
                variants[mode] = report_multi(cohort, folds, shared, settings, args.workers,
                                              args.n_bootstrap, started, args.cpu_hours * 3600 - cpu)
                cpu += variants[mode]["fold_cpu_seconds"]
                result.update(fold_cpu_seconds=cpu, wall_seconds=time.perf_counter() - started)
                write_result(output, result)
                print(f"[{result['wall_seconds']:7.1f}s] {protocol}/{mode} "
                      f"{variants[mode]['status']} ({cpu / 3600:.3f} cumulative fold CPU hours)", flush=True)
    result.update(fold_cpu_seconds=cpu, wall_seconds=time.perf_counter() - started)
    write_result(output, result)
    print(f"Wrote {output} after {result['wall_seconds']:.1f}s", flush=True)


def report_variant(executor: ProcessPoolExecutor, public: Cohort, own: Cohort, protocol: str,
                   mode: int, n_boot: int, start: float, frontier_fix: bool = False) -> dict:
    target = own if protocol == "lcbench_to_own" else public
    tags = list(public.groups) if protocol == "lowo" else [None]
    folds = [Fold(protocol, tag, mode) for tag in tags]
    policies: dict[str, Array] = {}
    metadata = {}
    pending = {executor.submit(evaluate_fold, fold): tag for tag, fold in zip(tags, folds)}
    for future in as_completed(pending):
        tag = pending[future]
        test, result, info = future.result()
        for name, values in result.items():
            if name not in policies:
                policies[name] = np.full((len(values), len(target.ids), len(METRICS)), np.nan)
            policies[name][:, test] = values
        metadata[tag or "transfer"] = info
        print(f"[{time.perf_counter() - start:7.1f}s] {protocol}/{MODES[mode]}/{tag or 'transfer'} "
              f"done ({info['wall_seconds']:.1f}s worker)", flush=True)
    if frontier_fix:
        from experiments.jmlr.phase2a_analysis import analyze_frontier_fix

        summary = analyze_frontier_fix(target, dict(sorted(policies.items())), n_boot)
    else:
        summary = analyze(target, policies, n_boot)
    summary["folds"] = {tag: metadata[tag] for tag in sorted(metadata)}
    print(f"[{time.perf_counter() - start:7.1f}s] {protocol}/{MODES[mode]} analysed", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", type=int, choices=(5, 10), default=10)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--n-bootstrap", type=int, default=P.N_BOOT)
    parser.add_argument("--no-ebm", action="store_true")
    parser.add_argument("--pysr", action=argparse.BooleanOptionalAction)
    parser.add_argument("--frontier-fix", action="store_true", help="Run Phase 2a-fix with training-score calibration")
    parser.add_argument("--phase2b", action="store_true", help="Run the four-benchmark Phase 2b benchmark panel")
    parser.add_argument("--nb201-curves", type=Path, default=NB201_OUTPUT)
    parser.add_argument("--pd1-curves", type=Path, default=PD1_OUTPUT)
    parser.add_argument("--cpu-hours", type=float, default=4.0, help="Approximate Phase 2b aggregate fold CPU limit")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true", help="Reuse completed panels in a matching Phase 2b output")
    args = parser.parse_args()
    if args.pysr is None:
        args.pysr = args.phase2b
    if min(args.workers, args.n_bootstrap) < 1 or not np.isfinite(args.cpu_hours) or args.cpu_hours <= 0:
        parser.error("--workers, --n-bootstrap and --cpu-hours must be positive")
    if args.phase2b and (args.workers > 3 or args.seeds != 5):
        parser.error("Phase 2b requires at most three workers and five gate seeds")

    start = time.perf_counter()
    print("Loading public and internal v2 curves", flush=True)
    own_groups = {}
    for workload in G.WORKLOAD_LABELS:
        path = B.REPO_ROOT / "experiments" / "data_v2" / f"curves_{workload}.jsonl"
        with path.open(encoding="utf-8") as source:
            runs = [json.loads(line) for line in source if line.strip()]
        if len(runs) != 36:
            raise ValueError(f"{workload}: expected 36 own runs, found {len(runs)}")
        own_groups[workload] = [{**r, "run_id": f"{workload}/{r['run_id']}"} for r in runs]
    if args.phase2b:
        phase2b(own_groups, args, start)
        return
    public_groups, audit = read_public(args.curves)
    public, own = prepare(public_groups), prepare(own_groups)
    settings = Settings(args.seeds, not args.no_ebm, args.pysr, args.frontier_fix)
    result = {
        "config": {
            "features": COLS, "five_feature_deployed_gate_evaluated": False,
            "x5_normalizations": list(MODES), "gate_seeds": list(range(settings.seeds)),
            "fixed_threshold": ADJUST_LR_MAX, "thresholds": P.THRESHOLDS, "tau": B.TAU,
            "public_curves": len(public.ids), "own_curves": len(own.ids),
            "public_budget": public.budget, "own_budget": own.budget,
            "check_every": B.DEFAULT_CHECK_EVERY, "first_check": B.DEFAULT_FIRST_CHECK,
            "bootstrap_replicates": args.n_bootstrap, "bootstrap_seed": 0,
            "bootstrap": "Target datasets/workloads, then configs within each, keeping own repeated seeds together",
            "paired_sign_flip": "Target dataset means; exact up to 12 datasets, otherwise 50,000 draws, seed 0",
            "holm_family": "All fixed-policy savings, validation and test contrasts against symbolic KAN per variant",
            "patience_min_delta": "Relative improvement threshold against last accepted best; checked every epoch",
            "tune_budget_range_pct": TUNE_BUDGETS.tolist(),
            "kan_steps": B.KAN_STEPS, "kan_batch_max": BATCH, "ebm": settings.ebm, "pysr": settings.pysr,
            "premature_regret_threshold_pct": 100 * B.REGRET_FAIL,
            "source_failure_rule": "Nonfinite validation loss triggers a stop at the first eligible check except no-stop control",
        },
        "conversion": audit,
        "protocols": {},
    }
    print(f"Replaying {len(public.ids)} public and {len(own.ids)} own curves, "
          f"{args.seeds} KAN seeds, {args.workers} workers, EBM={settings.ebm}, PySR={settings.pysr}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=({"public": public, "own": own}, settings)) as executor:
        for protocol in ("lowo", "own_to_lcbench", "lcbench_to_own"):
            result["protocols"][protocol] = {
                variant: report_variant(executor, public, own, protocol, i, args.n_bootstrap, start,
                                        args.frontier_fix)
                for i, variant in enumerate(MODES)
            }
    output = RESULT
    if args.frontier_fix:
        from experiments.jmlr.phase2a_analysis import finish_report

        finish_report(result, public_groups, own_groups, public, own, args.seeds, args.n_bootstrap)
        output = P.OUT / "phase2a_fix.json"
    result["wall_seconds"] = time.perf_counter() - start
    result["fold_cpu_seconds"] = sum(
        fold["cpu_seconds"] for variants in result["protocols"].values()
        for summary in variants.values() for fold in summary["folds"].values()
    )
    write_result(args.output or output, result)
    print(f"Wrote {output} after {result['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
