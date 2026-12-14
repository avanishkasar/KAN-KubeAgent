"""Compare expanded-grid patience with the same stops deferred to gate checks."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments.jmlr import phase1_replay as P
from experiments.jmlr import phase2_public as L
from experiments.jmlr import phase2c as C
from experiments.jmlr.patience_per_source import REL
from kan_gate.hindsight import DEFAULT_CHECK_EVERY, DEFAULT_FIRST_CHECK, decision_points

OUT = P.OUT / "phase2c_cadence.json"
NAME = "Patience at gate checks"


def cadence_stops(cohort: L.Cohort, ix: L.Indices) -> L.Indices:
    """Keep the first patience trigger and execute it at the next gate check."""
    # The cohort stores the union of gate checks. The per-run limit excludes
    # checks at or beyond its budget and preserves the shared failure stop.
    checks = np.append(cohort.checks, np.iinfo(np.int64).max)
    next_check = checks[np.searchsorted(cohort.checks, cohort.patience[:, ix])]
    return np.minimum(next_check, cohort.failure[ix])


def evaluate(job: C.PanelFold) -> tuple[L.Indices, dict[str, L.Array]]:
    cohort = C._cohort
    _, source_groups, target_groups = job
    train = np.concatenate([cohort.groups[g] for g in source_groups])
    test = np.concatenate([cohort.groups[g] for g in target_groups])
    full = L.policy_outcomes(cohort, test, cohort.budgets[test])
    policies = {L.FULL: full[None]}

    for method, src_stops, tgt_stops in (
        (C.PAT, cohort.patience[:, train], cohort.patience[:, test]),
        (NAME, cadence_stops(cohort, train), cadence_stops(cohort, test)),
    ):
        src_out = L.policy_outcomes(cohort, train, src_stops)
        tgt_out = L.policy_outcomes(cohort, test, tgt_stops)
        policies[f"{method} | envelope"] = tgt_out
        for risk, (_, cap_max) in L.RISKS.items():
            saved, risk_values = C.source_risk(cohort, train, src_out, risk)
            for fallback, indices in C.select(saved, risk_values, cap_max).items():
                policies[f"{method} | {risk} | {fallback}"] = np.stack([
                    tgt_out[i] if i >= 0 else full for i in indices
                ])
    return test, policies


def self_test() -> None:
    traces = [
        [5, 5, 5, 4, 3],  # Trigger before the first check, then improve at the check.
        [5, 4, 4, 4, 3, 2, 1],  # Trigger on a check.
        [5, 4, 3, 3, 3, 2, 1],  # Trigger between checks, then improve at the check.
        [5, 4, 3, 2, 1, 1, 1, 0.5],  # No check remains before this run's budget.
        [8, 7, 6, 5, 4, 3, 2, 1, 0.5],  # No trigger.
        [7, 6, 5, 4, None, None, None, None, None],  # Stop at the failure check.
        [6, 5, 4, 3, 2, 1, 1, 1, 0.5],  # Trigger on the last available check.
    ]
    cohort = L.prepare({"test": [
        {"run_id": str(i), "config_id": i, "val_loss": val, "test_loss": val}
        for i, val in enumerate(traces)
    ]})
    ix = cohort.groups["test"]
    setting = L.PATIENCE.index((2, 0.0))
    normal = cohort.patience[setting, ix]
    deferred = cadence_stops(cohort, ix)[setting]
    assert normal.tolist() == [3, 4, 5, 7, 9, 6, 8]
    assert deferred.tolist() == [4, 4, 6, 8, 9, 6, 8]

    for row, val in enumerate(traces):
        if None not in val:
            losses = [float(loss) for loss in val if loss is not None]
            schedule = [point["epochs_seen"] for point in decision_points(losses, [])]
            assert cohort.checks[cohort.checks < len(val)].tolist() == schedule
            assert deferred[row] == next(
                (check for check in schedule if check >= normal[row]), len(val)
            )
    assert cohort.failure[ix[-2]] == deferred[-2] < cohort.budgets[ix[-2]]
    print("Self-test passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--panels", help="comma-separated panel names (default: all panels)")
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if args.workers < 1 or args.n_bootstrap < 1:
        ap.error("--workers and --n-bootstrap must be positive")

    absolute = L.PATIENCE.copy()
    patience_grid = absolute + REL
    L.PATIENCE[:] = patience_grid
    try:
        cohort, _, panels = C.build()
    finally:
        L.PATIENCE[:] = absolute

    panel_names = [name.strip() for name in args.panels.split(",")] if args.panels else list(panels)
    unknown = set(panel_names) - panels.keys()
    if unknown:
        ap.error(f"unknown panels: {', '.join(sorted(unknown))}")

    result = {
        "config": {
            "method": NAME,
            "first_check": DEFAULT_FIRST_CHECK,
            "check_every": DEFAULT_CHECK_EVERY,
            "selection_rule": "As phase2c: 21 source caps with full and least_risk fallbacks",
            "bootstrap": f"{args.n_bootstrap} paired workload-then-configuration draws",
            "holm": "As phase2c: within each comparison family and across risks for full fallback",
            "patience_grid": [list(setting) for setting in patience_grid],
        },
        "panels": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="phase2c-cadence-") as temp_dir:
        shared = vars(cohort).copy()
        for key, value in shared.items():
            if isinstance(value, np.ndarray) and value.nbytes >= 2**20:
                path = Path(temp_dir) / f"{key}.npy"
                np.save(path, value, allow_pickle=False)
                shared[key] = path

        with ProcessPoolExecutor(args.workers, initializer=C.init_worker, initargs=(shared,)) as pool:
            for name in panel_names:
                folds = panels[name]
                targets = tuple(dict.fromkeys(g for _, _, held in folds for g in held))
                target_ix = np.concatenate([cohort.groups[g] for g in targets])
                positions = {int(i): row for row, i in enumerate(target_ix)}
                policies: dict[str, L.Array] = {}
                for future in as_completed([pool.submit(evaluate, fold) for fold in folds]):
                    test, fold_policies = future.result()
                    columns = [positions[int(i)] for i in test]
                    for key, values in fold_policies.items():
                        if key not in policies:
                            policies[key] = np.full((len(values), len(target_ix), len(L.METRICS)), np.nan)
                        policies[key][:, columns] = values

                target = L.restrict_target(cohort, target_ix)
                result["panels"][name] = {
                    "status": "complete",
                    "target_curves": len(target_ix),
                    "comparison": C.analyse(target, policies, args.n_bootstrap),
                }
                L.write_result(args.output, result)
                print(f"{name} done", flush=True)


if __name__ == "__main__":
    main()
