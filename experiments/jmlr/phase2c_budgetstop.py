"""Compare source-calibrated patience and unconditional budget-fraction stops."""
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

OUT = P.OUT / "phase2c_budgetstop.json"
NAME = "Fixed-fraction stop"
PERCENTAGES = (5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90)
PANELS = "lowo/own_v2,lobo/own_v2,lobo/lcbench,lobo/nb201,lobo/pd1,pooled,lowo/pd1,lowo/lcbench"


def fraction_stops(
    cohort: L.Cohort, ix: L.Indices, percentages: tuple[int, ...] = PERCENTAGES,
) -> L.Indices:
    """Return one-based logged evaluation counts, with the same failure limit as patience."""
    # Integer ceiling avoids rounding a mathematically exact count up by one.
    scaled = np.asarray(percentages, dtype=np.int64)[:, None] * cohort.budgets[ix]
    return np.minimum((scaled + 99) // 100, cohort.failure[ix])


def evaluate(job: C.Job) -> tuple[L.Indices, dict[str, L.Array]]:
    cohort = C._cohort
    train = np.concatenate([cohort.groups[g] for g in job.source_groups])
    test = np.concatenate([cohort.groups[g] for g in job.target_groups])
    full_t = L.policy_outcomes(cohort, test, cohort.budgets[test])
    policies = {L.FULL: full_t[None]}

    candidates = (
        (C.PAT, cohort.patience[:, train], cohort.patience[:, test]),
        (NAME, fraction_stops(cohort, train), fraction_stops(cohort, test)),
    )
    for method, src_stops, tgt_stops in candidates:
        src_out = L.policy_outcomes(cohort, train, src_stops)
        tgt_out = L.policy_outcomes(cohort, test, tgt_stops)
        policies[f"{method} | envelope"] = tgt_out
        for risk, (_, cap_max) in L.RISKS.items():
            saved, risk_v = C.source_risk(cohort, train, src_out, risk)
            for fallback, idxs in C.select(saved, risk_v, cap_max).items():
                policies[f"{method} | {risk} | {fallback}"] = np.stack([
                    tgt_out[i] if i >= 0 else full_t for i in idxs
                ])
    return test, policies


def self_test() -> None:
    losses = [5.0, 2.0, 4.0, 3.0] + [1.0] * 5
    traces = [losses, losses + [0.5, 0.5], losses[:4] + [None] * 8]
    cohort = L.prepare({"test": [
        {"run_id": str(i), "config_id": i, "val_loss": val, "test_loss": val}
        for i, val in enumerate(traces)
    ]})
    ix = cohort.groups["test"]
    stops = fraction_stops(cohort, ix, (30, 100))
    assert stops.tolist() == [[3, 4, 4], [9, 11, 6]]
    outcomes = L.policy_outcomes(cohort, ix, stops)
    np.testing.assert_array_equal(
        outcomes[1, :2], L.policy_outcomes(cohort, ix[:2], cohort.budgets[ix[:2]]),
    )
    np.testing.assert_array_equal(
        outcomes[1, 2:], L.policy_outcomes(cohort, ix[2:], cohort.failure[ix[2:]]),
    )
    # The first curve stops at evaluation three and retains evaluation two's lower loss.
    assert outcomes[0, 0, L.RISKS["val_regret_pct"][0]] == 100.0
    print("Self-test passed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--panels", default=PANELS)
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

    panel_names = args.panels.split(",")
    unknown = set(panel_names) - panels.keys()
    if unknown:
        ap.error(f"unknown panels: {', '.join(sorted(unknown))}")
    result = {"config": {"method": NAME,
                         "fractions": [p / 100 for p in PERCENTAGES],
                         "selection_rule": "as phase2c", "bootstrap": f"{args.n_bootstrap} draws",
                         "patience_grid": [list(setting) for setting in patience_grid]},
              "panels": {}}
    with TemporaryDirectory(prefix="phase2c-budgetstop-") as tmp:
        shared = vars(cohort).copy()
        for key, value in shared.items():
            if isinstance(value, np.ndarray) and value.nbytes >= 2**20:
                path = Path(tmp) / f"{key}.npy"
                np.save(path, value, allow_pickle=False)
                shared[key] = path

        for name in panel_names:
            jobs = [C.Job(name, tag, source, held, 0, False) for tag, source, held in panels[name]]
            targets = tuple(dict.fromkeys(g for job in jobs for g in job.target_groups))
            target_ix = np.concatenate([cohort.groups[g] for g in targets])
            pos = {int(i): k for k, i in enumerate(target_ix)}
            policies: dict[str, L.Array] = {}
            with ProcessPoolExecutor(args.workers, initializer=C.init_worker, initargs=(shared,)) as ex:
                for future in as_completed([ex.submit(evaluate, job) for job in jobs]):
                    test, fold_policies = future.result()
                    cols = [pos[int(i)] for i in test]
                    for key, values in fold_policies.items():
                        if key not in policies:
                            policies[key] = np.full((len(values), len(target_ix), len(L.METRICS)), np.nan)
                        policies[key][:, cols] = values
            result["panels"][name] = {"status": "complete", "target_curves": len(target_ix),
                                      "comparison": C.analyse(L.restrict_target(cohort, target_ix),
                                                              policies, args.n_bootstrap)}
            L.write_result(args.output, result)
            print(f"{name} done", flush=True)


if __name__ == "__main__":
    main()
