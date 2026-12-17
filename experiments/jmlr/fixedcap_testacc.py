"""Replay archived validation-calibrated patience selections without fitting any models."""

from __future__ import annotations

import argparse
import json
import sys
from math import isclose
from pathlib import Path
from typing import NamedTuple

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.jmlr import phase2_public as L
from experiments.jmlr.operating_points import FIXED_CAP_KEY, RESULTS_DIR, RISKS, reported_cap_indices
from experiments.jmlr.phase1_replay import stop_patience_delta

ARCHIVES = {
    "phase2c_paired_both.json": "Expanded-grid",
    "phase2c_paired_union.json": "Matched-count",
    "phase2c_paired_nonb_both.json": "Expanded-grid",
    "phase2c_paired_nonb_union.json": "Matched-count",
    "phase2c_paired_abs.json": "Absolute-count",
}
PATHS = {"lcbench": L.OUTPUT, "pd1": L.PD1_OUTPUT}
OUTPUT = RESULTS_DIR / "figures" / "fixedcap_testacc.md"
WORKLOAD_DROP_PP = 1.0
RUN_DROP_PP = 5.0
RUN_REGRET_PCT = 2.0
TAIL_PERCENTILE = 90
SAVED, REGRET, DROP = (L.METRICS.index(m) for m in ("saved_pct", "val_regret_pct", "test_accuracy_drop_pp"))


class Curve(NamedTuple):
    loss: list[float]
    outcomes: L.Array
    complete_accuracy: bool


class Stats(NamedTuple):
    curves: int
    workloads: int
    mean_drop: float
    p90_drop: float
    max_drop: float
    workloads_above: int
    runs_with_large_drop_low_regret: int


def load_curves(benchmark: str) -> dict[str, dict[str, Curve]]:
    workloads, _ = L.read_public(PATHS[benchmark], benchmark)
    curves: dict[str, dict[str, Curve]] = {}
    for name, runs in workloads.items():
        group = curves[f"{benchmark}/{name}"] = {}
        for run in runs:
            loss, accuracy, curve_id = run["val_loss"], run.get("test_acc"), run["run_id"]
            if curve_id in group or not loss or not np.isfinite(np.asarray(loss, dtype=float)).all():
                raise ValueError(f"Duplicate ID or invalid archived validation trace: {curve_id}")
            complete = accuracy is not None and len(accuracy) == len(loss) and bool(
                np.isfinite(np.asarray(accuracy, dtype=float)).all()
            )
            group[curve_id] = Curve(loss, L.metrics_at_each_epoch(run), complete)
    return curves


def count_for_budget(count: int | float, budget: int) -> int:
    return int(count) if count >= 1 else max(1, round(count * budget))


def outcome(curve: Curve, setting: tuple[int | float, float] | None) -> L.Array:
    stop = len(curve.loss)
    if setting is not None:
        count, delta = setting
        stop = stop_patience_delta(curve.loss, count_for_budget(count, stop), delta)
    return curve.outcomes[stop - 1]


def summarize(groups: list[L.Array]) -> Stats:
    covered = [group for group in groups if len(group)]
    if not covered:
        return Stats(0, 0, np.nan, np.nan, np.nan, 0, 0)
    outcomes = np.concatenate(covered)
    drops = outcomes[:, DROP]
    joint = np.count_nonzero((drops > RUN_DROP_PP) & (outcomes[:, REGRET] <= RUN_REGRET_PCT))
    return Stats(len(drops), len(covered), float(np.mean(drops)), float(np.percentile(drops, TAIL_PERCENTILE)),
                 float(drops.max()), sum(float(group[:, DROP].mean()) > WORKLOAD_DROP_PP for group in covered),
                 int(joint))


def replay(results: Path = RESULTS_DIR) -> dict[tuple[str, str, str, float], Stats]:
    cohorts = {benchmark: load_curves(benchmark) for benchmark in PATHS}
    summaries = {}
    for filename in ARCHIVES:
        archive = json.loads((results / filename).read_text(encoding="utf-8"))
        grid = archive["config"]["patience_grid"]
        for benchmark, cohort in cohorts.items():
            panel_name = f"lobo/{benchmark}"
            if benchmark == "pd1" and panel_name not in archive["panels"]:
                continue
            panel = archive["panels"][panel_name]
            choices = panel["folds"][benchmark]["choices"]["Patience x min_delta"]
            for risk, _ in RISKS:
                caps = (L.TUNE_BUDGETS * L.RISKS[risk][1]).tolist()
                indices = reported_cap_indices(caps, L.RISKS[risk][1])
                points = {point["source_cap_pct"]: point["workloads"] for point in panel[FIXED_CAP_KEY][risk]}
                if points.keys() != {caps[i] for i in indices}:
                    raise ValueError(f"{filename}/{benchmark}/{risk}: unexpected source caps")
                selected, = choices[risk]["full"]
                for index in indices:
                    cap, candidate = caps[index], selected[index]
                    if not -1 <= candidate < len(grid):
                        raise ValueError(f"{filename}/{benchmark}/{risk}: invalid candidate {candidate}")
                    setting = None if candidate == -1 else tuple(grid[candidate])
                    groups: list[L.Array] = []
                    for name, workload in points[cap].items():
                        regrets = workload["val_regret_pct"]
                        curves = [cohort[name][curve_id] for curve_id in regrets]
                        outcomes = np.asarray([outcome(curve, setting) for curve in curves])
                        if not (np.allclose(outcomes[:, REGRET], list(regrets.values()), rtol=1e-10,
                                            atol=1e-10, equal_nan=True)
                                and isclose(outcomes[:, SAVED].mean(), workload["mean_saved_pct"],
                                            rel_tol=1e-10, abs_tol=1e-10)):
                            raise ValueError(f"{filename}/{name}/{risk}/{cap:g}: replay differs from archive")
                        groups.append(outcomes[[curve.complete_accuracy for curve in curves]])
                    summaries[filename, benchmark, risk, cap] = summarize(groups)
    return summaries


def source_counts(results: Path) -> list[str]:
    """Show how the illustrated full-source LCBench choices apply to each source workload."""
    workloads = json.loads((results / "phase2_nb201_pd1.json").read_text(encoding="utf-8"))["benchmarks"]
    risk = RISKS[0][0]
    caps = (L.TUNE_BUDGETS * L.RISKS[risk][1]).tolist()
    index = reported_cap_indices(caps, L.RISKS[risk][1])[0]
    settings = []
    for filename in ("phase2c_paired_both.json", "phase2c_paired_union.json"):
        archive = json.loads((results / filename).read_text(encoding="utf-8"))
        chosen, = archive["panels"]["lobo/lcbench"]["folds"]["lcbench"]["choices"]["Patience x min_delta"][risk]["full"]
        settings.append(archive["config"]["patience_grid"][chosen[index]][0])
    lines = ["", "## Implied patience counts on the calibration workloads", "",
             f"Full-source LOBO LCBench at the {caps[index]:.2f}% capped-regret cap.", "",
             "| Source workload | Logged horizons | Expanded-grid counts | Matched-count counts |",
             "|---|---|---|---|"]
    for benchmark, records in workloads.items():
        if benchmark == "lcbench":
            continue
        for name, meta in records.items():
            budgets = meta["evaluations"]
            counts = [sorted({count_for_budget(setting, budget) for budget in budgets}) for setting in settings]
            cells = [", ".join(map(str, values)) for values in (budgets, *counts)]
            lines.append(f"| {name} | {' | '.join(cells)} |")
    return lines


def markdown(summary: dict[tuple[str, str, str, float], Stats], results: Path = RESULTS_DIR) -> str:
    lines = [
        "# Held-out test accuracy for validation-calibrated fixed-cap patience",
        "",
        "Policies use the archived source selections and full-budget fallback. Retain the first "
        "validation-loss minimum at or before the stop. The reference retains the first minimum over "
        "the full trajectory. Only curves with complete recorded test accuracy contribute. Mean, "
        "P90 and maximum use signed per-curve drops (reference minus retained), so positive drops "
        "indicate worse accuracy. The mean weights curves equally. "
        f"Workload counts use mean signed drop strictly above {WORKLOAD_DROP_PP:g} pp before rounding. "
        f"Joint counts require a signed drop strictly above {RUN_DROP_PP:g} pp and uncapped validation "
        f"regret at most {RUN_REGRET_PCT:g}% on the same run, before rounding. "
        "PD1 rows cover the accuracy-reporting subset of the validation cohort.",
        "",
        "| Archive | Panel | Grid | Source risk | Cap (%) | Curves | Workloads | Mean drop (pp) "
        "| P90 drop (pp) | Max drop (pp) | Workloads above threshold | Runs meeting both criteria |",
        "|" + "---|" * 12,
    ]
    risk_labels = dict(RISKS)
    for (filename, benchmark, risk, cap), stats in summary.items():
        label = "LCBench" if benchmark == "lcbench" else "PD1"
        metrics = (f"{stats.mean_drop:z.3f} | {stats.p90_drop:.3f} | {stats.max_drop:.3f} | "
                   f"{stats.workloads_above} | {stats.runs_with_large_drop_low_regret}"
                   if stats.curves else "N/A | N/A | N/A | N/A | N/A")
        lines.append(f"| `{filename}` | LOBO {label} | {ARCHIVES[filename]} | {risk_labels[risk]} "
                     f"| {cap:.2f} | {stats.curves} | {stats.workloads} | {metrics} |")
    return "\n".join(lines + source_counts(results)) + "\n"


def self_check() -> None:
    run = {"val_loss": [4.0, 4.0, 2.0, 2.0], "test_loss": [1.0] * 4,
           "test_acc": [0.75, 1.0, 0.875, 1.0]}
    curve = Curve(run["val_loss"], L.metrics_at_each_epoch(run), True)
    assert outcome(curve, (0.25, 0.0))[DROP] == 12.5  # Stop at two, retain the first tied minimum.
    assert outcome(curve, None)[DROP] == 0
    outcomes = np.zeros((4, len(L.METRICS)))
    outcomes[:, DROP] = [2.0, -2.0, 0.0, 1.0]
    assert np.allclose(summarize([outcomes[:1], outcomes[1:], outcomes[:0]]), (4, 2, 0.25, 1.7, 2.0, 1, 0))
    assert summarize([outcomes[:0]]).curves == 0
    outcomes[:, DROP] = [RUN_DROP_PP, RUN_DROP_PP + 1, RUN_DROP_PP + 1, -RUN_DROP_PP - 1]
    outcomes[:, REGRET] = [0, RUN_REGRET_PCT, RUN_REGRET_PCT + 1, 0]
    assert summarize([outcomes]).runs_with_large_drop_low_regret == 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--self-check", action="store_true", help="run only the synthetic checks")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("Fixed-cap test-accuracy self-check passed")
        return
    try:
        args.output.write_text(markdown(replay()), encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Fixed-cap test-accuracy replay failed: {exc}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
