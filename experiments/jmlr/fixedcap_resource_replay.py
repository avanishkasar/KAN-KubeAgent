"""Replay PD1 total-step and LCBench logged-time savings from archived selections."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from experiments.jmlr import phase2_public as L
from experiments.jmlr.fixedcap_common_risk import best_savings
from experiments.jmlr.fixedcap_testacc import PATHS, SAVED, count_for_budget
from experiments.jmlr.fixedcap_weighting import ARCHIVES
from experiments.jmlr.operating_points import RESULTS_DIR, RISKS, reported_cap_indices
from experiments.jmlr.phase1_replay import stop_patience_delta
from experiments.jmlr.phase2c import PAT

OUTPUT = RESULTS_DIR / "figures" / "fixedcap_resource_replay.md"
CEILINGS = (0.25, 0.75)
CAPPED = RISKS[0][0]


class Curve(NamedTuple):
    loss: list[float]
    clock: L.Array
    metrics: L.Array


class TimingRow(NamedTuple):
    risk: str
    cap: float
    matched_epochs: float
    expanded_epochs: float
    matched_time: float
    expanded_time: float


class Report(NamedTuple):
    timing: list[TimingRow]
    timed_curves: int
    pd1_points: int
    common_risk: list[tuple[float, float, float]]


def clock_for(run: dict, benchmark: str) -> L.Array:
    if benchmark == "lcbench":
        durations = np.asarray(run["epoch_seconds"], dtype=float)
        if np.any(durations < 0):
            raise ValueError(f"{run['run_id']}: negative epoch duration")
        clock = np.cumsum(durations)
    else:
        clock = np.asarray(run["global_step"], dtype=float)
    if (clock.shape != (len(run["val_loss"]),) or not clock.size or not np.isfinite(clock).all()
            or clock[0] < 0 or clock[-1] <= 0 or np.any(np.diff(clock) < 0)):
        raise ValueError(f"{run['run_id']}: invalid or incomplete {benchmark} clock")
    return clock


def evaluate(curves: list[Curve], setting: tuple[int | float, float] | None) -> tuple[float, L.Array]:
    outcomes = []
    used, full = 0.0, 0.0
    for loss, clock, metrics in curves:
        horizon = len(loss)
        stop = horizon if setting is None else stop_patience_delta(
            loss, count_for_budget(setting[0], horizon), setting[1]
        )
        outcomes.append(metrics[stop - 1])
        used += clock[stop - 1]
        full += clock[-1]
    return 100 * (1 - used / full), np.mean(outcomes, axis=0)


def sweep(benchmark: str, results: Path) -> tuple[int, dict[tuple[str, str], L.Array]]:
    groups, _ = L.read_public(PATHS[benchmark], benchmark)
    runs = [run for group in groups.values() for run in group]
    curves = [Curve(run["val_loss"], clock_for(run, benchmark), L.metrics_at_each_epoch(run)) for run in runs]
    evaluate_setting = cache(lambda setting: evaluate(curves, setting))
    sweeps = {}
    risk_columns = {"capped_val_regret_pct": ("capped_val_regret_pct", 1),
                    "premature_rate_pct": ("premature_rate", 100)}
    for grid_name, filename in ARCHIVES.items():
        archive = json.loads((results / filename).read_text(encoding="utf-8"))
        if archive["config"]["excluded_workloads"]:
            raise ValueError(f"{filename}: expected full-source calibration")
        panel = archive["panels"][f"lobo/{benchmark}"]
        grid = archive["config"]["patience_grid"]
        choices = panel["folds"][benchmark]["choices"][PAT]
        for risk, _ in RISKS:
            if benchmark == "pd1" and risk != CAPPED:
                continue
            selected, = choices[risk]["full"]
            if len(selected) != len(L.TUNE_BUDGETS) or any(not -1 <= i < len(grid) for i in selected):
                raise ValueError(f"{filename}/{benchmark}/{risk}: invalid archived selections")
            column, scale = risk_columns[risk]
            index = L.METRICS.index(column)
            values = []
            for candidate in selected:
                resource_saved, means = evaluate_setting(None if candidate == -1 else tuple(grid[candidate]))
                values.append((resource_saved, means[SAVED], means[index] * scale))
            points = np.asarray(values)
            archived = panel["comparison"][risk]["policies"][f"{PAT} | {risk} | full"]["points"]
            np.testing.assert_allclose(points[:, 1:], np.column_stack((archived["saved"], archived["risk"])),
                                       atol=1e-10, rtol=1e-10, err_msg=f"{filename}/{benchmark}/{risk}")
            # Use the verified archive risks for exact ceiling comparisons.
            points[:, 2] = archived["risk"]
            sweeps[grid_name, risk] = points
    return len(curves), sweeps


def replay(results: Path = RESULTS_DIR) -> Report:
    timed_curves, timing_sweeps = sweep("lcbench", results)
    timing = []
    for risk, _ in RISKS:
        upper = L.RISKS[risk][1]
        caps = (L.TUNE_BUDGETS * upper).tolist()
        matched, expanded = (timing_sweeps[grid, risk] for grid in ARCHIVES)
        for i in reported_cap_indices(caps, upper):
            timing.append(TimingRow(risk, caps[i], matched[i, 1], expanded[i, 1], matched[i, 0], expanded[i, 0]))
    _, pd1 = sweep("pd1", results)
    common_risk = [(ceiling, *(best_savings(points[:, 0], points[:, 2], ceiling) for points in pd1.values()))
                   for ceiling in CEILINGS]
    return Report(timing, timed_curves, len(L.TUNE_BUDGETS), common_risk)


def markdown(report: Report) -> str:
    lines = [
        "# Replayed resource savings for held-out LCBench and PD1",
        "",
        f"LCBench has {report.timed_curves:,} curves with complete usable epoch durations. Across curves, "
        "logged-time savings divide the sum of omitted epoch durations by the sum of full-run durations. "
        "Epoch savings weight runs equally. Timings come from the recorded traces and exclude deployment overhead.",
        "",
        "| Risk | Source cap (%) | Matched epochs (%) | Expanded epochs (%) | Matched time (%) | Expanded time (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = dict(RISKS)
    lines.extend(f"| {labels[row.risk]} | " + " | ".join(f"{value:.2f}" for value in row[1:]) + " |"
                 for row in report.timing)
    lines.extend([
        "",
        f"PD1 compares the best total-step savings among {report.pd1_points} archived capped-regret "
        "operating points per grid. The total-step denominator sums terminal optimizer steps over runs. "
        "Selection at a realized ceiling uses PD1 outcomes retrospectively.",
        "",
        "| Realized capped-regret ceiling (%) | Matched total steps (%) | Expanded total steps (%) |",
        "|---:|---:|---:|",
    ])
    lines.extend(f"| {ceiling:.2f} | {matched:.2f} | {expanded:.2f} |"
                 for ceiling, matched, expanded in report.common_risk)
    return "\n".join(lines) + "\n"


def self_check() -> None:
    run = {"run_id": "test", "val_loss": [4., 4., 2.], "epoch_seconds": [1., 2., 7.]}
    clock = clock_for(run, "lcbench")
    assert np.array_equal(clock, [1, 3, 10])
    curve = Curve(run["val_loss"], clock, np.arange(3, dtype=float)[:, None])
    saved, metrics = evaluate([curve], (1, 0.0))
    assert saved == 70 and metrics.tolist() == [1]
    assert evaluate([curve], None)[0] == 0


if __name__ == "__main__":
    self_check()
    OUTPUT.write_text(markdown(replay()), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
