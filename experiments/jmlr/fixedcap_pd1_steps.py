"""Report per-run and portfolio savings. Run with python -m experiments.jmlr.fixedcap_pd1_steps."""

from __future__ import annotations

import json
from collections.abc import Mapping
from math import isclose
from pathlib import Path
from typing import NamedTuple

from experiments import benchmark as B
from experiments.jmlr import phase2_public as L
from experiments.jmlr.fixedcap_paired import Workload, index_points, paired_risk_stats
from experiments.jmlr.fixedcap_weighting import ARCHIVES
from experiments.jmlr.operating_points import FIXED_CAP_KEY, RESULTS_DIR, RISKS, reported_cap_indices
from experiments.jmlr.phase2c import PAT

PANEL = "lobo/pd1"
OUTPUT = RESULTS_DIR / "figures" / "fixedcap_pd1_steps.md"


class Savings(NamedTuple):
    per_run_pct: float
    total_steps_pct: float


class Row(NamedTuple):
    risk: str
    cap_pct: float
    matched: Savings
    expanded: Savings
    matched_risk_pct: float
    expanded_risk_pct: float


def savings(workloads: Mapping[str, Workload], budgets: Mapping[str, int]) -> Savings:
    counts = {name: len(rec["val_regret_pct"]) for name, rec in workloads.items()}
    steps = {name: n * budgets[name] for name, n in counts.items()}
    return Savings(*(
        sum(workloads[name]["mean_saved_pct"] * w for name, w in weights.items()) / sum(weights.values())
        for weights in (counts, steps)
    ))


def self_check() -> None:
    outcomes: dict[str, Workload] = {
        "short": {"mean_saved_pct": 50, "val_regret_pct": {"a": 0, "b": 0}},
        "long": {"mean_saved_pct": 10, "val_regret_pct": {"c": 0}},
    }
    assert savings(outcomes, {"short": 10, "long": 100}) == (110 / 3, 2000 / 120)


def replay(results: Path = RESULTS_DIR) -> list[Row]:
    self_check()
    curves, _ = L.read_public(L.PD1_OUTPUT, "pd1")
    budgets, run_ids = {}, {}
    for name, runs in curves.items():
        workload = f"pd1/{name}"
        schedules = {tuple(run["global_step"]) for run in runs}
        assert len(schedules) == 1, f"{workload}: unequal optimizer step schedules"
        schedule, = schedules
        assert schedule[-1] > 0
        budgets[workload] = schedule[-1]
        run_ids[workload] = {run["run_id"] for run in runs}

    panels = []
    for filename in ARCHIVES.values():
        archive = json.loads((results / filename).read_text(encoding="utf-8"))
        assert not archive["config"]["excluded_workloads"], filename
        panels.append(archive["panels"][PANEL])
    rows = []
    for risk, _ in RISKS:
        upper = L.RISKS[risk][1]
        caps = (L.TUNE_BUDGETS * upper).tolist()
        archived = [index_points(panel[FIXED_CAP_KEY][risk]) for panel in panels]
        for index in reported_cap_indices(caps, upper):
            cap = caps[index]
            matched, expanded = (points[cap] for points in archived)
            for workloads in (matched, expanded):
                assert {name: set(rec["val_regret_pct"]) for name, rec in workloads.items()} == run_ids
            risk_arg = {"clip_pct": 10.0} if risk == RISKS[0][0] else {"threshold_pct": 100 * B.REGRET_FAIL}
            matched_risk, expanded_risk, *_ = paired_risk_stats(matched, expanded, **risk_arg)
            row = Row(risk, cap, savings(matched, budgets), savings(expanded, budgets), matched_risk, expanded_risk)
            for panel, saved, realized in zip(panels, row[2:4], row[4:], strict=True):
                series = panel["comparison"][risk]["policies"][f"{PAT} | {risk} | full"]["points"]
                assert isclose(saved.per_run_pct, series["saved"][index], abs_tol=1e-10)
                assert isclose(realized, series["risk"][index], abs_tol=1e-10)
            rows.append(row)
    return rows


def markdown(rows: list[Row]) -> str:
    lines = [
        "# Held-out PD1 savings per run and across all recorded optimizer steps",
        "",
        "Per-run savings give every retained run equal weight. Total-step savings weight each run by "
        "its terminal optimizer step. Within each workload, the PD1 curves share a checkpoint schedule, "
        "so the total is recovered from the archived workload means, curve counts, and terminal steps. "
        "The per-run savings and realized risks agree with the archived release means before rounding.",
        "",
        "| Risk | Cap (%) | Matched per run (%) | Matched total steps (%) | Matched risk (%) | "
        "Expanded per run (%) | Expanded total steps (%) | Expanded risk (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = dict(RISKS)
    for risk, cap, matched, expanded, matched_risk, expanded_risk in rows:
        lines.append(f"| {labels[risk]} | {cap:.2f} | {matched.per_run_pct:.2f} | {matched.total_steps_pct:.2f} | "
                     f"{matched_risk:.3f} | {expanded.per_run_pct:.2f} | {expanded.total_steps_pct:.2f} | "
                     f"{expanded_risk:.3f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(markdown(replay()), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
