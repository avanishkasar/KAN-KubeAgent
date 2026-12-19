"""Replay the full PD1 source-cap sweep and test coverage for the displayed caps."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from experiments.jmlr import phase2_public as L
from experiments.jmlr.fixedcap_pd1_steps import PANEL, Row, Savings, markdown as steps_markdown
from experiments.jmlr.fixedcap_pd1_test_coverage import RISK_SCALE
from experiments.jmlr.fixedcap_resource_replay import Curve, clock_for, evaluate
from experiments.jmlr.fixedcap_weighting import ARCHIVES
from experiments.jmlr.operating_points import RESULTS_DIR, RISKS, reported_cap_indices
from experiments.jmlr.phase2c import PAT

OUTPUT = RESULTS_DIR / "figures" / "fixedcap_pd1_round22.md"


class CoveredRow(NamedTuple):
    risk: str
    cap_pct: float
    matched_risk_pct: float
    expanded_risk_pct: float


class Report(NamedTuple):
    full_runs: int
    covered_runs: int
    rows: list[Row]
    covered: list[CoveredRow]


def replay(results: Path = RESULTS_DIR) -> Report:
    workloads, _ = L.read_public(L.PD1_OUTPUT, "pd1")
    full: list[Curve] = []
    covered: list[Curve] = []
    for runs in workloads.values():
        for run in runs:
            loss = run["val_loss"]
            curve = Curve(loss, clock_for(run, "pd1"), L.metrics_at_each_epoch(run))
            full.append(curve)
            test = run.get("test_acc")
            if test is not None and len(test) == len(loss) and np.isfinite(np.asarray(test, dtype=float)).all():
                covered.append(curve)
    if not 0 < len(covered) < len(full):
        raise ValueError("Expected partial test-accuracy coverage on PD1")

    full_outcome = cache(lambda setting: evaluate(full, setting))
    covered_outcome = cache(lambda setting: evaluate(covered, setting))
    results_by_grid: dict[str, dict[tuple[str, float], tuple[Savings, float]]] = {}
    covered_by_grid: dict[str, dict[tuple[str, float], float]] = {}
    saved_column = L.METRICS.index("saved_pct")
    for name, filename in ARCHIVES.items():
        archive = json.loads((results / filename).read_text(encoding="utf-8"))
        panel = archive["panels"][PANEL]
        if archive["config"]["excluded_workloads"] or panel["target_curves"] != len(full):
            raise ValueError(f"{filename}: expected the full-source PD1 replay")
        results_by_grid[name] = {}
        covered_by_grid[name] = {}
        grid = [tuple(setting) for setting in archive["config"]["patience_grid"]]
        choices = panel["folds"]["pd1"]["choices"][PAT]
        for risk, _ in RISKS:
            column, upper = L.RISKS[risk]
            scale = RISK_SCALE[risk]
            caps = (L.TUNE_BUDGETS * upper).tolist()
            displayed = set(reported_cap_indices(caps, upper))
            selected, = choices[risk]["full"]
            if len(selected) != len(caps) or any(not -1 <= slot < len(grid) for slot in selected):
                raise ValueError(f"{filename}/{risk}: invalid archived selections")
            points = panel["comparison"][risk]["policies"][f"{PAT} | {risk} | full"]["points"]
            for i, (cap, slot) in enumerate(zip(caps, selected, strict=True)):
                setting = None if slot == -1 else grid[slot]
                total, means = full_outcome(setting)
                per_run, realized = float(means[saved_column]), float(means[column] * scale)
                np.testing.assert_allclose(
                    [per_run, realized], [points["saved"][i], points["risk"][i]],
                    atol=1e-10, rtol=1e-10, err_msg=f"{filename}/{risk}/{cap:g}%",
                )
                results_by_grid[name][risk, cap] = Savings(per_run, total), realized
                if i in displayed:
                    covered_by_grid[name][risk, cap] = float(covered_outcome(setting)[1][column] * scale)

    rows = []
    for (risk, cap), (matched, matched_risk) in results_by_grid["matched"].items():
        expanded, expanded_risk = results_by_grid["expanded"][risk, cap]
        rows.append(Row(risk, cap, matched, expanded, matched_risk, expanded_risk))
    subset = [
        CoveredRow(risk, cap, matched, covered_by_grid["expanded"][risk, cap])
        for (risk, cap), matched in covered_by_grid["matched"].items()
    ]
    return Report(len(full), len(covered), rows, subset)


def markdown(report: Report) -> str:
    lines = [
        "# Held-out PD1 full source-cap sweep",
        "",
        f"We replay archived full-budget-fallback choices on all {report.full_runs:,} retained runs. "
        "We check per-run savings and realized risks against the archived operating points before rounding. "
        "Total-step savings divide avoided optimizer steps by total terminal steps.",
        "",
        steps_markdown(report.rows).split("\n\n", 2)[2].rstrip(),
        "",
        f"## Displayed caps on the {report.covered_runs:,} test-covered runs",
        "",
        "We apply the same choices to runs with complete finite test-accuracy trajectories. "
        "Cap exceedances use unrounded risks.",
        "",
        "| Risk | Cap (%) | Matched risk (%) | Expanded risk (%) | Grids exceeding the cap |",
        "|---|---:|---:|---:|---|",
    ]
    labels = dict(RISKS)
    for risk, cap, matched, expanded in report.covered:
        misses = [name for name, value in (("Matched-count", matched), ("Expanded-grid", expanded)) if value > cap]
        lines.append(f"| {labels[risk]} | {cap:.2f} | {matched:.3f} | {expanded:.3f} | "
                     f"{', '.join(misses) or 'None'} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(markdown(replay()), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
