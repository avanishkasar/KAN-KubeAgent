"""Replay the omitted PD1 source cap. Run with python -m experiments.jmlr.fixedcap_pd1_round21."""

from __future__ import annotations

import json
from math import isclose
from pathlib import Path

import numpy as np

from experiments.jmlr import phase2_public as L
from experiments.jmlr.fixedcap_pd1_steps import PANEL, Row, Savings, markdown
from experiments.jmlr.fixedcap_resource_replay import Curve, clock_for, evaluate
from experiments.jmlr.fixedcap_weighting import ARCHIVES
from experiments.jmlr.operating_points import RESULTS_DIR, RISKS
from experiments.jmlr.phase2c import PAT

OUTPUT = RESULTS_DIR / "figures" / "fixedcap_pd1_round21.md"
CAP = 1.75
RISK = RISKS[1][0]


def replay(results: Path = RESULTS_DIR) -> Row:
    groups, _ = L.read_public(L.PD1_OUTPUT, "pd1")
    curves = [Curve(run["val_loss"], clock_for(run, "pd1"), L.metrics_at_each_epoch(run))
              for runs in groups.values() for run in runs]
    cap_index, = np.flatnonzero(np.isclose(L.TUNE_BUDGETS * L.RISKS[RISK][1], CAP))
    saved_index = L.METRICS.index("saved_pct")
    risk_index = L.METRICS.index("premature_rate")
    savings: dict[str, Savings] = {}
    risks: dict[str, float] = {}
    for name, filename in ARCHIVES.items():
        archive = json.loads((results / filename).read_text(encoding="utf-8"))
        panel = archive["panels"][PANEL]
        if archive["config"]["excluded_workloads"] or panel["target_curves"] != len(curves):
            raise ValueError(f"{filename}: expected the full-source PD1 replay")
        selected, = panel["folds"]["pd1"]["choices"][PAT][RISK]["full"]
        grid = archive["config"]["patience_grid"]
        candidate = selected[cap_index]
        if not -1 <= candidate < len(grid):
            raise ValueError(f"{filename}: invalid candidate {candidate}")
        setting = None if candidate == -1 else tuple(grid[candidate])
        total, means = evaluate(curves, setting)
        saved, risk = float(means[saved_index]), 100 * float(means[risk_index])
        points = panel["comparison"][RISK]["policies"][f"{PAT} | {RISK} | full"]["points"]
        if not (isclose(saved, points["saved"][cap_index], abs_tol=1e-10)
                and isclose(risk, points["risk"][cap_index], abs_tol=1e-10)):
            raise ValueError(f"{filename}: replay disagrees with the archived operating point")
        savings[name], risks[name] = Savings(saved, total), risk
    return Row(RISK, CAP, savings["matched"], savings["expanded"], risks["matched"], risks["expanded"])


def report(row: Row) -> str:
    return (
        "# Held-out PD1 at the 1.75% premature-stop source cap\n\n"
        "Replay the archived full-budget-fallback selections on the retained PD1 traces. "
        "Total-step savings divide the sum of avoided optimizer steps by the sum of terminal optimizer steps. "
        "Per-run savings and realized risks agree with the archived operating points before rounding.\n\n"
        + markdown([row]).split("\n\n", 2)[2]
    )


if __name__ == "__main__":
    OUTPUT.write_text(report(replay()), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
