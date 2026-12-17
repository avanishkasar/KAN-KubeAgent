"""Replay the dense deadline grid. Run with python -m experiments.jmlr.fixedcap_deadline_grid."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from experiments.jmlr import phase2_public as L
from experiments.jmlr import phase2c as C
from experiments.jmlr.fixedcap_weighting import PANEL
from experiments.jmlr.operating_points import RESULTS_DIR, RISKS, reported_cap_indices
from experiments.jmlr.phase2c_budgetstop import NAME, OUT, PERCENTAGES, fraction_stops, self_test

OUTPUT = RESULTS_DIR / "figures" / "fixedcap_deadline_grid.md"
DENSE_STEP_PCT = 1
DENSE_PCT = tuple(range(DENSE_STEP_PCT, 101, DENSE_STEP_PCT))


class Selection(NamedTuple):
    deadline_pct: int | None
    saved_pct: float
    risk_pct: float


class Row(NamedTuple):
    risk: str
    cap_pct: float
    original: Selection
    dense: Selection


def self_check() -> None:
    self_test()
    assert set(PERCENTAGES) <= set(DENSE_PCT) and DENSE_PCT[-1] == 100


def replay(results: Path = RESULTS_DIR) -> list[Row]:
    self_check()
    archive = json.loads((results / OUT.name).read_text(encoding="utf-8"))
    np.testing.assert_allclose(archive["config"]["fractions"], np.asarray(PERCENTAGES) / 100)
    original_patience = L.PATIENCE.copy()
    try:
        L.PATIENCE.clear()
        cohort, _, panels = C.build()
    finally:
        L.PATIENCE[:] = original_patience
    (_, source_groups, target_groups), = panels[PANEL]
    train, test = (np.concatenate([cohort.groups[g] for g in groups]) for groups in (source_groups, target_groups))
    full = L.policy_outcomes(cohort, test, cohort.budgets[test])
    rows = []
    for risk, _ in RISKS:
        metric, upper = L.RISKS[risk]
        scale = 100 if risk == "premature_rate_pct" else 1
        caps = (L.TUNE_BUDGETS * upper).tolist()
        comparable = np.isfinite(full[:, metric])
        selections = []
        for grid in (PERCENTAGES, DENSE_PCT):
            src = L.policy_outcomes(cohort, train, fraction_stops(cohort, train, grid))
            target = L.policy_outcomes(cohort, test, fraction_stops(cohort, test, grid))
            saved, risks = C.source_risk(cohort, train, src, risk)
            selected = C.select(saved, risks, upper)["full"]
            outcomes = np.stack([target[i] if i >= 0 else full for i in selected])[:, comparable]
            saved = L.finite_mean(outcomes[..., 0], axis=1)
            risks = L.finite_mean(outcomes[..., metric] * scale, axis=1)
            if grid == PERCENTAGES:
                points = archive["panels"][PANEL]["comparison"][risk]["policies"][f"{NAME} | {risk} | full"]["points"]
                np.testing.assert_allclose(saved, points["saved"], atol=1e-12, rtol=0)
                np.testing.assert_allclose(risks, points["risk"], atol=1e-12, rtol=0)
            selections.append([Selection(grid[i] if i >= 0 else None, float(s), float(r))
                               for i, s, r in zip(selected, saved, risks, strict=True)])
        original, dense = selections
        rows.extend(Row(risk, caps[i], original[i], dense[i]) for i in reported_cap_indices(caps, upper))
    return rows


def markdown(rows: list[Row]) -> str:
    lines = [
        "# Fixed-deadline grid density on held-out LCBench",
        "",
        f"The original grid has {len(PERCENTAGES)} deadlines. The dense grid tests every "
        f"{DENSE_STEP_PCT}% of the budget from {DENSE_PCT[0]}% to {DENSE_PCT[-1]}%. "
        "Stops use the integer ceiling of the budget fraction times the run horizon and the common "
        "failure override. Both grids use the same curve weights, source-risk selection, and full-budget "
        "fallback. The original grid reproduces the archived source-cap sweep.",
        "",
        "| Risk | Source cap (%) | Original deadline (%) | Original saved (%) | Original risk (%) | "
        "Dense deadline (%) | Dense saved (%) | Dense risk (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = dict(RISKS)
    for risk, cap, original, dense in rows:
        fields = (f"{s.deadline_pct or 'fallback'} | {s.saved_pct:.2f} | {s.risk_pct:.3f}" for s in (original, dense))
        lines.append(f"| {labels[risk]} | {cap:.2f} | {' | '.join(fields)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(markdown(replay()), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
