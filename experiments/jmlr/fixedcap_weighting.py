"""Recalibrate the archived LOBO LCBench patience grids without fitting models.

Run from the repository root with python -m experiments.jmlr.fixedcap_weighting.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TypedDict

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.jmlr import phase2_public as L
from experiments.jmlr import phase2c as C
from experiments.jmlr.fixedcap_paired import index_points
from experiments.jmlr.operating_points import FIXED_CAP_KEY, RESULTS_DIR, RISKS, reported_cap_indices

PANEL = "lobo/lcbench"
ARCHIVES = {"matched": "phase2c_paired_union.json", "expanded": "phase2c_paired_both.json"}
WEIGHTINGS = {"curve": "Equal per curve", "workload": "Equal per workload", "release": "Equal per release"}
JSON_OUTPUT = RESULTS_DIR / "fixedcap_weighting.json"
MD_OUTPUT = RESULTS_DIR / "figures" / "fixedcap_weighting.md"
Setting = tuple[int | float, float]


class Selection(TypedDict):
    setting: Setting | None
    saved_pct: float
    risk_pct: float


class OperatingPoint(TypedDict):
    source_cap_pct: float
    matched: Selection
    expanded: Selection
    savings_gap_pp: float


class Report(TypedDict):
    panel: str
    archives: dict[str, str]
    weightings: dict[str, dict[str, list[OperatingPoint]]]


def replay(results: Path = RESULTS_DIR) -> Report:
    archives = {grid: json.loads((results / name).read_text(encoding="utf-8"))
                for grid, name in ARCHIVES.items()}
    if any(archive["config"]["excluded_workloads"] for archive in archives.values()):
        raise ValueError("Expected full-source calibration archives")
    grids: dict[str, list[Setting]] = {
        grid: [(count, delta) for count, delta in archive["config"]["patience_grid"]]
        for grid, archive in archives.items()
    }
    settings = list(dict.fromkeys(setting for grid in grids.values() for setting in grid))
    original = L.PATIENCE.copy()
    try:
        L.PATIENCE[:] = settings
        cohort, sources, panels = C.build()
    finally:
        L.PATIENCE[:] = original

    (tag, source_groups, target_groups), = panels[PANEL]
    source_names = set(source_groups)
    train = np.concatenate([cohort.groups[g] for g in source_groups])
    test = np.concatenate([cohort.groups[g] for g in target_groups])
    target = L.restrict_target(cohort, test)
    strata = {
        "curve": [train],
        "workload": [cohort.groups[g] for g in source_groups],
        "release": [np.concatenate([cohort.groups[g] for g in names if g in source_names])
                    for release, names in sources.items() if release != tag],
    }
    full = L.policy_outcomes(cohort, test, cohort.budgets[test])
    evaluated: dict[str, dict[str, dict[str, list[Selection]]]] = {name: {} for name in WEIGHTINGS}
    for grid, candidates in grids.items():
        patience = cohort.patience[[settings.index(setting) for setting in candidates]]
        panels_by_risk: dict[str, L.Array] = {L.FULL: full[None]}
        source_out = L.policy_outcomes(cohort, train, patience[:, train])
        target_out = L.policy_outcomes(cohort, test, patience[:, test])
        for risk, _ in RISKS:
            metric, upper = L.RISKS[risk]
            scale = 100 if risk == "premature_rate_pct" else 1
            caps = (L.TUNE_BUDGETS * upper).tolist()
            report_indices = reported_cap_indices(caps, upper)
            comparable = np.flatnonzero(np.isfinite(full[:, metric]))
            for weighting, groups in strata.items():
                group_means = []
                for group in groups:
                    saved, risks = C.source_risk(cohort, group, source_out[:, np.isin(train, group)], risk)
                    if np.isfinite(saved).any():
                        group_means.append((saved, risks))
                if not group_means:
                    raise ValueError(f"No evaluable source curves for {grid}, {risk}, {weighting}")
                saved, risks = np.mean(group_means, axis=0)
                choices = C.select(saved, risks, upper)["full"]
                outcomes = np.stack([target_out[i] if i >= 0 else full for i in choices])
                policy = f"{C.PAT} | {risk} | full"
                if weighting == "curve":
                    panels_by_risk[policy] = outcomes
                    archived, = archives[grid]["panels"][PANEL]["folds"][tag]["choices"][C.PAT][risk]["full"]
                    assert choices == archived, (grid, risk, "source choices differ from archive")

                selected = outcomes[:, comparable]
                target_saved = L.finite_mean(selected[..., 0], axis=1)
                target_risk = L.finite_mean(selected[..., metric] * scale, axis=1)
                rows = evaluated[weighting].setdefault(risk, {})
                rows[grid] = [
                    {"setting": candidates[choices[i]] if choices[i] >= 0 else None,
                     "saved_pct": float(target_saved[i]), "risk_pct": float(target_risk[i])}
                    for i in report_indices
                ]
        self_check(grid, evaluated["curve"], archives[grid]["panels"][PANEL],
                   C.fixed_cap_outcomes(target, panels_by_risk))

    weightings: dict[str, dict[str, list[OperatingPoint]]] = {}
    for weighting, risks in evaluated.items():
        weightings[weighting] = {}
        for risk, grids_by_risk in risks.items():
            upper = L.RISKS[risk][1]
            caps = (L.TUNE_BUDGETS * upper).tolist()
            weightings[weighting][risk] = [
                {"source_cap_pct": caps[i], "matched": matched, "expanded": expanded,
                 "savings_gap_pp": expanded["saved_pct"] - matched["saved_pct"]}
                for i, matched, expanded in zip(reported_cap_indices(caps, upper), grids_by_risk["matched"],
                                                grids_by_risk["expanded"], strict=True)
            ]
    return {"panel": PANEL, "archives": ARCHIVES, "weightings": weightings}


def self_check(grid: str, curve_rows: dict[str, dict[str, list[Selection]]],
               archive_panel: dict, replayed: dict) -> None:
    """Assert exact agreement with archived curve-weighted target results."""
    for risk, _ in RISKS:
        upper = L.RISKS[risk][1]
        indices = reported_cap_indices((L.TUNE_BUDGETS * upper).tolist(), upper)
        series = archive_panel["comparison"][risk]["policies"][f"{C.PAT} | {risk} | full"]["points"]
        for i, row in zip(indices, curve_rows[risk][grid], strict=True):
            assert (row["saved_pct"], row["risk_pct"]) == (series["saved"][i], series["risk"][i]), (
                grid, risk, i, row, series["saved"][i], series["risk"][i]
            )
        assert index_points(replayed[risk]) == index_points(archive_panel[FIXED_CAP_KEY][risk]), (
            grid, risk, "workload-level outcomes differ from archive"
        )


def markdown(report: Report) -> str:
    lines = [
        "# Source weighting at fixed caps on held-out LCBench",
        "",
        "Calibration gives equal weight to source curves, source workload means, or source release means. "
        "Within each workload or release, evaluable curves are weighted equally. Both grids use the "
        "archived candidate order, selection rule, and full-budget fallback. The target curves and their "
        "weights stay the same. Savings and realized target risk are in percent. The savings gap is "
        "expanded-grid minus matched-count in percentage points, calculated before rounding.",
        "",
        "| Source weighting | Risk | Source cap (%) | Matched saved (%) | Matched risk (%) | "
        "Expanded saved (%) | Expanded risk (%) | Savings gap (pp) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for weighting, label in WEIGHTINGS.items():
        for risk, risk_label in RISKS:
            for row in report["weightings"][weighting][risk]:
                a, b = row["matched"], row["expanded"]
                lines.append(f"| {label} | {risk_label} | {row['source_cap_pct']:.2f} | "
                             f"{a['saved_pct']:.2f} | {a['risk_pct']:.3f} | "
                             f"{b['saved_pct']:.2f} | {b['risk_pct']:.3f} | {row['savings_gap_pp']:.2f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    report = replay()
    L.write_result(JSON_OUTPUT, report)
    MD_OUTPUT.write_text(markdown(report), encoding="utf-8")
    print(f"Curve-weighted selections and outcomes exactly match both archives.\nWrote {JSON_OUTPUT}\nWrote {MD_OUTPUT}")


if __name__ == "__main__":
    main()
