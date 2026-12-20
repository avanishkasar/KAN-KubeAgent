"""Compare archive-wide and source-only matched-count menus on held-out benchmarks.

Run from the repository root with python -m experiments.jmlr.fixedcap_pd1_source_menu.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.jmlr import phase2_public as L
from experiments.jmlr import phase2c as C
from experiments.jmlr.fixedcap_pd1_test_coverage import RISK_SCALE
from experiments.jmlr.fixedcap_resource_replay import Curve, clock_for, evaluate
from experiments.jmlr.fixedcap_testacc import DROP, SAVED, count_for_budget
from experiments.jmlr.fixedcap_weighting import ARCHIVES, Setting
from experiments.jmlr.operating_points import RESULTS_DIR, RISKS, reported_cap_indices
from experiments.jmlr.patience_per_source import REL

INPUTS = {**ARCHIVES, "fraction": "phase2c_relonly.json"}
ORIGINAL = "matched"
SOURCE = "source_only"
LABELS = {
    ORIGINAL: "Matched-count (archive-wide)",
    SOURCE: "Matched-count (source-only)",
    "fraction": "Fraction-only",
    "expanded": "Expanded-grid",
}
OUTPUT = RESULTS_DIR / "fixedcap_pd1_source_menu.json"
FIGURE = RESULTS_DIR / "figures" / "fixedcap_pd1_source_menu.md"


@dataclass(frozen=True)
class Point:
    setting: Setting | None
    mean_per_run_saved_pct: float
    realized_risk_pct: float
    total_steps_saved_pct: float | None = None
    test_covered_risk_pct: float | None = None
    mean_test_accuracy_drop_pp: float | None = None


@dataclass(frozen=True)
class Cap:
    risk: str
    source_cap_pct: float
    displayed: bool
    policies: dict[str, Point]


@dataclass(frozen=True)
class Panel:
    source_runs: int
    target_runs: int
    test_covered_runs: int | None
    source_horizons: list[int]
    source_only_counts: list[int]
    changed_selections_this_sweep: dict[str, int]
    rows: list[Cap]


def matched_grid(horizons: list[int]) -> list[Setting]:
    fractions, deltas = zip(*REL, strict=True)
    counts = sorted({count_for_budget(f, horizon) for f, horizon in product(set(fractions), horizons)})
    return list(product(counts, sorted(set(deltas))))


def pd1_curves() -> tuple[list[str], list[Curve]]:
    groups, _ = L.read_public(L.PD1_OUTPUT, "pd1")
    runs = [run for group in groups.values() for run in group]
    return [run["run_id"] for run in runs], [
        Curve(run["val_loss"], clock_for(run, "pd1"), L.metrics_at_each_epoch(run)) for run in runs
    ]


def replay_panel(
    benchmark: str,
    cohort: C.Cohort,
    fold: C.PanelFold,
    settings: list[Setting],
    grids: dict[str, list[Setting]],
    archive_panels: dict[str, dict],
) -> Panel:
    tag, source_groups, target_groups = fold
    train = np.concatenate([cohort.groups[group] for group in source_groups])
    test = np.concatenate([cohort.groups[group] for group in target_groups])
    horizons = np.unique(cohort.budgets[train]).tolist()
    source_grid = matched_grid(horizons)
    if not set(source_grid) <= set(settings):
        raise ValueError(f"{benchmark}: source-only candidates missing from prepared replay")
    all_grids = {**grids, SOURCE: source_grid}
    stops = cohort.patience
    source_out = L.policy_outcomes(cohort, train, stops[:, train])
    target_out = L.policy_outcomes(cohort, test, stops[:, test])
    full = L.policy_outcomes(cohort, test, cohort.budgets[test])
    covered = cohort.complete_test_accuracy[test]
    if benchmark == "pd1":
        ids, curves = pd1_curves()
        if ids != [cohort.ids[i] for i in test] or (len(test), int(covered.sum())) != (1398, 800):
            raise ValueError("PD1 replay and resource curves must align on the retained and test-covered cohorts")

        @cache
        def step_outcome(setting: Setting | None) -> tuple[float, L.Array]:
            return evaluate(curves, setting)

    rows = []
    changed = {}
    for risk, _ in RISKS:
        column, upper = L.RISKS[risk]
        scale = RISK_SCALE[risk]
        caps = (L.TUNE_BUDGETS * upper).tolist()
        displayed = set(reported_cap_indices(caps, upper))
        comparable = np.isfinite(full[:, column])
        saved, risks = C.source_risk(cohort, train, source_out, risk)
        choices = {}
        for name, grid in all_grids.items():
            indices = [settings.index(setting) for setting in grid]
            chosen = C.select(saved[indices], risks[indices], upper)["full"]
            if name in archive_panels:
                archive = archive_panels[name]
                archived, = archive["folds"][tag]["choices"][C.PAT][risk]["full"]
                if chosen != archived or archive["target_curves"] != len(test):
                    raise ValueError(f"{benchmark}/{risk}/{name}: choices or target size differ from the archive")
            choices[name] = [None if i == -1 else grid[i] for i in chosen]

        changed[risk] = sum(a != b for a, b in zip(choices[ORIGINAL], choices[SOURCE], strict=True))
        for i, cap in enumerate(caps):
            points = {}
            for name, selected in choices.items():
                setting = selected[i]
                outcomes = full if setting is None else target_out[settings.index(setting)]
                mean_saved = float(L.finite_mean(outcomes[comparable, SAVED], axis=0))
                realized = float(L.finite_mean(outcomes[comparable, column] * scale, axis=0))
                if name in archive_panels:
                    archive_points = archive_panels[name]["comparison"][risk]["policies"][
                        f"{C.PAT} | {risk} | full"
                    ]["points"]
                    np.testing.assert_allclose(
                        (mean_saved, realized), (archive_points["saved"][i], archive_points["risk"][i]),
                        atol=1e-10, rtol=1e-10, err_msg=f"{benchmark}/{risk}/{name}/{cap:g}%",
                    )
                total = subset_risk = drop = None
                if benchmark == "pd1":
                    total, means = step_outcome(setting)
                    np.testing.assert_allclose((mean_saved, realized), (means[SAVED], means[column] * scale),
                                               atol=1e-10, rtol=1e-10)
                    if i in displayed:
                        subset_risk = float(np.mean(outcomes[covered, column] * scale))
                        drop = float(np.mean(outcomes[covered, DROP]))
                points[name] = Point(setting, mean_saved, realized,
                                     None if total is None else float(total), subset_risk, drop)
            rows.append(Cap(risk, cap, i in displayed, points))

    # Check every LCBench cap and retain the six displayed caps in the output.
    return Panel(len(train), len(test), int(covered.sum()) if benchmark == "pd1" else None,
                 horizons, sorted({int(count) for count, _ in source_grid}), changed,
                 rows if benchmark == "pd1" else [row for row in rows if row.displayed])


def replay(results: Path = RESULTS_DIR) -> tuple[list[int], dict[str, Panel]]:
    archives = {name: json.loads((results / filename).read_text(encoding="utf-8"))
                for name, filename in INPUTS.items()}
    if any(archive["config"]["excluded_workloads"] for archive in archives.values()):
        raise ValueError("Expected full-source calibration archives")
    grids: dict[str, list[Setting]] = {
        name: [(count, delta) for count, delta in archive["config"]["patience_grid"]]
        for name, archive in archives.items()
    }
    settings = list(dict.fromkeys(setting for grid in grids.values() for setting in grid))
    original = L.PATIENCE.copy()
    try:
        L.PATIENCE[:] = settings
        cohort, _, panels = C.build()
    finally:
        L.PATIENCE[:] = original
    archive_counts = sorted({int(count) for count, _ in grids[ORIGINAL]})
    if grids[ORIGINAL] != matched_grid(np.unique(cohort.budgets).tolist()):
        raise ValueError("Archive-wide horizons do not reproduce the original matched-count grid")
    reports = {}
    for benchmark in ("pd1", "lcbench"):
        panel = f"lobo/{benchmark}"
        fold, = panels[panel]
        reports[benchmark] = replay_panel(benchmark, cohort, fold, settings, grids,
                                         {name: archive["panels"][panel] for name, archive in archives.items()})
    return archive_counts, reports


def summarize_pd1(panel: Panel) -> dict:
    summary = {}
    for name in LABELS:
        summary[name] = {
            "exceedances_by_risk": {
                risk: sum(row.policies[name].realized_risk_pct > row.source_cap_pct
                          for row in panel.rows if row.risk == risk)
                for risk, _ in RISKS
            },
            "test_covered_exceedances": sum(
                row.policies[name].test_covered_risk_pct > row.source_cap_pct
                for row in panel.rows if row.displayed
            ),
        }
    for matched in (ORIGINAL, SOURCE):
        for baseline in ("fraction", "expanded"):
            leads = {}
            for field in ("total_steps_saved_pct", "mean_per_run_saved_pct"):
                diffs = [getattr(row.policies[matched], field) - getattr(row.policies[baseline], field)
                         for row in panel.rows]
                leads[field] = {
                    "matched_leads": sum(diff > 1e-10 for diff in diffs),
                    "baseline_leads": sum(diff < -1e-10 for diff in diffs),
                    "ties": sum(abs(diff) <= 1e-10 for diff in diffs),
                }
            summary[matched][f"vs_{baseline}"] = leads
    return summary


def markdown(counts: list[int], panels: dict[str, Panel], summary: dict) -> str:
    pd1, lcbench = panels["pd1"], panels["lcbench"]
    lines = [
        "# Source-only matched-count patience",
        "",
        f"The archive-wide menu has {len(counts)} counts. The source-only menu has "
        f"{len(pd1.source_only_counts)} for PD1 and {len(lcbench.source_only_counts)} for LCBench. "
        "Both calibrate on the same source curves, maximizing mean per-run savings subject to the "
        "source risk cap. The replay uses full-budget fallback.",
        "",
        "## PD1 across all 42 source caps",
        "",
        f"Cap exceedances use unrounded risk across {pd1.target_runs:,} retained runs. "
        f"The subset uses the same choices on {pd1.test_covered_runs:,} test-covered runs at six caps.",
        "",
        "| Policy | Capped-regret exceedances /21 | Premature-stop exceedances /21 | Test-covered exceedances /6 |",
        "|---|---:|---:|---:|",
    ]
    for name, label in LABELS.items():
        row = summary[name]
        capped, premature = (row["exceedances_by_risk"][risk] for risk, _ in RISKS)
        lines.append(f"| {label} | {capped} | {premature} | {row['test_covered_exceedances']} |")
    lines.extend([
        "",
        "Savings wins, losses, and ties are relative to each fractional policy across all 42 caps. "
        "Differences within 1e-10 percentage points count as ties.",
        "",
        "| Matched-count menu | Comparator | Total-step wins / losses / ties | Mean per-run wins / losses / ties |",
        "|---|---|---:|---:|",
    ])
    for matched in (ORIGINAL, SOURCE):
        for baseline in ("fraction", "expanded"):
            comparison = summary[matched][f"vs_{baseline}"]
            scores = [" / ".join(str(n) for n in values.values()) for values in comparison.values()]
            lines.append(f"| {LABELS[matched]} | {LABELS[baseline]} | {' | '.join(scores)} |")
    lines.extend([
        "",
        "| Held-out benchmark | Changed capped-regret settings /21 | Changed premature-stop settings /21 |",
        "|---|---:|---:|",
    ])
    for benchmark, panel in panels.items():
        capped, premature = (panel.changed_selections_this_sweep[risk] for risk, _ in RISKS)
        lines.append(f"| {benchmark} | {capped} | {premature} |")
    lines.extend([
        "",
        "## PD1 at six displayed caps",
        "",
        "Mean per-run step savings weight runs equally. Total-step savings weight runs by terminal steps. "
        "Positive test-accuracy drops indicate worse accuracy at the retained checkpoint.",
        "",
        "| Risk | Cap (%) | Policy | Mean per-run saved (%) | Total steps saved (%) | Retained risk (%) | "
        "Test-covered risk (%) | Mean test-accuracy drop (pp) |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ])
    labels = dict(RISKS)
    for cap in pd1.rows:
        if cap.displayed:
            for name, point in cap.policies.items():
                lines.append(
                    f"| {labels[cap.risk]} | {cap.source_cap_pct:.2f} | {LABELS[name]} | "
                    f"{point.mean_per_run_saved_pct:.2f} | {point.total_steps_saved_pct:.2f} | "
                    f"{point.realized_risk_pct:.3f} | {point.test_covered_risk_pct:.3f} | "
                    f"{point.mean_test_accuracy_drop_pp:z.3f} |"
                )
    lines.extend([
        "",
        "## LCBench at six displayed caps",
        "",
        "| Risk | Cap (%) | Policy | Mean epochs saved per run (%) | Realized risk (%) |",
        "|---|---:|---|---:|---:|",
    ])
    for cap in lcbench.rows:
        for name, point in cap.policies.items():
            lines.append(
                f"| {labels[cap.risk]} | {cap.source_cap_pct:.2f} | {LABELS[name]} | "
                f"{point.mean_per_run_saved_pct:.2f} | {point.realized_risk_pct:.3f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    with threadpool_limits(limits=1):
        counts, panels = replay()
    summary = summarize_pd1(panels["pd1"])
    report = markdown(counts, panels, summary)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    L.write_result(OUTPUT, {
        "archives": INPUTS,
        "archive_wide_counts": counts,
        "pd1_summary": summary,
        "panels": {name: asdict(panel) for name, panel in panels.items()},
    })
    FIGURE.write_text(report, encoding="utf-8")
    print(f"Wrote {OUTPUT} and {FIGURE}")


if __name__ == "__main__":
    main()
