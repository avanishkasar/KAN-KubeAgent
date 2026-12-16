"""Report selected source-cap operating points from the archived replay."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from typing import TypedDict


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "jmlr"
ARCHIVE = RESULTS_DIR / "phase2c_cf3_relpat.json"
DELAY_ARCHIVE = RESULTS_DIR / "phase2c_delay.json"
OUTPUT = RESULTS_DIR / "figures" / "operating_points.md"
GRID_OUTPUT = RESULTS_DIR / "figures" / "operating_points_grids.md"
PANELS = (
    ("lobo/lcbench", "LOBO LCBench"),
    ("lobo/pd1", "LOBO PD1"),
    ("lobo/own_v2", "LOBO own v2"),
    ("pooled", "Pooled"),
)
RISKS = (
    ("capped_val_regret_pct", "Capped validation regret"),
    ("premature_rate_pct", "Premature-stop rate"),
)
STANDALONE_POLICIES = ("Patience x min_delta", "KAN (hindsight)")
DELAY_POLICIES = ("Patience + KAN veto", "Patience + ridge veto", "Patience + fixed delay")
POLICIES = STANDALONE_POLICIES + DELAY_POLICIES
GRID_ARCHIVES = (
    ("Patience x min_delta (absolute-count)", "phase2c_cf3_points.json"),
    ("Patience x min_delta (wide absolute-count)", "phase2c_widepat.json"),
    ("Patience x min_delta (matched-count)", "phase2c_union.json"),
    ("Patience x min_delta (fraction-only)", "phase2c_relonly.json"),
    ("Patience x min_delta (expanded)", ARCHIVE.name),
)
EXPANDED_POLICY = GRID_ARCHIVES[-1][0]
FIXED_FRACTION_POLICY = "Fixed-fraction stop"
CAP_FRACTIONS = (0.25, 0.50, 0.75)
CAP_COUNT = 21
FIXED_CAP_KEY = "patience_fixed_caps"


def reported_cap_indices(caps: list[float], upper: float) -> tuple[int, ...]:
    return tuple(
        min(range(len(caps)), key=lambda i: abs(caps[i] - fraction * upper))
        for fraction in CAP_FRACTIONS
    )


class Policy(TypedDict):
    points: dict[str, list[float]]


class Comparison(TypedDict):
    cap_range: list[float]
    policies: dict[str, Policy]


class Panel(TypedDict):
    comparison: dict[str, Comparison]


class Replay(TypedDict):
    panels: dict[str, Panel]


def markdown(replay: Replay, delay_replay: Replay) -> str:
    sources = {
        policy: (replay if policy in STANDALONE_POLICIES else delay_replay, policy)
        for policy in POLICIES
    }
    return render_markdown(
        sources,
        "# Source-calibrated operating points",
        "Standalone policies use the expanded-grid replay. Vetoes and fixed "
        "delay use the fixed-delay control replay.",
    )


def render_markdown(
    sources: dict[str, tuple[Replay, str]], title: str, replay_note: str
) -> str:
    header = ("Panel", "Risk", "Source cap (%)", "Policy", "Saved (%)", "Risk (%)", "Exceeds cap?")
    lines = [
        title,
        "",
        "Full-budget fallback. Caps are the grid points nearest 25%, 50%, and 75% "
        "of the upper bound for each risk. Both target risks use the same percent "
        "units as their source caps. Exceedance uses the unrounded target risk.",
        replay_note,
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    violations = dict.fromkeys(sources, 0)
    cells_per_policy = 0
    for risk, risk_label in RISKS:
        for panel, panel_label in PANELS:
            comparisons = {
                label: replay["panels"][panel]["comparison"][risk]
                for label, (replay, _) in sources.items()
            }
            reference_policy, reference = next(iter(comparisons.items()))
            cap_range = reference["cap_range"]
            lower, upper = cap_range
            # phase2c.select uses the 21 fractions in phase2_public.TUNE_BUDGETS.
            caps = [
                lower + (upper - lower) * (i / (CAP_COUNT - 1))
                for i in range(CAP_COUNT)
            ]
            points: dict[str, dict[str, list[float]]] = {}
            for label, comparison in comparisons.items():
                if comparison["cap_range"] != cap_range:
                    raise ValueError(
                        f"Source cap ranges differ for {panel}, {risk}: "
                        f"{reference_policy} and {label}"
                    )
                _, policy = sources[label]
                series = comparison["policies"][f"{policy} | {risk} | full"]["points"]
                if len(series["saved"]) != CAP_COUNT or len(series["risk"]) != CAP_COUNT:
                    raise ValueError(
                        f"Expected {CAP_COUNT} points for {panel}, {risk}, {label}"
                    )
                points[label] = series

            for index in reported_cap_indices(caps, upper):
                cap = caps[index]
                for policy, series in points.items():
                    saved, target_risk = series["saved"][index], series["risk"][index]
                    if not (isfinite(saved) and isfinite(target_risk)):
                        raise ValueError(
                            f"Nonfinite operating point for {panel}, {risk}, {policy}, cap {cap}"
                        )
                    exceeds = target_risk > cap
                    violations[policy] += exceeds
                    row = (
                        panel_label, risk_label, f"{cap:.2f}", policy,
                        f"{saved:.2f}", f"{target_risk:.3f}", "Yes" if exceeds else "No",
                    )
                    lines.append("| " + " | ".join(row) + " |")
                cells_per_policy += 1

    lines.append("")
    for policy, count in violations.items():
        lines.append(
            f"- {policy} exceeds the source cap in {count} of {cells_per_policy} cells."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    replay: Replay = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    delay_replay: Replay = json.loads(DELAY_ARCHIVE.read_text(encoding="utf-8"))
    report = markdown(replay, delay_replay)
    patience = STANDALONE_POLICIES[0]
    grid_sources: dict[str, tuple[Replay, str]] = {
        label: (
            replay if name == ARCHIVE.name else json.loads(
                (RESULTS_DIR / name).read_text(encoding="utf-8")
            ),
            patience,
        )
        for label, name in GRID_ARCHIVES
    }
    grid_sources[FIXED_FRACTION_POLICY] = (
        json.loads((RESULTS_DIR / "phase2c_budgetstop.json").read_text(encoding="utf-8")),
        FIXED_FRACTION_POLICY,
    )
    grid_report = render_markdown(
        grid_sources,
        "# Source-calibrated operating points for patience grids and fixed-fraction stop",
        "Saved (%) is the recorded budget saved on the target. Risk (%) is the "
        "realized target risk.",
    )
    patience_rows = [line for line in report.splitlines() if f" | {patience} | " in line]
    expanded_rows = [
        line.replace(f" | {EXPANDED_POLICY} | ", f" | {patience} | ")
        for line in grid_report.splitlines()
        if f" | {EXPANDED_POLICY} | " in line
    ]
    assert len(patience_rows) == len(PANELS) * len(RISKS) * len(CAP_FRACTIONS)
    assert expanded_rows == patience_rows, f"Expanded rows differ from {OUTPUT.name}"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(report, encoding="utf-8")
    GRID_OUTPUT.write_text(grid_report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
