"""Report prespecified source-cap operating points from the archived replay."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from typing import TypedDict


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "jmlr"
ARCHIVE = RESULTS_DIR / "phase2c_cf3_relpat.json"
DELAY_ARCHIVE = RESULTS_DIR / "phase2c_delay.json"
OUTPUT = RESULTS_DIR / "figures" / "operating_points.md"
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
CAP_FRACTIONS = (0.25, 0.50, 0.75)
CAP_COUNT = 21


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
    header = ("Panel", "Risk", "Source cap (%)", "Policy", "Saved (%)", "Risk (%)", "Exceeds cap?")
    lines = [
        "# Source-calibrated operating points",
        "",
        "Full-budget fallback. Caps are the grid points nearest 25%, 50%, and 75% "
        "of the upper bound for each risk. Both target risks use the same percent "
        "units as their source caps. Exceedance uses the unrounded target risk.",
        "Standalone policies use the expanded-grid replay. Vetoes and fixed "
        "delay use the fixed-delay control replay.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    violations = dict.fromkeys(POLICIES, 0)
    cells_per_policy = 0
    for risk, risk_label in RISKS:
        for panel, panel_label in PANELS:
            comparison = replay["panels"][panel]["comparison"][risk]
            delay_comparison = delay_replay["panels"][panel]["comparison"][risk]
            if comparison["cap_range"] != delay_comparison["cap_range"]:
                raise ValueError(f"Source cap ranges differ for {panel}, {risk}")
            lower, upper = comparison["cap_range"]
            # phase2c.select uses the 21 fractions in phase2_public.TUNE_BUDGETS.
            caps = [
                lower + (upper - lower) * (i / (CAP_COUNT - 1))
                for i in range(CAP_COUNT)
            ]
            points: dict[str, dict[str, list[float]]] = {}
            for source, policies in (
                (comparison, STANDALONE_POLICIES),
                (delay_comparison, DELAY_POLICIES),
            ):
                for policy in policies:
                    series = source["policies"][f"{policy} | {risk} | full"]["points"]
                    if len(series["saved"]) != CAP_COUNT or len(series["risk"]) != CAP_COUNT:
                        raise ValueError(
                            f"Expected {CAP_COUNT} points for {panel}, {risk}, {policy}"
                        )
                    points[policy] = series

            for fraction in CAP_FRACTIONS:
                index = min(
                    range(CAP_COUNT), key=lambda i: abs(caps[i] - fraction * upper)
                )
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
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
