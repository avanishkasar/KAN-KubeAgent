"""Report agreement among archived expanded-grid patience selections."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import NotRequired, TypedDict

from experiments.jmlr.operating_points import ARCHIVE, CAP_COUNT, CAP_FRACTIONS, RESULTS_DIR

OUTPUT = RESULTS_DIR / "figures" / "selection_stability.md"
POLICY = "Patience x min_delta"
RISKS = {
    "capped_val_regret_pct": "Capped validation regret",
    "premature_rate_pct": "Premature-stop rate",
    "val_regret_pct": "Mean validation regret",
    "test_accuracy_drop_pp": "Test accuracy drop",
}
Setting = tuple[int | float, float]


class Fold(TypedDict):
    choices: NotRequired[dict[str, dict[str, dict[str, list[list[int]]]]]]


class Comparison(TypedDict):
    cap_range: NotRequired[tuple[float, float]]


class Panel(TypedDict):
    folds: NotRequired[dict[str, Fold]]
    comparison: NotRequired[dict[str, Comparison]]


class Config(TypedDict):
    patience_grid: NotRequired[list[Setting]]


class Replay(TypedDict):
    config: NotRequired[Config]
    panels: NotRequired[dict[str, Panel]]


def source_caps(panels: dict[str, Panel], risk: str) -> list[float]:
    # The same source-cap grid applies even if a panel's target risk is unavailable.
    ranges = {
        tuple(bounds)
        for panel in panels.values()
        if (bounds := panel.get("comparison", {}).get(risk, {}).get("cap_range")) is not None
    }
    if len(ranges) != 1:
        issue = "missing" if not ranges else "inconsistent"
        raise ValueError(f"panels.*.comparison.{risk}.cap_range is {issue}")
    lower, upper = ranges.pop()
    return [lower + (upper - lower) * (i / (CAP_COUNT - 1)) for i in range(CAP_COUNT)]


def full_choices(fold: Fold, risk: str, grid_size: int, path: str) -> list[int]:
    path = f"{path}.choices.{POLICY}.{risk}.full"
    series = fold.get("choices", {}).get(POLICY, {}).get(risk, {}).get("full")
    if series is None:
        raise ValueError(f"{path} is missing")
    # phase2c.evaluate appends one vector per calibrated candidate family or
    # model replicate. Ordinary patience has exactly one vector per outer split.
    if len(series) != 1 or len(series[0]) != CAP_COUNT:
        raise ValueError(f"{path} must contain one vector of {CAP_COUNT} cap indices")
    if any(type(i) is not int or not -1 <= i < grid_size for i in series[0]):
        raise ValueError(f"{path} contains an invalid grid index")
    return series[0]


def format_setting(index: int, grid: list[Setting]) -> str:
    if index == -1:
        return "Full budget"
    k, delta = grid[index]
    patience = f"{k:g} evals" if k >= 1 else f"{k:.0%} budget"
    return f"{patience}, min_delta={delta:g}"


def agreement(indices: tuple[int, ...], grid: list[Setting]) -> str:
    counts = Counter(indices)
    frequency = max(counts.values())
    modes = sorted(i for i, count in counts.items() if count == frequency)
    settings = " / ".join(format_setting(i, grid) for i in modes)
    return f"{settings} ({frequency}/{len(indices)})"


def markdown(replay: Replay, archive_name: str) -> str:
    grid = replay.get("config", {}).get("patience_grid")
    if not grid:
        raise ValueError("config.patience_grid is missing or empty")
    panels = replay.get("panels")
    if not panels:
        raise ValueError("panels is missing or empty")

    operating_points: dict[str, tuple[list[int], list[float]]] = {}
    for risk in RISKS:
        caps = source_caps(panels, risk)
        requested_caps = [caps[0] + fraction * (caps[-1] - caps[0]) for fraction in CAP_FRACTIONS]
        operating_points[risk] = [
            min(range(CAP_COUNT), key=lambda i: abs(caps[i] - cap))
            for cap in requested_caps
        ], caps

    cap_labels = [f"{fraction:.0%} of range" for fraction in CAP_FRACTIONS]
    summary = [
        "# Expanded-grid patience selection stability",
        "",
        f"Source selections from `{archive_name}` with full-budget fallback.",
        "The three columns use the source grid points nearest 25%, 50%, and 75% of each risk's cap range.",
        "Each summary entry gives the most frequent exact setting and its fraction of outer splits.",
        "Tied settings are listed together and each has the displayed frequency.",
        "Full budget means no patience setting met the source cap and is counted as its own outcome.",
        "Single-split LOBO results give the selected setting for that split.",
        "Where target risk is unavailable, the report uses the shared source cap range and the archived source choices.",
        "",
        "| Panel | Risk | " + " | ".join(cap_labels) + " |",
        "|---|---|---|---|---|",
    ]
    details: list[str] = []
    for name, panel in sorted(panels.items()):
        folds = panel.get("folds")
        if not folds:
            raise ValueError(f"panels.{name}.folds is missing or empty")
        details.extend([
            "",
            f"## {name}",
            "",
            "| Outer split | Risk | " + " | ".join(cap_labels) + " |",
            "|---|---|---|---|---|",
        ])
        for risk, label in RISKS.items():
            cap_indices, caps = operating_points[risk]
            unit = "pp" if risk == "test_accuracy_drop_pp" else "%"
            cap_values = ", ".join(f"{caps[i]:g}{unit}" for i in cap_indices)
            selections: list[tuple[int, ...]] = []
            for tag, fold in sorted(folds.items()):
                series = full_choices(fold, risk, len(grid), f"panels.{name}.folds.{tag}")
                choices = tuple(series[i] for i in cap_indices)
                selections.append(choices)
                settings = " | ".join(format_setting(i, grid) for i in choices)
                details.append(f"| `{tag}` | {label} ({cap_values}) | {settings} |")
            modes = " | ".join(agreement(column, grid) for column in zip(*selections, strict=True))
            summary.append(f"| {name} | {label} | {modes} |")
    return "\n".join(summary + details) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    args = ap.parse_args()
    replay: Replay = json.loads(args.archive.read_text(encoding="utf-8"))
    error = False
    try:
        report = markdown(replay, args.archive.name)
    except ValueError as exc:
        error = True
        report = (
            "# Expanded-grid patience selection stability\n\n"
            f"Cannot report selections from `{args.archive.name}`. {exc}.\n\n"
            "The minimum rerun is source-only patience calibration for the affected outer splits "
            "and risks, using the original cohort and expanded grid. Run "
            "`C.source_risk` and `C.select` on the archived study's source patience outcomes "
            "and save the ordered grid in `config.patience_grid`, the source cap ranges, and "
            "each 21-index vector under `folds.<split>.choices.Patience x min_delta.<risk>.full`. "
            "Gate fitting and target bootstrapping are unnecessary. Aggregate `selection_usage` "
            "does not identify the setting selected in each split.\n"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote {args.output}")
    if error:
        ap.exit(1, report)


if __name__ == "__main__":
    main()
