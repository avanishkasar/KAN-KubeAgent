"""Compare two phase2c --record-fixed-caps archives at the reported source caps.

Run as python -m experiments.jmlr.fixedcap_paired LEFT.json RIGHT.json --output REPORT.md.
"""
from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from experiments.jmlr.operating_points import FIXED_CAP_KEY, RISKS

N_DRAWS = 5000
SEED = 0


class Workload(TypedDict):
    mean_saved_pct: float
    val_regret_pct: dict[str, float | None]


class Point(TypedDict):
    source_cap_pct: float
    workloads: dict[str, Workload]


def workload_draws(count: int) -> NDArray[np.int64]:
    return np.random.default_rng(SEED).multinomial(count, np.full(count, 1 / count), size=N_DRAWS)


def paired_stats(
    left: dict[str, Workload], right: dict[str, Workload]
) -> tuple[int, int, float, float, float, tuple[float, float], tuple[float, float]]:
    """Resample paired workloads and recompute the curve-weighted right-minus-left contrast."""
    if not left or left.keys() != right.keys():
        raise ValueError("Expected identical, nonempty target workload sets")
    counts, differences = [], []
    left_regrets: list[float] = []
    right_regrets: list[float] = []
    for name in sorted(left):
        a, b = left[name], right[name]
        a_regrets, b_regrets = a["val_regret_pct"], b["val_regret_pct"]
        if not a_regrets or a_regrets.keys() != b_regrets.keys():
            raise ValueError(f"Curve IDs differ or are empty for {name}")
        a_mean, b_mean = a["mean_saved_pct"], b["mean_saved_pct"]
        if a_mean is None or b_mean is None or not (isfinite(a_mean) and isfinite(b_mean)):
            raise ValueError(f"Missing finite mean savings for {name}")
        counts.append(len(a_regrets))
        differences.append((b_mean - a_mean) * len(a_regrets))
        left_regrets.extend(v for v in a_regrets.values() if v is not None and isfinite(v))
        right_regrets.extend(v for v in b_regrets.values() if v is not None and isfinite(v))

    n = len(counts)
    draws = workload_draws(n)
    lo, hi = np.percentile((draws @ differences) / (draws @ counts), [2.5, 97.5])

    def tail(regrets: list[float]) -> tuple[float, float]:
        return (float(np.percentile(regrets, 90)), max(regrets)) if regrets else (np.nan, np.nan)

    return (n, sum(counts), sum(differences) / sum(counts), float(lo), float(hi),
            tail(left_regrets), tail(right_regrets))


def paired_risk_stats(
    left: dict[str, Workload], right: dict[str, Workload], *, clip_pct: float | None = None,
    threshold_pct: float | None = None,
) -> tuple[float, float, float, float]:
    """Return the two realized risks and a paired interval for right minus left risk."""
    if (clip_pct is None) == (threshold_pct is None):
        raise ValueError("Specify exactly one regret clip or premature-stop threshold")
    if not left or left.keys() != right.keys():
        raise ValueError("Expected identical, nonempty target workload sets")

    counts = []
    totals = []
    for name in sorted(left):
        a, b = left[name]["val_regret_pct"], right[name]["val_regret_pct"]
        if not a or a.keys() != b.keys():
            raise ValueError(f"Curve IDs differ or are empty for {name}")
        regrets = np.asarray([list(values.values()) for values in (a, b)], dtype=float)
        if not np.isfinite(regrets).all():
            raise ValueError(f"Missing finite regret for {name}")
        risk = np.minimum(regrets, clip_pct) if clip_pct is not None else 100 * (regrets > threshold_pct)
        counts.append(len(a))
        totals.append(risk.sum(axis=1))

    sums = np.asarray(totals)
    left_risk, right_risk = sums.sum(axis=0) / sum(counts)
    draws = workload_draws(len(counts))
    contrasts = (draws @ (sums[:, 1] - sums[:, 0])) / (draws @ counts)
    lo, hi = np.percentile(contrasts, [2.5, 97.5])
    return float(left_risk), float(right_risk), float(lo), float(hi)


def index_points(points: list[Point]) -> dict[float, dict[str, Workload]]:
    indexed = {point["source_cap_pct"]: point["workloads"] for point in points}
    if not indexed or len(indexed) != len(points):
        raise ValueError("Expected distinct, nonempty source caps")
    return indexed


def markdown(left: dict, right: dict, left_name: str, right_name: str) -> str:
    if left["config"]["excluded_workloads"] != right["config"]["excluded_workloads"]:
        raise ValueError("Archives use different workload exclusions")
    a_panels, b_panels = left["panels"], right["panels"]
    if not a_panels or a_panels.keys() != b_panels.keys():
        raise ValueError("Expected identical, nonempty panel sets")
    lines = [
        "# Paired patience-grid comparisons at fixed source caps",
        "",
        f"Left archive: `{left_name}`. Right archive: `{right_name}`.",
        (
            "Savings differences are right minus left in percentage points. Point estimates "
            "weight workloads by their evaluable curve counts. Pointwise 95% percentile "
            f"intervals use {N_DRAWS:,} paired workload resamples with replacement (seed {SEED}), "
            "conditional on source-selected policies with full-budget fallback. Regret tails "
            "use finite per-curve uncapped validation regret in percent."
        ),
        "",
        (
            "| Panel | Calibration risk | Source cap (%) | Workloads | Curves | Savings difference (pp) "
            "| 95% CI (pp) | Left P90 (%) | Left max (%) | Right P90 (%) | Right max (%) |"
        ),
        "|" + "---|" * 11,
    ]
    for panel in sorted(a_panels):
        try:
            a_risks, b_risks = (panels[panel][FIXED_CAP_KEY] for panels in (a_panels, b_panels))
        except KeyError as exc:
            raise ValueError(f"{panel}: both archives need --record-fixed-caps data") from exc
        for risk, label in RISKS:
            a_caps, b_caps = (index_points(risks[risk]) for risks in (a_risks, b_risks))
            if a_caps.keys() != b_caps.keys():
                raise ValueError(f"{panel}, {risk}: source caps differ")
            for cap, workloads in sorted(a_caps.items()):
                try:
                    n, curves, delta, lo, hi, a_tail, b_tail = paired_stats(workloads, b_caps[cap])
                except ValueError as exc:
                    raise ValueError(f"{panel}, {risk}, cap {cap:g}: {exc}") from exc
                tails = " | ".join(f"{value:.2f}" if isfinite(value) else "N/A"
                                   for value in (*a_tail, *b_tail))
                lines.append(f"| {panel} | {label} | {cap:.2f} | {n} | {curves} | "
                             f"{delta:.2f} | [{lo:.2f}, {hi:.2f}] | {tails} |")
    return "\n".join(lines) + "\n"


def self_check() -> None:
    left: dict[str, Workload] = {
        "small": {"mean_saved_pct": 10.0, "val_regret_pct": {"a": 0.0}},
        "large": {"mean_saved_pct": 0.0, "val_regret_pct": {"b": 0.0, "c": 0.0, "d": 0.0}},
    }
    right: dict[str, Workload] = {
        "large": {"mean_saved_pct": 2.0, "val_regret_pct": {"d": 20.0, "c": 0.0, "b": 0.0}},
        "small": {"mean_saved_pct": 0.0, "val_regret_pct": {"a": 0.0}},
    }
    stats = paired_stats(left, right)
    assert stats[:6] == (2, 4, -1.0, -10.0, 2.0, (0.0, 0.0))
    assert np.allclose(stats[6], (14.0, 20.0))
    assert paired_stats(left, left)[2:5] == (0.0, 0.0, 0.0)
    assert paired_stats(dict(reversed(list(left.items()))), right) == stats
    assert np.allclose(paired_risk_stats(left, right, clip_pct=10), (0.0, 2.5, 0.0, 10 / 3))
    assert np.allclose(paired_risk_stats(left, right, threshold_pct=2), (0.0, 25.0, 0.0, 100 / 3))
    assert paired_risk_stats(left, right, threshold_pct=20) == (0.0, 0.0, 0.0, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("left", type=Path, nargs="?")
    ap.add_argument("right", type=Path, nargs="?")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--self-check", action="store_true")
    args = ap.parse_args()
    if args.self_check:
        self_check()
        print("Fixed-cap paired bootstrap self-check passed")
        if args.left is None and args.right is None and args.output is None:
            return
    if args.left is None or args.right is None or args.output is None:
        ap.error("provide LEFT RIGHT --output REPORT.md or run --self-check")
    try:
        left = json.loads(args.left.read_text(encoding="utf-8"))
        right = json.loads(args.right.read_text(encoding="utf-8"))
        report = markdown(left, right, args.left.name, args.right.name)
        args.output.write_text(report, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ap.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
