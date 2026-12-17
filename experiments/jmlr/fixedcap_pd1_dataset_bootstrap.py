"""Compare PD1 workload and dataset bootstrap intervals at the reported source caps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from experiments.jmlr.fixedcap_paired import N_DRAWS, SEED, Workload, index_points, paired_stats
from experiments.jmlr.fixedcap_weighting import ARCHIVES
from experiments.jmlr.operating_points import FIXED_CAP_KEY, RESULTS_DIR, RISKS
from experiments.jmlr.phase2_public import PD1_OUTPUT

OUTPUT = RESULTS_DIR / "figures" / "fixedcap_pd1_dataset_bootstrap.md"


class Row(NamedTuple):
    risk: str
    cap: float
    workload_interval: tuple[float, float]
    dataset_interval: tuple[float, float]


class Report(NamedTuple):
    workloads: int
    datasets: int
    rows: list[Row]


def cluster_totals(matched: dict[str, Workload], expanded: dict[str, Workload],
                   datasets: dict[str, str]) -> list[tuple[float, int]]:
    totals: dict[str, tuple[float, int]] = {}
    # Keep the first occurrence of each dataset in the archive workload order.
    for workload, left in matched.items():
        total, count = totals.get(datasets[workload], (0.0, 0))
        curves = len(left["val_regret_pct"])
        difference = expanded[workload]["mean_saved_pct"] - left["mean_saved_pct"]
        totals[datasets[workload]] = total + curves * difference, count + curves
    return list(totals.values())


def dataset_interval(totals: list[tuple[float, int]]) -> tuple[float, float]:
    matrix = np.asarray(totals)
    size = len(matrix)
    draw = np.random.default_rng(SEED).integers(size, size=(N_DRAWS, size))
    sums = matrix[draw].sum(axis=1)
    lower, upper = np.percentile(sums[:, 0] / sums[:, 1], [2.5, 97.5])
    return float(lower), float(upper)


def replay(results: Path = RESULTS_DIR) -> Report:
    conversion = json.loads((PD1_OUTPUT / "conversion_audit.json").read_text(encoding="utf-8"))
    datasets = {f"pd1/{name}": value["task"][0] for name, value in conversion["datasets"].items()}
    fixed_caps = []
    for filename in ARCHIVES.values():
        archive = json.loads((results / filename).read_text(encoding="utf-8"))
        if archive["config"]["excluded_workloads"]:
            raise ValueError(f"{filename}: expected full-source calibration")
        fixed_caps.append(archive["panels"]["lobo/pd1"][FIXED_CAP_KEY])
    rows = []
    for risk, _ in RISKS:
        matched, expanded = (index_points(panel[risk]) for panel in fixed_caps)
        if matched.keys() != expanded.keys():
            raise ValueError(f"Mismatched PD1 source caps for {risk}")
        for cap, left in sorted(matched.items()):
            right = expanded[cap]
            if left.keys() != datasets.keys():
                raise ValueError(f"Incomplete PD1 dataset mapping at {risk}/{cap:g}")
            _, _, _, lo, hi, *_ = paired_stats(left, right)
            rows.append(Row(risk, cap, (lo, hi), dataset_interval(cluster_totals(left, right, datasets))))
    return Report(len(datasets), len(set(datasets.values())), rows)


def markdown(report: Report) -> str:
    lines = [
        "# PD1 dataset-cluster sensitivity for fixed-cap savings",
        "",
        f"Group {report.workloads} workloads into {report.datasets} datasets using the conversion audit. "
        f"Use {N_DRAWS:,} paired draws with replacement (seed {SEED}) and preserve curve weights within "
        "each draw. Dataset draws keep architecture and batch-size variants together. Percentile intervals "
        "are pointwise, condition on the archived source selections, and measure expanded minus matched.",
        "",
        "| Risk | Source cap (%) | Workload interval (pp) | Dataset interval (pp) |",
        "|---|---:|---:|---:|",
    ]
    labels = dict(RISKS)
    for risk, cap, (wlo, whi), (dlo, dhi) in report.rows:
        lines.append(f"| {labels[risk]} | {cap:.2f} | [{wlo:.2f}, {whi:.2f}] | [{dlo:.2f}, {dhi:.2f}] |")
    return "\n".join(lines) + "\n"


def self_check() -> None:
    left = {"a": Workload(mean_saved_pct=10, val_regret_pct={"1": 0, "2": 0}),
            "b": Workload(mean_saved_pct=20, val_regret_pct={"3": 0})}
    right = {name: Workload(mean_saved_pct=30, val_regret_pct=record["val_regret_pct"])
             for name, record in left.items()}
    totals = cluster_totals(left, right, {"a": "shared", "b": "shared"})
    assert totals == [(50.0, 3)]
    assert dataset_interval(totals) == (50 / 3, 50 / 3)


if __name__ == "__main__":
    self_check()
    OUTPUT.write_text(markdown(replay()), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
