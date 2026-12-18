"""Replay PD1 fixed caps on test-covered runs and sweep every archived candidate."""

from __future__ import annotations

import argparse
import json
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from experiments.jmlr import fixedcap_resource_replay as resources
from experiments.jmlr import fixedcap_testacc as accuracy
from experiments.jmlr import phase2_public as L
from experiments.jmlr.fixedcap_weighting import ARCHIVES, Setting
from experiments.jmlr.operating_points import RESULTS_DIR, RISKS, reported_cap_indices
from experiments.jmlr.phase2c import PAT

OUTPUT = RESULTS_DIR / "figures" / "fixedcap_pd1_test_coverage.md"
CAPPED = RISKS[0][0]
RISK_SCALE = {CAPPED: 1, "premature_rate_pct": 100}


class FixedCap(NamedTuple):
    release_risk_pct: float
    covered_risk_pct: float
    mean_drop_pp: float


class Candidate(NamedTuple):
    setting: Setting | None
    total_saved_pct: float
    capped_regret_pct: float


class Report(NamedTuple):
    full_runs: int
    covered_runs: int
    covered_workloads: int
    fixed_caps: dict[str, dict[tuple[str, float], FixedCap]]
    candidates: dict[str, int]
    best: dict[str, dict[float, Candidate]]


def covered_means(curves: list[accuracy.Curve], setting: Setting | None) -> L.Array:
    return np.mean([accuracy.outcome(curve, setting) for curve in curves], axis=0)


def best_at_ceiling(candidates: list[Candidate], ceiling: float) -> Candidate:
    return max((point for point in candidates if point.capped_regret_pct <= ceiling + 1e-12),
               key=lambda point: (point.total_saved_pct, -point.capped_regret_pct))


def replay(results: Path = RESULTS_DIR) -> Report:
    workloads, _ = L.read_public(accuracy.PATHS["pd1"], "pd1")
    full: list[resources.Curve] = []
    covered: list[accuracy.Curve] = []
    covered_workloads = 0
    for runs in workloads.values():
        before = len(covered)
        for run in runs:
            loss = run["val_loss"]
            metrics = L.metrics_at_each_epoch(run)
            full.append(resources.Curve(loss, resources.clock_for(run, "pd1"), metrics))
            test = run.get("test_acc")
            if test is not None and len(test) == len(loss) and np.isfinite(np.asarray(test, dtype=float)).all():
                covered.append(accuracy.Curve(loss, metrics, True))
        covered_workloads += len(covered) > before
    if not 0 < len(covered) < len(full):
        raise ValueError("Expected partial test-accuracy coverage on PD1")

    full_means = cache(lambda setting: resources.evaluate(full, setting))
    subset_means = cache(lambda setting: covered_means(covered, setting))
    fixed_caps: dict[str, dict[tuple[str, float], FixedCap]] = {}
    candidates: dict[str, int] = {}
    best: dict[str, dict[float, Candidate]] = {}
    for grid_name, filename in ARCHIVES.items():
        archive = json.loads((results / filename).read_text(encoding="utf-8"))
        config = archive["config"]
        panel = archive["panels"]["lobo/pd1"]
        if config["excluded_workloads"] or panel["target_curves"] != len(full):
            raise ValueError(f"{filename}: expected the full-source PD1 panel")
        grid: list[Setting] = [(count, delta) for count, delta in config["patience_grid"]]
        choices = panel["folds"]["pd1"]["choices"][PAT]
        caps_for_grid = fixed_caps[grid_name] = {}
        for risk, _ in RISKS:
            column, upper = L.RISKS[risk]
            scale = RISK_SCALE[risk]
            caps = (L.TUNE_BUDGETS * upper).tolist()
            selected, = choices[risk]["full"]
            if len(selected) != len(caps) or any(not -1 <= i < len(grid) for i in selected):
                raise ValueError(f"{filename}/{risk}: invalid archived selections")
            points = panel["comparison"][risk]["policies"][f"{PAT} | {risk} | full"]["points"]
            for i in reported_cap_indices(caps, upper):
                setting = None if selected[i] == -1 else grid[selected[i]]
                _, means = full_means(setting)
                release_risk = float(means[column] * scale)
                np.testing.assert_allclose([release_risk, means[accuracy.SAVED]],
                                           [points["risk"][i], points["saved"][i]], rtol=1e-10, atol=1e-10)
                subset = subset_means(setting)
                caps_for_grid[risk, caps[i]] = FixedCap(release_risk, float(subset[column] * scale),
                                                       float(subset[accuracy.DROP]))

        candidates[grid_name] = len(grid)
        capped_column = L.RISKS[CAPPED][0]
        sweep = []
        for setting in [None, *grid]:
            total_saved, means = full_means(setting)
            sweep.append(Candidate(setting, float(total_saved), float(means[capped_column])))
        if not np.isfinite([point[1:] for point in sweep]).all():
            raise ValueError(f"{filename}: nonfinite candidate savings or capped regret")
        best[grid_name] = {ceiling: best_at_ceiling(sweep, ceiling) for ceiling in resources.CEILINGS}
    return Report(len(full), len(covered), covered_workloads, fixed_caps, candidates, best)


def markdown(report: Report) -> str:
    labels = dict(RISKS)
    lines = [
        "# Held-out PD1 test coverage and full candidate replay",
        "",
        f"The release has {report.full_runs:,} runs. The same archived source selections are replayed on "
        f"{report.covered_runs:,} runs across {report.covered_workloads} workloads with complete finite "
        "test-accuracy trajectories. Risks and signed test-accuracy drops weight runs equally. "
        "Positive drops mean the retained checkpoint had lower accuracy than the full-budget "
        "validation-selected checkpoint. Each row uses the risk calibrated at that source cap.",
        "",
        "| Source risk | Cap (%) | Matched release risk (%) | Expanded release risk (%) "
        "| Matched covered risk (%) | Expanded covered risk (%) | Matched drop (pp) | Expanded drop (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (risk, cap), matched in report.fixed_caps["matched"].items():
        expanded = report.fixed_caps["expanded"][risk, cap]
        values = (matched.release_risk_pct, expanded.release_risk_pct, matched.covered_risk_pct,
                  expanded.covered_risk_pct, matched.mean_drop_pp, expanded.mean_drop_pp)
        lines.append(f"| {labels[risk]} | {cap:.2f} | " + " | ".join(f"{v:z.3f}" for v in values) + " |")

    lines.extend([
        "",
        f"The retrospective sweep compares all {report.candidates['matched']} matched-count and "
        f"{report.candidates['expanded']} expanded-grid archived candidates and includes full-budget "
        "fallback. Selection uses full-release realized capped regret and maximizes the share of total "
        "recorded optimizer steps saved, with lower risk breaking savings ties.",
        "",
        "| Realized capped-regret ceiling (%) | Grid | Setting | Total steps saved (%) | Realized capped regret (%) |",
        "|---:|---|---|---:|---:|",
    ])
    for grid_name, choices in report.best.items():
        for ceiling, point in choices.items():
            setting = "Full budget"
            if point.setting is not None:
                count, delta = point.setting
                patience = f"count {count:g}" if count >= 1 else f"{count:.1%} of budget"
                setting = f"{patience}, {delta:g} relative minimum improvement"
            lines.append(f"| {ceiling:.2f} | {grid_name} | {setting} | {point.total_saved_pct:.2f} "
                         f"| {point.capped_regret_pct:.3f} |")
    return "\n".join(lines) + "\n"


def self_check() -> None:
    accuracy.self_check()
    resources.self_check()
    run = {"val_loss": [4.0, 4.0, 2.0], "test_loss": [1.0] * 3, "test_acc": [0.75, 1.0, 0.875]}
    curve = accuracy.Curve(run["val_loss"], L.metrics_at_each_epoch(run), True)
    means = covered_means([curve], (1, 0.0))
    assert means[accuracy.DROP] == 12.5
    assert means[L.RISKS[CAPPED][0]] == 10.0
    assert means[L.RISKS["premature_rate_pct"][0]] * 100 == 100.0
    assert covered_means([curve], None)[accuracy.DROP] == 0.0

    fallback = Candidate(None, 0.0, 0.0)
    feasible = Candidate((2, 0.005), 15.0, 0.25)
    faster = Candidate((1, 0.005), 20.0, 0.5)
    assert best_at_ceiling([fallback, feasible, faster], 0.25) == feasible
    assert best_at_ceiling([fallback, feasible, faster], 0.1) == fallback


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--self-check", action="store_true", help="run only the synthetic checks")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("PD1 test-coverage self-check passed")
        return
    args.output.write_text(markdown(replay()), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
