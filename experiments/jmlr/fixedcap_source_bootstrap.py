"""Resample source workloads. Run with python -m experiments.jmlr.fixedcap_source_bootstrap."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.jmlr import phase2_public as L
from experiments.jmlr import phase2c as C
from experiments.jmlr.fixedcap_paired import N_DRAWS, SEED
from experiments.jmlr.fixedcap_weighting import ARCHIVES, PANEL, Setting
from experiments.jmlr.operating_points import RESULTS_DIR, RISKS, reported_cap_indices

OUTPUT = RESULTS_DIR / "figures" / "fixedcap_source_bootstrap.md"
MIXTURES = {"Full source mixture": ARCHIVES, "Excluding NAS-Bench-201": {
    "matched": "phase2c_paired_nonb_union.json", "expanded": "phase2c_paired_nonb_both.json",
}}


class Row(NamedTuple):
    mixture: str
    risk: str
    cap_pct: float
    matched_above_pct: float
    expanded_above_pct: float
    expanded_lower_savings_pct: float
    equal_savings_pct: float


def select_draws(saved: L.Array, risks: L.Array, caps: list[float]) -> L.Indices:
    """Sort each draw by source savings and risk, then take the first eligible candidate."""
    order = np.lexsort((risks, -saved), axis=1)
    ordered_risks = np.take_along_axis(risks, order, axis=1)
    rows = np.arange(len(saved))
    selected = []
    for cap in caps:
        eligible = np.isfinite(ordered_risks) & (ordered_risks <= cap)
        first = order[rows, eligible.argmax(axis=1)]
        selected.append(np.where(eligible.any(axis=1), first, -1))
    return np.asarray(selected)


def self_check() -> None:
    saved = np.array([[5, 5, 5, 8], [15, 7, 8, 9]], dtype=float)
    risks = np.array([[0.25, 0.1, 0.1, 0.3], [np.nan, 0.6, 0.1, 0.2]])
    caps = (L.TUNE_BUDGETS * 1.0).tolist()
    expected = [C.select(s, r, 1.0)["full"] for s, r in zip(saved, risks, strict=True)]
    np.testing.assert_array_equal(select_draws(saved, risks, caps).T, expected)


def replay(results: Path = RESULTS_DIR) -> list[Row]:
    self_check()
    archives = {name: json.loads((results / name).read_text(encoding="utf-8"))
                for mixture in MIXTURES.values() for name in mixture.values()}
    grids: dict[str, list[Setting]] = {
        name: [(count, delta) for count, delta in archive["config"]["patience_grid"]]
        for name, archive in archives.items()
    }
    settings = list(dict.fromkeys(setting for grid in grids.values() for setting in grid))
    original = L.PATIENCE.copy()
    try:
        L.PATIENCE[:] = settings
        cohort, sources, panels = C.build()
    finally:
        L.PATIENCE[:] = original
    (tag, source_groups, target_groups), = panels[PANEL]
    test = np.concatenate([cohort.groups[g] for g in target_groups])
    columns = [0, *(L.RISKS[risk][0] for risk, _ in RISKS)]
    scales = np.array([1, 1, 100])

    def outcomes(indices: L.Indices) -> L.Array:
        return L.policy_outcomes(cohort, indices, cohort.patience[:, indices])[..., columns]

    target = outcomes(test).mean(axis=1) * scales
    fallback = L.policy_outcomes(cohort, test, cohort.budgets[test])[:, columns].mean(axis=0) * scales
    group_totals = {g: outcomes(cohort.groups[g]).sum(axis=1) for g in source_groups}
    assert np.isfinite(target).all() and np.isfinite(fallback).all()
    assert all(np.isfinite(sums).all() for sums in group_totals.values())

    rng = np.random.default_rng(SEED)
    rows = []
    for mixture, files in MIXTURES.items():
        exclusions = {tuple(archives[name]["config"]["excluded_workloads"]) for name in files.values()}
        excluded, = exclusions
        assert set(excluded) <= set(source_groups)
        releases = [sorted(set(groups) - set(excluded)) for release, groups in sources.items() if release != tag]
        # Keep release ordering fixed across runs and use the same release-stratified draws for both grids.
        sums = np.zeros((N_DRAWS, len(settings), len(columns)))
        counts = np.zeros(N_DRAWS, dtype=np.int64)
        with threadpool_limits(limits=1):
            for groups in filter(None, releases):
                n = len(groups)
                draws = rng.integers(n, size=(N_DRAWS, n))
                weights = np.count_nonzero(draws[..., None] == np.arange(n), axis=1)
                totals = np.stack([group_totals[g] for g in groups])
                sums += (weights @ totals.reshape(n, -1)).reshape(sums.shape)
                counts += weights @ np.array([len(cohort.groups[g]) for g in groups])
        sampled = sums / counts[:, None, None] * scales
        train = np.concatenate([cohort.groups[g] for g in source_groups if g not in excluded])
        for col, (risk, _) in enumerate(RISKS, 1):
            upper = L.RISKS[risk][1]
            caps = (L.TUNE_BUDGETS * upper).tolist()
            shown = reported_cap_indices(caps, upper)
            selected = []
            for name in files.values():
                panel = archives[name]["panels"][PANEL]
                grid = [settings.index(setting) for setting in grids[name]]
                original_outcomes = L.policy_outcomes(cohort, train, cohort.patience[grid][:, train])
                saved, risks = C.source_risk(cohort, train, original_outcomes, risk)
                choices = C.select(saved, risks, upper)["full"]
                archived, = panel["folds"][tag]["choices"][C.PAT][risk]["full"]
                assert choices == archived, (name, risk, "source choices differ from archive")
                projected = np.vstack((target[grid], fallback))
                measured = projected[choices]
                points = panel["comparison"][risk]["policies"][f"{C.PAT} | {risk} | full"]["points"]
                np.testing.assert_allclose(measured[:, 0], points["saved"], atol=1e-10, rtol=0)
                np.testing.assert_allclose(measured[:, col], points["risk"], atol=1e-10, rtol=0)
                picks = select_draws(sampled[:, grid, 0], sampled[:, grid, col], [caps[i] for i in shown])
                selected.append(projected[picks])

            matched, expanded = selected
            for cap_index, a, b in zip(shown, matched, expanded, strict=True):
                cap = caps[cap_index]
                rows.append(Row(mixture, risk, cap, 100 * float(np.mean(a[:, col] > cap)),
                                100 * float(np.mean(b[:, col] > cap)),
                                100 * float(np.mean(b[:, 0] < a[:, 0])),
                                100 * float(np.mean(b[:, 0] == a[:, 0]))))
    return rows


def markdown(rows: list[Row]) -> str:
    lines = [
        "# Source-workload resampling on held-out LCBench",
        "",
        f"Each source mixture uses {N_DRAWS:,} paired draws (NumPy seed {SEED}). Within each source release, "
        "sample its workloads with replacement, then calibrate both grids on the sampled curves using "
        "equal curve weights. Select at each fixed source cap with full-budget fallback and evaluate on "
        "the fixed LCBench curves. Report the percentage of draws above the source cap on LCBench and "
        "the percentage in which expanded-grid patience saves less than or the same as matched-count "
        "patience. These are descriptive sensitivity results conditional on the observed releases.",
        "",
        "| Source mixture | Risk | Cap (%) | Matched above cap (%) | Expanded above cap (%) | "
        "Expanded saves less (%) | Equal savings (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    labels = dict(RISKS)
    lines.extend(f"| {mixture} | {labels[risk]} | {cap:.2f} | {matched:.2f} | {expanded:.2f} | {less:.2f} | {equal:.2f} |"
                 for mixture, risk, cap, matched, expanded, less, equal in rows)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(markdown(replay()), encoding="utf-8")
    print(f"Wrote {OUTPUT}")
