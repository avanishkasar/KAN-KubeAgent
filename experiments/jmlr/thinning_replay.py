"""Run the frozen within-trace thinning study with the archived patience menus."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import TypedDict

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from experiments import benchmark as B
from experiments.jmlr import phase2_public as L
from experiments.jmlr import phase2c as C
from experiments.jmlr.fixedcap_pd1_source_menu import INPUTS, LABELS, ORIGINAL, SOURCE, matched_grid
from experiments.jmlr.fixedcap_pd1_test_coverage import RISK_SCALE
from experiments.jmlr.fixedcap_resource_replay import clock_for
from experiments.jmlr.fixedcap_testacc import SAVED
from experiments.jmlr.fixedcap_weighting import Setting
from experiments.jmlr.operating_points import RESULTS_DIR, RISKS, reported_cap_indices

PLAN_COMMIT = "2998440"
STRIDES = (1, 2, 4)
TARGETS = ("lcbench", "pd1")
FRACTIONAL = ("fraction", "expanded")
REFERENCES = ("dense", "observable")
OUTPUT = RESULTS_DIR / "thinning_replay.json"
REPORT = RESULTS_DIR / "figures" / "thinning_replay.md"
CACHE = RESULTS_DIR / "__pycache__" / "thinning_replay"


class Point(TypedDict):
    setting: list[int | float] | None
    source_risk_pct: float
    mean_per_run_saved_pct: float
    dense_risk_pct: float
    observable_risk_pct: float
    total_steps_saved_pct: float | None


class Cap(TypedDict):
    risk: str
    source_cap_pct: float
    displayed: bool
    policies: dict[str, Point]


class Panel(TypedDict):
    source_runs: int
    target_runs: int
    rows: list[Cap]


class Condition(TypedDict):
    stride: int
    offset: int
    panels: dict[str, Panel]


def thin_run(run: dict, stride: int, offset: int) -> dict:
    budget = len(run["val_loss"])
    keep = list(range(offset, budget, stride))
    if not keep or keep[-1] != budget - 1:
        keep.append(budget - 1)
    thinned = {key: [run[key][i] for i in keep]
               for key in ("val_loss", "test_loss", "test_acc") if run.get(key) is not None}
    # Preserve the original resource clock even when the evaluation counter is thinned.
    clock = run.get("global_step", range(1, budget + 1))
    thinned["global_step"] = [clock[i] for i in keep]
    return thinned


def replay_condition(
    stride: int, offset: int, groups: dict[str, list[dict]], folds: dict[str, list[C.PanelFold]],
    grids: dict[str, dict[str, list[Setting]]],
) -> Condition:
    settings = list(dict.fromkeys(setting for panel in grids.values() for grid in panel.values()
                                  for setting in grid))
    grid_indices = {setting: i for i, setting in enumerate(settings)}
    runs = [run for group in groups.values() for run in group]
    slices = np.split(np.arange(len(runs)), np.cumsum([len(group) for group in groups.values()])[:-1])
    members = dict(zip(groups, slices, strict=True))
    shape = (len(settings) + 1, len(runs), len(L.METRICS))  # Last row is full-budget fallback.
    observable = np.empty(shape)
    dense = observable if stride == 1 else np.empty(shape)
    terminal_steps = np.zeros(len(runs))
    for i, run in enumerate(runs):
        thin = thin_run(run, stride, offset)
        budget = len(thin["val_loss"])
        checks = np.arange(B.DEFAULT_FIRST_CHECK, budget, B.DEFAULT_CHECK_EVERY)
        stops, _, _ = L.patience_replay(thin["val_loss"], settings, checks)
        indices = np.append(stops - 1, budget - 1)
        observable[:, i] = L.metrics_at_each_epoch(thin)[indices]
        if stride != 1:
            dense[:, i] = L.metrics_at_each_epoch(thin, validation_reference=run["val_loss"])[indices]
        if "global_step" in run:
            terminal_steps[i] = clock_for(run, "pd1")[-1]

    panels = {}
    for target in TARGETS:
        (_, source_groups, target_groups), = folds[f"lobo/{target}"]
        train = np.concatenate([members[group] for group in source_groups])
        test = np.concatenate([members[group] for group in target_groups])
        src = np.ascontiguousarray(observable[:, train])
        tgt = np.ascontiguousarray(observable[:, test])
        tgt_dense = tgt if stride == 1 else np.ascontiguousarray(dense[:, test])
        if target == "pd1" and (len(test) != 1398 or np.any(terminal_steps[test] <= 0)):
            raise ValueError("Expected 1,398 retained PD1 runs with optimizer-step clocks")
        rows: list[Cap] = []
        for risk, _ in RISKS:
            column, upper = L.RISKS[risk]
            scale = RISK_SCALE[risk]
            caps = (L.TUNE_BUDGETS * upper).tolist()
            displayed = reported_cap_indices(caps, upper)
            saved, source_risk = C.source_risk_from_outcomes(src[:-1], src[-1], risk)
            _, fallback_risk = C.source_risk_from_outcomes(src[-1:], src[-1], risk)
            covered = np.flatnonzero(np.isfinite(tgt[-1, :, column]))
            covered_dense = np.flatnonzero(np.isfinite(tgt_dense[-1, :, column]))
            if not np.array_equal(covered, covered_dense) or len(covered) != len(test):
                raise ValueError(f"{target}/{stride}/{offset}: thinning changed target risk coverage")
            risk_rows: list[Cap] = [
                {"risk": risk, "source_cap_pct": cap, "displayed": i in displayed, "policies": {}}
                for i, cap in enumerate(caps)
            ]
            for name, grid in grids[target].items():
                candidates = [grid_indices[s] for s in grid]
                choices = C.select(saved[candidates], source_risk[candidates], upper)["full"]
                selected = [candidates[i] if i >= 0 else -1 for i in choices]
                # Use the same row layout and reduction as phase2c.analyse for exact archive parity.
                outcomes = tgt[selected]
                observed_risk = L.finite_mean(outcomes[:, covered, column] * scale, axis=1)
                dense_risk = L.finite_mean(tgt_dense[selected][:, covered, column] * scale, axis=1)
                mean_saved = L.finite_mean(outcomes[:, covered, SAVED], axis=1)
                totals = (np.average(outcomes[..., SAVED], axis=1, weights=terminal_steps[test])
                          if target == "pd1" else None)
                for i, row in enumerate(risk_rows):
                    index = selected[i]
                    row["policies"][name] = {
                        "setting": list(settings[index]) if index >= 0 else None,
                        "source_risk_pct": float(source_risk[index] if index >= 0 else fallback_risk[0]),
                        "mean_per_run_saved_pct": float(mean_saved[i]),
                        "dense_risk_pct": float(dense_risk[i]),
                        "observable_risk_pct": float(observed_risk[i]),
                        "total_steps_saved_pct": float(totals[i]) if totals is not None else None,
                    }
            rows.extend(risk_rows)
        panels[target] = {"source_runs": len(train), "target_runs": len(test), "rows": rows}
    return {"stride": stride, "offset": offset, "panels": panels}


def verify_stride_one(reference: Condition, archives: dict[str, dict]) -> None:
    for target, panel in reference["panels"].items():
        for name, archive in archives.items():
            stored = archive["panels"][f"lobo/{target}"]
            grid = archive["config"]["patience_grid"]
            if panel["target_runs"] != stored["target_curves"]:
                raise ValueError(f"{target}/{name}: archive target size differs")
            for risk, _ in RISKS:
                where = f"{target}/{name}/{risk}"
                points = [row["policies"][name] for row in panel["rows"] if row["risk"] == risk]
                archived_indices, = stored["folds"][target]["choices"][C.PAT][risk]["full"]
                archived_settings = [grid[i] if i >= 0 else None for i in archived_indices]
                if [point["setting"] for point in points] != archived_settings:
                    raise ValueError(f"{where}: archive selections differ")
                expected = stored["comparison"][risk]["policies"][f"{C.PAT} | {risk} | full"]["points"]
                for field, expected_values in (("mean_per_run_saved_pct", expected["saved"]),
                                               ("dense_risk_pct", expected["risk"]),
                                               ("observable_risk_pct", expected["risk"])):
                    np.testing.assert_array_equal([p[field] for p in points], expected_values,
                                                  err_msg=f"{where}/{field}")

    lc = [row for row in reference["panels"]["lcbench"]["rows"] if row["displayed"]]
    expected_ranges = {ORIGINAL: (0, 7.00), **dict.fromkeys(FRACTIONAL, (16.57, 48.01))}
    for name, expected_range in expected_ranges.items():
        savings = [row["policies"][name]["mean_per_run_saved_pct"] for row in lc]
        if (round(min(savings), 2), round(max(savings), 2)) != expected_range:
            raise ValueError(f"LCBench/{name}: stride-1 headline savings differ")
    pd1 = reference["panels"]["pd1"]["rows"]
    for name in (ORIGINAL, *FRACTIONAL):
        expected = (20, 19) if name == ORIGINAL else (5, 17)
        counts = tuple(sum(row["policies"][name]["dense_risk_pct"] > row["source_cap_pct"]
                           for row in pd1 if row["risk"] == risk) for risk, _ in RISKS)
        if counts != expected:
            raise ValueError(f"PD1/{name}: stride-1 cap exceedances differ")


def summarize(conditions: list[Condition], reference: Condition) -> dict:
    summaries = {}
    for stride in STRIDES:
        offsets = [condition for condition in conditions if condition["stride"] == stride]
        summaries[stride] = {}
        for target in TARGETS:
            dense_rows = reference["panels"][target]["rows"]
            by_offset = [condition["panels"][target]["rows"] for condition in offsets]
            rows = []
            for baseline, *aligned in zip(dense_rows, *by_offset, strict=True):
                policies = {}
                for name in LABELS:
                    points = [row["policies"][name] for row in aligned]
                    policies[name] = {
                        field: mean(point[field] for point in points)
                        for field in ("mean_per_run_saved_pct", "dense_risk_pct", "observable_risk_pct")
                    }
                    if target == "pd1":
                        policies[name]["total_steps_saved_pct"] = mean(
                            point["total_steps_saved_pct"] for point in points
                        )
                rows.append({**baseline, "policies": policies})
            counts = {}
            for risk, _ in RISKS:
                counts[risk] = {}
                for name in LABELS:
                    changes = [sum(row["policies"][name]["setting"] != base["policies"][name]["setting"]
                                   for row, base in zip(offset, dense_rows, strict=True) if row["risk"] == risk)
                               for offset in by_offset]
                    counts[risk][name] = {
                        "exceedances": {ref: sum(row["policies"][name][f"{ref}_risk_pct"] > row["source_cap_pct"]
                                                 for row in rows if row["risk"] == risk) for ref in REFERENCES},
                        "changed_settings_by_offset": changes,
                        "mean_changed_settings": mean(changes),
                    }
            summaries[stride][target] = {"rows": rows, "counts": counts}
    return summaries


def interpret(summary: dict) -> dict:
    comparisons = []
    for name in FRACTIONAL:
        for first, second, fourth in zip(
            *(summary[stride]["lcbench"]["rows"] for stride in STRIDES), strict=True
        ):
            if not first["displayed"]:
                continue
            gaps = [row["policies"][name]["mean_per_run_saved_pct"]
                    - row["policies"][ORIGINAL]["mean_per_run_saved_pct"] for row in (first, second, fourth)]
            comparisons.append({
                "policy": name, "risk": first["risk"], "source_cap_pct": first["source_cap_pct"],
                "gap_pp_by_stride": dict(zip(STRIDES, gaps, strict=True)),
                "ordering_flip": min(gaps[1:]) < 0,
                "ordering_tie": min(gaps[1:]) == 0,
                "gap_shrinks_by_more_than_half": gaps[-1] < gaps[0] / 2,
            })
    plausible = any(row["ordering_flip"] or row["gap_shrinks_by_more_than_half"] for row in comparisons)
    return {
        "verdict": ("Cadence is a plausible contributor." if plausible
                    else "Cadence alone does not explain the LCBench savings ordering."),
        "comparisons": comparisons,
    }


def markdown(summary: dict, interpretation: dict) -> str:
    labels = dict(RISKS)
    bench_labels = {"lcbench": "LCBench", "pd1": "PD1"}
    policy_columns = " | ".join(LABELS.values())
    lines = [
        "# Within-trace thinning replay",
        "",
        f"**{interpretation['verdict']}** The replay is exploratory. The planned training horizons remain fixed.",
        "",
        "Stride 1 reproduced all archived full-source selections, per-run savings, and primary risks "
        "exactly on both targets across all 42 caps for each primary policy. Calibration uses the best "
        "retained source evaluation as its risk reference. The same settings are scored on the held-out "
        "curves against the original dense minimum and the observable thinned minimum. Savings use "
        "original epoch indices on LCBench and original optimizer steps on PD1. Both matched-count menus "
        "use their stride-1 candidate lists throughout.",
        "",
        "## (i) Caps exceeded out of 21",
        "",
        "Each cell gives dense / observable exceedances. Risks are averaged equally over offsets "
        "before comparison with the source cap. Comparisons use unrounded values.",
        "",
        f"| Target | Stride | Risk | {policy_columns} |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for stride, panels in summary.items():
        for target, panel in panels.items():
            for risk, counts in panel["counts"].items():
                cells = [" / ".join(str(counts[name]["exceedances"][ref]) for ref in REFERENCES) for name in LABELS]
                lines.append(f"| {bench_labels[target]} | {stride} | {labels[risk]} | {' | '.join(cells)} |")

    lines.extend(["", "## (ii) Mean per-run savings at the six displayed caps", "",
                  "Each cell is the percentage of original logged epochs or optimizer steps saved per run, "
                  "averaged equally over offsets."])
    for field, title in (("mean_per_run_saved_pct", "Per-run savings (%)"),
                         ("total_steps_saved_pct", "PD1 total-step savings (%)")):
        lines.extend(["", f"### {title}", "",
                      f"| Target | Stride | Risk | Cap (%) | {policy_columns} |",
                      "|---|---:|---|---:|---:|---:|---:|---:|"])
        for stride, panels in summary.items():
            for target, panel in panels.items():
                if field == "total_steps_saved_pct" and target != "pd1":
                    continue
                for row in panel["rows"]:
                    if row["displayed"]:
                        cells = [f"{row['policies'][name][field]:.2f}" for name in LABELS]
                        lines.append(f"| {bench_labels[target]} | {stride} | {labels[row['risk']]} | "
                                     f"{row['source_cap_pct']:.2f} | {' | '.join(cells)} |")

    lines.extend(["", "## (iii) Settings changed from stride 1 out of 21", "",
                  "Changes compare each selected setting or full-budget fallback with its stride-1 counterpart "
                  "at the same cap. Cells give the mean count across offsets, followed by the counts in offset order.",
                  "", f"| Target | Stride | Risk | {policy_columns} |",
                  "|---|---:|---|---:|---:|---:|---:|"])
    for stride, panels in summary.items():
        for target, panel in panels.items():
            for risk, counts in panel["counts"].items():
                cells = [f"{counts[name]['mean_changed_settings']:g} ({', '.join(map(str, counts[name]['changed_settings_by_offset']))})"
                         for name in LABELS]
                lines.append(f"| {bench_labels[target]} | {stride} | {labels[risk]} | {' | '.join(cells)} |")

    lines.extend(["", "## Interpretation rule", "",
                  "The savings gap is the fractional policy's mean per-run savings minus archive-wide "
                  "matched-count savings, in percentage points. A negative gap at either thinned stride "
                  "reverses the stride-1 ordering. At stride 4, a gap below half the stride-1 gap meets "
                  "the second part of the rule.", "",
                  "| Policy | Risk | Cap (%) | Stride 1 gap | Stride 2 gap | Stride 4 gap | Flip | Shrinks by >50% |",
                  "|---|---|---:|---:|---:|---:|---|---|"])
    for row in interpretation["comparisons"]:
        gaps = " | ".join(f"{value:.2f}" for value in row["gap_pp_by_stride"].values())
        flip = "Yes" if row["ordering_flip"] else "No"
        shrink = "Yes" if row["gap_shrinks_by_more_than_half"] else "No"
        lines.append(f"| {LABELS[row['policy']]} | {labels[row['risk']]} | {row['source_cap_pct']:.2f} | "
                     f"{gaps} | {flip} | {shrink} |")
    lines.extend(["", interpretation["verdict"], ""])
    return "\n".join(lines)


def write_json(path: Path, value: dict) -> None:
    # Independent processes can finish the same condition without sharing a partial file.
    with TemporaryDirectory(dir=path.parent) as temporary:
        staging = Path(temporary) / path.name
        L.write_result(staging, value)
        staging.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Verify stride 1 and exit")
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    args = parser.parse_args()

    signatures = sha256(np.__version__.encode())
    modules = ("phase1_replay.py", "phase2c.py", "phase2_public.py", "fixedcap_pd1_source_menu.py",
               "fixedcap_pd1_test_coverage.py", "fixedcap_resource_replay.py", "fixedcap_testacc.py",
               "operating_points.py")
    for path in (Path(__file__), *(Path(__file__).with_name(name) for name in modules), Path(B.__file__)):
        signatures.update(path.read_bytes())
    archives = {}
    for name, filename in INPUTS.items():
        data = (RESULTS_DIR / filename).read_bytes()
        signatures.update(data)
        archives[name] = json.loads(data)
        if archives[name]["config"]["excluded_workloads"]:
            raise ValueError(f"{filename}: expected a full-source calibration archive")

    groups, sources = C.load_groups()
    folds = C.lobo_panels(sources)
    primary = {name: [tuple(setting) for setting in archive["config"]["patience_grid"]]
               for name, archive in archives.items()}
    horizons = {group: {len(run["val_loss"]) for run in runs} for group, runs in groups.items()}
    if primary[ORIGINAL] != matched_grid(sorted(set.union(*horizons.values()))):
        raise ValueError("Dense horizons do not regenerate the archive-wide menu")
    grids = {}
    for target in TARGETS:
        (_, source_groups, _), = folds[f"lobo/{target}"]
        source_horizons = sorted(set.union(*(horizons[group] for group in source_groups)))
        grids[target] = {**primary, SOURCE: matched_grid(source_horizons)}

    for group, runs in groups.items():
        signatures.update(group.encode())
        for run in runs:
            signatures.update(json.dumps(run, sort_keys=True).encode())
    fingerprint = signatures.hexdigest()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_condition(stride: int, offset: int) -> Condition:
        path = args.cache_dir / f"stride-{stride}-offset-{offset}.json"
        if path.exists():
            try:
                saved = json.loads(path.read_text(encoding="utf-8"))
                condition = saved["condition"]
                if saved["fingerprint"] == fingerprint and (condition["stride"], condition["offset"]) == (stride, offset):
                    print(f"Resumed stride {stride}, offset {offset}", flush=True)
                    return condition
            except (json.JSONDecodeError, KeyError, TypeError):
                pass
        condition = replay_condition(stride, offset, groups, folds, grids)
        write_json(path, {"fingerprint": fingerprint, "condition": condition})
        print(f"Finished stride {stride}, offset {offset}", flush=True)
        return condition

    with threadpool_limits(limits=1):
        reference = get_condition(1, 0)
        verify_stride_one(reference, archives)
        print("Stride 1 verified exactly against the primary archives.", flush=True)
        if args.verify_only:
            return
        conditions = [reference] + [get_condition(stride, offset) for stride in STRIDES[1:]
                                    for offset in range(stride)]

    summary = summarize(conditions, reference)
    interpretation = interpret(summary)
    result = {
        "plan_commit": PLAN_COMMIT,
        "input_fingerprint": fingerprint,
        "archives": INPUTS,
        "stride_1_archive_verified": True,
        "calibration_reference": "observable",
        "policy_grids": grids,
        "conditions": conditions,
        "offset_averaged": summary,
        "interpretation": interpretation,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT, result)
    REPORT.write_text(markdown(summary, interpretation), encoding="utf-8")
    memory = psutil.Process().memory_info()
    print(f"Wrote {OUTPUT} and {REPORT}. Peak working set: {getattr(memory, 'peak_wset', memory.rss) / 2**30:.2f} GiB.")


if __name__ == "__main__":
    main()
