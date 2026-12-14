"""Convert the Google Research PD1 release to per-task replay curves."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory
from typing import Iterator

from experiments.jmlr.lcbench_convert import OUTPUT as LCBENCH, finite, write_records
from experiments.jmlr.replay_resources import wait_for_memory

OUTPUT = LCBENCH.parent / "pd1"
MEMBER = re.compile(r"pd1_(?:un)?matched_phase[01]_results\.jsonl\.gz")
CE, ERROR = "ce_loss", "error_rate"
MIN_POINTS, MIN_CONFIGS, MAX_CONFIGS = 10, 20, 100
HYPERPARAMETERS = ("hps.lr_hparams.initial_value", "hps.lr_hparams.power",
                   "hps.lr_hparams.decay_steps_factor", "hps.opt_hparams.momentum")
TASK_COLUMNS = ("dataset", "model", "hps.batch_size")
TRIAL_COLUMNS = ("trial_dir", "status", "global_step", *HYPERPARAMETERS,
                 *(f"{split}/{metric}" for split in ("train", "valid", "test") for metric in (CE, ERROR)))


def trials(path: Path) -> Iterator[tuple[str, dict]]:
    seen: set[str] = set()
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = Path(member.name).name
            if not member.isfile() or not MEMBER.fullmatch(name):
                continue
            stream = archive.extractfile(member)
            if stream is None or name in seen:
                raise ValueError(f"Missing or duplicate PD1 member {name}")
            seen.add(name)
            with stream, gzip.open(stream, "rt", encoding="utf-8") as lines:
                for line in lines:
                    yield name, json.loads(line)
    if len(seen) != 4:
        raise ValueError(f"Expected four PD1 data members, found {sorted(seen)}")


def measurements(row: dict, field: str, budget: int) -> list[float | None]:
    values = row.get(field)
    if values is None:
        return [None] * budget
    if len(values) != budget:
        raise ValueError(f"{row['trial_dir']}/{field}: measurements do not align with global_step")
    return [finite(x) for x in values]


def partition_trials(path: Path, directory: Path) -> dict[str, tuple[str, str, int]]:
    tasks: dict[str, tuple[str, str, int]] = {}
    with ExitStack() as stack:
        streams = {}
        for member, row in trials(path):
            dataset, model, batch_size = (row[name] for name in TASK_COLUMNS)
            task = (dataset, model, int(batch_size))
            slug = f"{dataset}__{model}__{task[2]}"
            if not re.fullmatch(r"[A-Za-z0-9_-]+", slug) or tasks.setdefault(slug, task) != task:
                raise ValueError(f"Invalid or ambiguous PD1 task {task}")
            if slug not in streams:
                streams[slug] = stack.enter_context(gzip.open(
                    directory / f"{slug}.jsonl.gz", "wt", encoding="utf-8", compresslevel=1))
            projected = {key: row[key] for key in TRIAL_COLUMNS if key in row}
            projected["source_member"] = member
            streams[slug].write(json.dumps(projected, separators=(",", ":")) + "\n")
    return tasks


def select_trials(rows: Iterator[dict], slug: str) -> tuple[str, Counter[str], int, list[tuple[str, dict]]]:
    stat: Counter[str] = Counter()
    ce_reported = False
    seen: set[str] = set()
    eligible: dict[str, set[tuple[float, ...]]] = {metric: set() for metric in (CE, ERROR)}
    selected: dict[str, dict[tuple[float, ...], tuple[str, dict]]] = {metric: {} for metric in (CE, ERROR)}
    for row in rows:
        trial_id = row["trial_dir"]
        if trial_id in seen:
            raise ValueError(f"Duplicate PD1 trial {slug}/{trial_id}")
        seen.add(trial_id)
        stat["source_trials"] += 1
        steps = row.get("global_step") or []
        stat["max_evaluation_points"] = max(stat["max_evaluation_points"], len(steps))
        if any(x is not None and finite(x) is not None for x in (row.get(f"valid/{CE}") or [])):
            ce_reported = True
        if row["status"] != "done":
            stat["excluded_incomplete_status"] += 1
            continue
        if len(steps) < MIN_POINTS:
            stat["excluded_too_few_points"] += 1
            continue
        if steps[0] < 0 or any(a >= b for a, b in zip(steps, steps[1:])):
            raise ValueError(f"{trial_id}: invalid global_step sequence")
        config = tuple(float(row[k]) for k in HYPERPARAMETERS)
        digest = hashlib.sha256(f"0/{slug}/{config}".encode()).hexdigest()
        for metric in (CE, ERROR):
            monitored = measurements(row, f"valid/{metric}", len(steps))
            if None in monitored:
                stat[f"incomplete_{metric}"] += 1
                continue
            if config in eligible[metric]:
                stat[f"duplicate_config_{metric}"] += 1
                continue
            eligible[metric].add(config)
            pool = selected[metric]
            worst = max(pool, key=lambda c: pool[c][0]) if len(pool) == MAX_CONFIGS else None
            if worst is not None:
                if digest >= pool[worst][0]:
                    continue
                del pool[worst]
            pool[config] = (digest, row)
    metric = CE if ce_reported else ERROR
    return metric, stat, len(eligible[metric]), list(selected[metric].values())


def convert_tasks(tasks: dict[str, tuple[str, str, int]], directory: Path, output: Path, audit: dict) -> None:
    for slug, task in sorted(tasks.items()):
        wait_for_memory()
        with gzip.open(directory / f"{slug}.jsonl.gz", "rt", encoding="utf-8") as stream:
            metric, counts, eligible, selected = select_trials(map(json.loads, stream), slug)
        meta = {"task": task, "monitor": f"valid/{metric}", **dict(sorted(counts.items())),
                "eligible_configs": eligible}
        if eligible < MIN_CONFIGS:
            reason = ("fewer than 10 evaluation points" if meta["max_evaluation_points"] < MIN_POINTS
                      else "fewer than 20 complete distinct configurations")
            audit["excluded"][slug] = {**meta, "reason": reason}
            print(f"{slug}: excluded ({reason})", flush=True)
            continue
        records = []
        for digest, row in selected:
            steps = row["global_step"]
            budget = len(steps)
            val_error = measurements(row, f"valid/{ERROR}", budget)
            test_error = measurements(row, f"test/{ERROR}", budget)
            records.append({
                "run_id": f"pd1_{slug}/{row['trial_dir']}", "workload": f"pd1_{slug}",
                "config_id": digest, "trial_id": row["trial_dir"], "batch_size": task[2],
                "source_member": row["source_member"],
                "hparams": {name: row[name] for name in HYPERPARAMETERS},
                "global_step": steps, "grad_norm": [],
                "val_loss": measurements(row, f"valid/{metric}", budget),
                "train_loss": measurements(row, f"train/{metric}", budget),
                "test_loss": measurements(row, f"test/{metric}", budget),
                "val_acc": [1 - x if x is not None else None for x in val_error],
                "test_acc": [1 - x if x is not None else None for x in test_error],
            })
        records.sort(key=lambda r: r["config_id"])
        write_records(output / f"curves_{slug}.jsonl", records)
        audit["datasets"][slug] = {
            **meta, "selected_ids": [r["config_id"] for r in records],
            "evaluation_points": sorted({len(r["global_step"]) for r in records}),
            "complete_test_loss_curves": sum(None not in r["test_loss"] for r in records),
            "complete_test_accuracy_curves": sum(None not in r["test_acc"] for r in records),
        }
        print(f"{slug}: {len(records)}/{eligible}, {meta['monitor']}", flush=True)


def convert(path: Path, output: Path) -> dict:
    wait_for_memory()
    audit: dict = {"source": path.name, "sampling_seed": 0, "datasets": {}, "excluded": {}}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as name:
        directory = Path(name)
        convert_tasks(partition_trials(path, directory), directory, output, audit)
    (output / "conversion_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    convert(args.source, args.output)


if __name__ == "__main__":
    main()
