"""Convert the official LCBench ZIP or JSON into per-dataset replay curves.

Run with `python -m experiments.jmlr.lcbench_convert PATH` from repo root.
The default uses 100 configurations per dataset. Pass --full for all 2,000.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import io
import json
import math
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile
from typing import Iterable, Iterator, TextIO
from zipfile import ZipFile

OUTPUT = Path(__file__).resolve().parents[1] / "data_public" / "lcbench"
DATASETS = 35
CONFIGS = 2000
BUDGET = 50
CHUNK = 2**21
METRICS = {
    "train_loss": "Train/loss",
    "val_loss": "Train/val_cross_entropy",
    "test_loss": "Train/test_cross_entropy",
    "val_acc": "Train/val_accuracy",
    "test_acc": "Train/test_result",
}


@contextmanager
def open_archive(path: Path) -> Iterator[TextIO]:
    if path.suffix == ".zip":
        with ZipFile(path) as archive:
            member, = [name for name in archive.namelist() if name.endswith(".json")
                       and not name.startswith("__MACOSX/")]
            with archive.open(member) as stream, io.TextIOWrapper(stream, encoding="utf-8") as reader:
                yield reader
    else:
        with path.open(encoding="utf-8") as reader:
            yield reader


class ArchiveReader:
    """Read the outer two JSON objects incrementally, one configuration at a time."""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.buffer = ""
        self.position = 0
        self.decoder = json.JSONDecoder()

    def refill(self) -> bool:
        chunk = self.stream.read(CHUNK)
        self.buffer = self.buffer[self.position:] + chunk
        self.position = 0
        return bool(chunk)

    def peek(self) -> str:
        while True:
            while self.position < len(self.buffer):
                char = self.buffer[self.position]
                if char not in " \t\r\n":
                    return char
                self.position += 1
            if not self.refill():
                return ""

    def expect(self, char: str) -> None:
        actual = self.peek()
        if actual != char:
            raise ValueError(f"Expected {char!r}, got {actual!r}")
        self.position += 1

    def value(self) -> object:
        self.peek()
        refilled = False
        while True:
            try:
                value, self.position = self.decoder.raw_decode(self.buffer, self.position)
                return value
            except json.JSONDecodeError:
                # The official records are far smaller than a chunk. A value
                # can straddle two chunks, but a third read signals corruption.
                if refilled or not self.refill():
                    raise
                refilled = True

    def keys(self) -> Iterator[str]:
        self.expect("{")
        if self.peek() != "}":
            while True:
                key = self.value()
                if not isinstance(key, str):
                    raise ValueError(f"Expected an object key, got {key!r}")
                self.expect(":")
                yield key
                if self.peek() != ",":
                    break
                self.expect(",")
        self.expect("}")


def finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def write_records(path: Path, rows: Iterable[dict]) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".part") as stream:
        temp = Path(stream.name)
        try:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.close()
            temp.replace(path)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)


def convert_curve(dataset: str, config_id: int, source: dict) -> tuple[dict, set[str]]:
    log, config, results = source["log"], source["config"], source["results"]
    if log["epoch"] != list(range(BUDGET + 2)):
        raise ValueError(f"{dataset}/{config_id}: unexpected epoch indices")
    record = {
        "run_id": f"lcbench_{dataset}/{config_id}",
        "workload": f"lcbench_{dataset}",
        "config_id": config_id,
        "openml_task_id": results["OpenML_task_id"],
        "lr": config["learning_rate"],
        "batch_size": config["batch_size"],
        "seed": results["seed"],
        "grad_norm": [],
    }
    flags: set[str] = set()
    for field, metric in METRICS.items():
        if metric not in log and field.endswith("_acc"):
            continue
        values = log[metric]
        if len(values) != BUDGET + 2:
            raise ValueError(f"{record['run_id']}: incomplete {metric}")
        scale = 100 if field.endswith("_acc") else 1
        converted = [None if finite(x) is None else x / scale for x in values[1:BUDGET + 1]]
        flags.update(f"{field}:{'null' if x is None else 'nan' if math.isnan(x) else 'inf'}"
                     for x in values[1:BUDGET + 1] if finite(x) is None)
        record[field] = converted
    if len(log["time"]) != BUDGET + 2:
        raise ValueError(f"{record['run_id']}: incomplete time log")
    times = [finite(x) for x in log["time"][:BUDGET + 1]]
    epoch_seconds = [b - a if a is not None and b is not None and b >= a else None
                     for a, b in zip(times, times[1:])]
    if None in epoch_seconds:
        flags.add("invalid_epoch_seconds")
    record["epoch_seconds"] = epoch_seconds
    record["wall_seconds"] = sum(epoch_seconds) if None not in epoch_seconds else None
    val = record["val_loss"]
    good = [v for v in val if v is not None]
    if not good:
        flags.add("no_finite_val_loss")
    elif min(good) == 0:
        flags.add("zero_best_val_loss")
    if good and val[-1] is not None and val[-1] > 2 * min(good):
        flags.add("final_val_more_than_double_best")
    return record, flags


def convert(path: Path, output: Path, full: bool) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    audit: dict = {"source": path.name, "sampling_seed": 0, "full": full, "datasets": {}}
    config_ids = set(range(CONFIGS))
    dataset_names: set[str] = set()
    with open_archive(path) as stream:
        reader = ArchiveReader(stream)
        for dataset in reader.keys():
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", dataset) is None or dataset.lower() in dataset_names:
                raise ValueError(f"Invalid or duplicate dataset name: {dataset!r}")
            dataset_names.add(dataset.lower())
            selected = config_ids if full else set(rng.sample(range(CONFIGS), 100))
            seen: set[int] = set()
            all_flags: Counter[str] = Counter()
            selected_flags: Counter[str] = Counter()
            target = output / f"curves_{dataset}.jsonl"
            with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                    dir=output, delete=False, suffix=".part") as writer:
                temp = Path(writer.name)
                try:
                    for config_key in reader.keys():
                        config_id = int(config_key)
                        if config_id in seen or config_id not in config_ids:
                            raise ValueError(f"{dataset}: unexpected configuration {config_key!r}")
                        seen.add(config_id)
                        record, flags = convert_curve(dataset, config_id, reader.value())
                        all_flags.update(flags)
                        if config_id in selected:
                            selected_flags.update(flags)
                            writer.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
                    if seen != config_ids:
                        raise ValueError(f"{dataset}: missing {len(config_ids - seen)} configurations")
                    writer.close()
                    temp.replace(target)
                finally:
                    writer.close()
                    temp.unlink(missing_ok=True)
            audit["datasets"][dataset] = {
                "source_configs": len(seen), "selected_ids": sorted(selected),
                "source_flags": dict(sorted(all_flags.items())), "selected_flags": dict(sorted(selected_flags.items())),
            }
            print(f"{dataset}: {len(selected)}/{len(seen)}, source flags {dict(all_flags)}", flush=True)
        if reader.peek():
            raise ValueError("Trailing data in LCBench JSON")
    if len(audit["datasets"]) != DATASETS:
        raise ValueError(f"Expected {DATASETS} datasets, found {len(audit['datasets'])}")
    (output / "conversion_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    convert(args.source, args.output, args.full)


if __name__ == "__main__":
    main()
