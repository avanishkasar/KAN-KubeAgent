"""Convert the official, trusted NATS-Bench TSS simple tar to replay curves."""
from __future__ import annotations

import argparse
import bz2
from collections import Counter
import json
from pathlib import Path
import pickle
import random
import re
import tarfile
from tempfile import TemporaryDirectory
from typing import Iterator

from experiments.jmlr.lcbench_convert import OUTPUT as LCBENCH, finite, write_records
from experiments.jmlr.replay_resources import wait_for_memory

OUTPUT = LCBENCH.parent / "nb201"
DATASETS = {"cifar10-valid": "ori-test", "cifar100": "x-test", "ImageNet16-120": "x-test"}
BUDGET = 200
ARCHITECTURES = 15_625
MEMBER = re.compile(r"(\d{6})\.pickle\.pbz2")


def series(trial: dict, field: str, split: str, budget: int) -> list[float | None]:
    values = trial[field]
    return [finite(values.get(f"{split}@{epoch}")) for epoch in range(budget)]


def dataset_curves(archive: tarfile.TarFile, members: dict[int, tarfile.TarInfo], dataset: str,
                   candidate_ids: list[int], coverage: Counter[str], complete: list[int]) -> Iterator[dict]:
    test = DATASETS[dataset]
    for architecture in candidate_ids:
        member = members[architecture]
        stream = archive.extractfile(member)
        if stream is None:
            raise ValueError(f"Missing member payload {member.name}")
        with stream, bz2.BZ2File(stream) as payload:
            state = pickle.load(payload)
        long, short = state[str(BUDGET)], state["12"]
        if long["arch_index"] != architecture:
            raise ValueError(f"{member.name}: mismatched architecture index")
        seed = min(long["dataset_seed"][dataset])
        trial = long["all_results"][dataset, seed]
        short_trial = short["all_results"][dataset, min(short["dataset_seed"][dataset])]
        if trial["epochs"] != BUDGET:
            raise ValueError(f"{architecture}/{dataset}: unexpected training budget")
        for split in ("x-valid", "ori-test", "x-test"):
            for budget, entry in ((12, short_trial), (BUDGET, trial)):
                count = sum(v is not None for v in series(entry, "eval_losses", split, budget))
                coverage[f"{budget}/{split}/{count}"] += 1
        monitored = series(trial, "eval_losses", "x-valid", BUDGET)
        if None in monitored:
            continue
        val_acc = series(trial, "eval_acc1es", "x-valid", BUDGET)
        test_acc = series(trial, "eval_acc1es", test, BUDGET)
        complete.append(architecture)
        yield {
            "run_id": f"nb201_{dataset}/{architecture}",
            "workload": f"nb201_{dataset}",
            "config_id": architecture,
            "architecture": long["arch_str"],
            "seed": seed,
            "val_loss": monitored,
            "test_loss": series(trial, "eval_losses", test, BUDGET),
            "train_loss": [finite(trial["train_losses"][i]) for i in range(BUDGET)],
            "val_acc": [x / 100 if x is not None else None for x in val_acc],
            "test_acc": [x / 100 if x is not None else None for x in test_acc],
            "grad_norm": [],
        }


def convert(path: Path, output: Path) -> dict:
    wait_for_memory()
    rng = random.Random(0)
    audit: dict = {"source": path.name, "sampling_seed": 0, "datasets": {}, "excluded": {}}
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r:") as archive, TemporaryDirectory(dir=output) as directory:
        members: dict[int, tarfile.TarInfo] = {}
        for member in archive:
            match = MEMBER.fullmatch(Path(member.name).name)
            if not member.isfile() or match is None:
                continue
            architecture = int(match[1])
            if architecture in members:
                raise ValueError(f"Duplicate architecture {architecture}")
            members[architecture] = member
        if members.keys() != set(range(ARCHITECTURES)):
            raise ValueError(f"Expected all {ARCHITECTURES} architecture entries, found {len(members)}")
        for dataset, test in DATASETS.items():
            wait_for_memory()
            candidate_ids = sorted(rng.sample(range(ARCHITECTURES), 200))
            coverage: Counter[str] = Counter()
            complete: list[int] = []
            name = f"curves_{dataset}.jsonl"
            staged = Path(directory) / name
            write_records(staged, dataset_curves(archive, members, dataset, candidate_ids, coverage, complete))
            meta = {"source_configs": len(members), "candidate_ids": candidate_ids,
                    "loss_coverage_by_budget_split_points": dict(sorted(coverage.items())),
                    "validation_split": "x-valid", "test_split": test}
            if len(complete) == len(candidate_ids):
                audit["datasets"][dataset] = {**meta, "selected_ids": complete}
                staged.replace(output / name)
            else:
                audit["excluded"][dataset] = {
                    **meta, "reason": "Missing the complete 200-epoch x-valid loss",
                    "complete_200_epoch_curves": len(complete),
                }
            print(f"{dataset}: {len(complete)} complete of {len(candidate_ids)} sampled", flush=True)
    (output / "conversion_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Trusted official NATS-TSS simple tar (contains pickles)")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    convert(args.source, args.output)


if __name__ == "__main__":
    main()
