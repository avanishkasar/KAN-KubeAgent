"""Collect real, uncontrolled learning curves for the offline benchmark.

Runs training/fashion_mnist_cnn.py - the exact script the live dashboard
controls - over a grid of learning rates, batch sizes and seeds, with no
intervention, and records every epoch's train loss, gradient norm,
validation loss/accuracy and wall-clock time. These full curves are what
experiments/benchmark.py replays every stopping policy against.

Four real workloads are defined (WORKLOADS below). fmnist_cnn is the
workload the live dashboard runs; the other three differ in dataset,
architecture or optimiser and exist to test whether a gate transfers to
training runs it has never seen.

    python -m experiments.collect_curves --workload fmnist_cnn --epochs 40 --parallel 2
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_SCRIPT = REPO_ROOT / "training" / "fashion_mnist_cnn.py"
DATA_DIR = REPO_ROOT / "experiments" / "data"

ADAM_LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
SGD_LRS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
BATCH_SIZES = [64, 256]
SEEDS = [0, 1, 2]

# name -> (training-script arguments, learning-rate grid)
WORKLOADS = {
    "fmnist_cnn": ([], ADAM_LRS),
    "mnist_cnn": (["--dataset", "mnist"], ADAM_LRS),
    "cifar10_cnn": (["--dataset", "cifar10"], ADAM_LRS),
    "fmnist_mlp_sgd": (["--arch", "mlp", "--optimizer", "sgd"], SGD_LRS),
}


def curves_path(workload: str) -> Path:
    """fmnist_cnn keeps its original file name, collected first."""
    return DATA_DIR / ("curves.jsonl" if workload == "fmnist_cnn" else f"curves_{workload}.jsonl")


def run_one(lr: float, batch_size: int, seed: int, epochs: int, subset: int,
            val_size: int, threads: int, extra_args: list[str] | None = None,
            test_size: int = 0) -> dict:
    cmd = [sys.executable, str(TRAINING_SCRIPT), "--epochs", str(epochs), "--lr", str(lr),
           "--batch-size", str(batch_size), "--subset-size", str(subset),
           "--val-size", str(val_size), "--seed", str(seed), "--workers", "0",
           "--cpu-threads", str(threads), "--test-size", str(test_size), *(extra_args or [])]
    start = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    epochs_log = []
    for line in out.stdout.splitlines():
        if line.startswith("{"):
            epochs_log.append(json.loads(line))
    if out.returncode != 0 or len(epochs_log) != epochs:
        raise RuntimeError(f"run lr={lr} bs={batch_size} seed={seed} failed:\n{out.stdout[-2000:]}")
    return {
        "run_id": f"lr{lr:g}_bs{batch_size}_s{seed}",
        "lr": lr, "batch_size": batch_size, "seed": seed,
        "subset_size": subset, "val_size": val_size,
        "train_loss": [e["loss"] for e in epochs_log],
        "grad_norm": [e["grad_norm"] for e in epochs_log],
        "val_loss": [e["val_loss"] for e in epochs_log],
        "val_acc": [e["val_acc"] for e in epochs_log],
        "epoch_seconds": [e["epoch_seconds"] for e in epochs_log],
        **({"test_size": test_size,
            "test_loss": [e["test_loss"] for e in epochs_log],
            "test_acc": [e["test_acc"] for e in epochs_log]} if test_size else {}),
        "wall_seconds": time.time() - start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=sorted(WORKLOADS), default="fmnist_cnn")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--subset-size", type=int, default=4000)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--threads", type=int, default=None, help="CPU threads per run")
    parser.add_argument("--test-size", type=int, default=0,
                        help="Disjoint test images scored every epoch (never seen by a policy)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    extra_args, lrs = WORKLOADS[args.workload]
    args.out = args.out or curves_path(args.workload)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {json.loads(l)["run_id"] for l in args.out.read_text().splitlines() if l.strip()}

    grid = [(lr, bs, s) for lr, bs, s in itertools.product(lrs, BATCH_SIZES, args.seeds)
            if f"lr{lr:g}_bs{bs}_s{s}" not in done]
    print(f"{len(done)} runs already collected, {len(grid)} to go", flush=True)
    threads = args.threads or max(1, 4 // args.parallel)

    def job(cfg):
        lr, bs, s = cfg
        rec = run_one(lr, bs, s, args.epochs, args.subset_size, args.val_size, threads, extra_args,
                      args.test_size)
        rec["workload"] = args.workload
        with args.out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        best = min(rec["val_loss"])
        print(f"done {rec['run_id']}: best val_loss={best:.4f} at epoch "
              f"{rec['val_loss'].index(best) + 1}, {rec['wall_seconds']:.0f}s", flush=True)

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        list(pool.map(job, grid))


if __name__ == "__main__":
    main()
