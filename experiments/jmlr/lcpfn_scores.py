"""LC-PFN stop scores at every gate decision point (Adriaensen et al., NeurIPS 2023).

Runs in a separate Python 3.10 environment with the official `lcpfn` package
(torch 1.11); it needs only numpy, torch and lcpfn. For a curve with T
evaluations and a decision after `seen` evaluations (seen = 4, 6, ..., < T),
LC-PFN conditions on the validation-accuracy prefix and predicts the accuracy
at evaluation T. The stop score is 100 * (1 - P(acc_T > best accuracy so
far)), using the bar distribution's probability of improvement (the quantity
LC-PFN's own stopping criterion thresholds). Phase 2c calibrates thresholds on
these scores exactly like the learned gates.

LC-PFN was trained on curves of up to 100 epochs. Longer curves are mapped
linearly onto x in [1, 100], and prefixes longer than 100 points are
subsampled evenly (always keeping the last point).

Usage (from the repository root):
    path/to/lcpfn_env/python experiments/jmlr/lcpfn_scores.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lcpfn

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "results" / "jmlr" / "lcpfn_scores.json"
FIRST, EVERY, MAX_X, MAX_CTX = 4, 2, 100.0, 100
OWN = ("fmnist_cnn", "mnist_cnn", "cifar10_cnn", "fmnist_mlp_sgd")


def load() -> dict[str, list[dict]]:
    groups = {}
    for w in OWN:
        path = ROOT / "experiments" / "data_v2" / f"curves_{w}.jsonl"
        groups[f"own_v2/{w}"] = [{**r, "run_id": f"{w}/{r['run_id']}"}
                                 for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r]
    for bench in ("lcbench", "nb201", "pd1"):
        for path in sorted((ROOT / "experiments" / "data_public" / bench).glob("curves_*.jsonl")):
            groups[f"{bench}/{path.stem[7:]}"] = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]
    return groups


def xgrid(T: int) -> np.ndarray:
    e = np.arange(1, T + 1, dtype=np.float32)
    return e if T <= MAX_X else 1 + (MAX_X - 1) * (e - 1) / (T - 1)


def main() -> None:
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
    model = lcpfn.LCPFN().model
    crit = model.criterion
    scores: dict[str, list[float | None]] = json.loads(OUT.read_text()) if OUT.is_file() else {}
    started = time.time()
    for name, runs in load().items():
        if all(r["run_id"] in scores for r in runs):
            continue
        by_T: dict[int, list[dict]] = {}
        for r in runs:
            by_T.setdefault(len(r["val_loss"]), []).append(r)
        for T, members in by_T.items():
            x = xgrid(T)
            acc = np.array([[a if a is not None and np.isfinite(a) else np.nan for a in r["val_acc"]]
                            for r in members], dtype=np.float32)
            acc = np.clip(acc, 0, 1)
            out = np.full((len(members), len(range(FIRST, T, EVERY))), np.nan, dtype=np.float32)
            for j, seen in enumerate(range(FIRST, T, EVERY)):
                ctx = np.arange(seen)
                if seen > MAX_CTX:
                    ctx = np.unique(np.r_[np.linspace(0, seen - 1, MAX_CTX).round().astype(int), seen - 1])
                prefix = acc[:, ctx]
                ok = np.isfinite(prefix).all(axis=1)
                if not ok.any():
                    continue
                pre = torch.from_numpy(prefix[ok].T.copy())                 # [ctx, B]
                xs = torch.from_numpy(np.r_[x[ctx], x[T - 1]]).view(-1, 1, 1).repeat(1, pre.shape[1], 1)
                with torch.no_grad():
                    logits = model((xs, pre), single_eval_pos=len(ctx))[0]  # [B, buckets]
                    best = torch.from_numpy(np.nanmax(acc[ok, :seen], axis=1)).view(-1, 1)
                    p = crit.pi(logits, best).view(-1).numpy()
                out[ok, j] = 100 * (1 - p)
            for r, row in zip(members, out):
                scores[r["run_id"]] = [None if not np.isfinite(v) else float(v) for v in row]
        OUT.write_text(json.dumps(scores))
        print(f"[{time.time() - started:6.0f}s] {name}: {len(runs)} curves", flush=True)


if __name__ == "__main__":
    main()
