"""Phase 2c add-on: LC-PFN as a source-calibrated stopping baseline.

Uses the stop scores written by lcpfn_scores.py and the exact Phase 2c
protocol (same panels, selection rule, fallbacks, bootstrap and Holm), with
LC-PFN and patience as the only methods. LC-PFN needs no fitting; its
threshold is calibrated on source scores like every learned gate.

    python -m experiments.jmlr.phase2c_lcpfn --workers 2
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments import benchmark as B
from experiments import generalization as G
from experiments.jmlr import phase1_replay as P
from experiments.jmlr import phase2_public as L
from experiments.jmlr import phase2c as C

SCORES = P.OUT / "lcpfn_scores.json"
OUT = P.OUT / "phase2c_lcpfn.json"
NAME = "LC-PFN (probability of improvement)"
_scores: np.ndarray


def init_worker(fields: dict, scores_path: str) -> None:
    global _scores
    C.init_worker(fields)
    _scores = np.load(scores_path, mmap_mode="r")


def evaluate(job: C.Job):
    started = time.process_time()
    cohort = C._cohort
    train = np.concatenate([cohort.groups[g] for g in job.source_groups])
    test = np.concatenate([cohort.groups[g] for g in job.target_groups])
    full_t = L.policy_outcomes(cohort, test, cohort.budgets[test])
    policies = {L.FULL: full_t[None]}
    choices: dict = {}

    def calibrated(name, src_out, tgt_out):
        for risk, (_, cap_max) in L.RISKS.items():
            saved, risk_v = C.source_risk(cohort, train, src_out, risk)
            for fb, idxs in C.select(saved, risk_v, cap_max).items():
                policies[f"{name} | {risk} | {fb}"] = np.stack([tgt_out[i] if i >= 0 else full_t for i in idxs])
                choices.setdefault(name, {}).setdefault(risk, {})[fb] = idxs

    src_pat = L.policy_outcomes(cohort, train, cohort.patience[:, train])
    tgt_pat = L.policy_outcomes(cohort, test, cohort.patience[:, test])
    policies[f"{C.PAT} | envelope"] = tgt_pat
    calibrated(C.PAT, src_pat, tgt_pat)

    # Decision points without a score (failed runs, missing accuracy) never trigger a stop.
    src_scores = np.asarray(_scores[train], dtype=float)
    tgt_scores = np.asarray(_scores[test], dtype=float)
    finite_src = src_scores[np.isfinite(src_scores) & np.isfinite(cohort.y[train])]
    thresholds = P.calibrated_thresholds(finite_src)
    tgt_out = L.replay(cohort, test, np.where(np.isfinite(tgt_scores), tgt_scores, -np.inf).reshape(-1), thresholds)
    src_out = L.replay(cohort, train, np.where(np.isfinite(src_scores), src_scores, -np.inf).reshape(-1), thresholds)
    policies[f"{NAME} | envelope"] = tgt_out
    calibrated(NAME, src_out, tgt_out)
    return test, policies, {"cpu_seconds": time.process_time() - started, "choices": choices}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-bootstrap", type=int, default=5000)
    ap.add_argument("--patience-grid", choices=("abs", "both"), default="abs")
    ap.add_argument("--output", type=Path, default=OUT)
    ap.add_argument("--panels", default="lowo/own_v2,lobo/own_v2,lobo/lcbench,lobo/nb201,lobo/pd1,pooled,lowo/pd1,lowo/lcbench")
    args = ap.parse_args()
    if args.patience_grid == "both":
        from experiments.jmlr.patience_per_source import REL
        L.PATIENCE[:] = list(L.PATIENCE) + REL
    own = {}
    for w in G.WORKLOAD_LABELS:
        path = B.REPO_ROOT / "experiments" / "data_v2" / f"curves_{w}.jsonl"
        own[w] = [{**r, "run_id": f"{w}/{r['run_id']}"}
                  for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r]
    sources = {"own_v2": tuple(f"own_v2/{n}" for n in own)}
    groups = dict(zip(sources["own_v2"], own.values()))
    for bench, path in (("lcbench", L.OUTPUT), ("nb201", L.NB201_OUTPUT), ("pd1", L.PD1_OUTPUT)):
        workloads, _ = L.read_public(path, bench)
        sources[bench] = tuple(f"{bench}/{n}" for n in workloads)
        groups.update(zip(sources[bench], workloads.values()))
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        cohort = L.prepare(groups)
    raw = json.loads(SCORES.read_text())
    missing = [i for i in cohort.ids if i not in raw]
    if missing:
        raise SystemExit(f"{len(missing)} curves lack LC-PFN scores, e.g. {missing[:3]}")
    scores = np.full(cohort.y.shape, np.nan)
    for row, rid in enumerate(cohort.ids):
        vals = np.array([np.nan if v is None else v for v in raw[rid]], dtype=float)
        scores[row, :len(vals)] = vals[:scores.shape[1]]
    all_w = tuple(groups)
    panels: dict[str, list] = {}
    for b, held in sources.items():
        panels[f"lobo/{b}"] = [(b, tuple(w for w in all_w if w not in held), held)]
    pooled = [tuple(w for names in sources.values() for w in names[i::5]) for i in range(5)]
    panels["pooled"] = [(f"fold_{i}", tuple(w for w in all_w if w not in h), h) for i, h in enumerate(pooled)]
    for b in ("own_v2", "lcbench", "pd1"):
        panels[f"lowo/{b}"] = [(w, tuple(s for s in sources[b] if s != w), (w,)) for w in sources[b]]
    result = {"config": {"method": NAME, "scores": str(SCORES.name), "x5": "not used",
                         "selection_rule": "as phase2c", "bootstrap": f"{args.n_bootstrap} draws",
                         "patience_grid": [list(x) for x in L.PATIENCE]},
              "panels": {}}
    with TemporaryDirectory(prefix="phase2c-lcpfn-") as tmp:
        shared = vars(cohort).copy()
        for k, v in shared.items():
            if isinstance(v, np.ndarray) and v.nbytes >= 2**20:
                p = Path(tmp) / f"{k}.npy"
                np.save(p, v, allow_pickle=False)
                shared[k] = p
        spath = Path(tmp) / "lcpfn.npy"
        np.save(spath, scores)
        for name in args.panels.split(","):
            jobs = [C.Job(name, t, s, h, 0, False) for t, s, h in panels[name]]
            targets = tuple(dict.fromkeys(g for j in jobs for g in j.target_groups))
            target_ix = np.concatenate([cohort.groups[g] for g in targets])
            pos = {int(i): k for k, i in enumerate(target_ix)}
            policies = {}
            with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(shared, str(spath))) as ex:
                pending = [ex.submit(evaluate, j) for j in jobs]
                while pending:
                    done, rest = wait(pending, return_when=FIRST_COMPLETED)
                    pending = list(rest)
                    for fut in done:
                        test, res, _ = fut.result()
                        cols = [pos[int(i)] for i in test]
                        for k, v in res.items():
                            policies.setdefault(k, np.full((len(v), len(target_ix), len(L.METRICS)), np.nan))
                            policies[k][:, cols] = v
            result["panels"][name] = {"status": "complete", "target_curves": len(target_ix),
                                      "comparison": C.analyse(L.restrict_target(cohort, target_ix),
                                                              policies, args.n_bootstrap)}
            L.write_result(args.output, result)
            print(f"{name} done", flush=True)


if __name__ == "__main__":
    main()
