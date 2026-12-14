"""Reviewer check: is source-tuned patience only weak because its sources are pooled?

In the (B) protocol patience picks, per risk and cap, the setting with the largest
mean source saving whose mean source risk (pooled over all source curves) is under
the cap. On LOBO panels the sources mix benchmarks, and on LOBO LCBench no setting
meets the caps, so patience falls back to the full budget. This script keeps the
learned gates' stored results (phase2c_cf3_points.json) and only varies how
patience is tuned on the sources:

  pooled     the (B) rule as in phase2c (check: must reproduce the stored areas)
  balanced   saving and risk averaged per source benchmark, then across benchmarks
  worst      saving averaged as in balanced; risk = worst source benchmark
  per_bench  tuned on each source benchmark separately; the safest of the picks
             (least balanced source saving) is deployed; full budget if any
             benchmark has no eligible setting

Point estimates of the target frontier area only (no bootstrap; no refitting).

--grid: abs = the paper's 1-20 epoch grid; rel = patience as a fraction of each
run's budget; both = union. (Budgets: own v2 40, LCBench 50, NB201 200, PD1 13-1414.)

    python -m experiments.jmlr.patience_per_source --grid both
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np

from experiments.jmlr import phase1_replay as P
from experiments.jmlr import phase2_public as L
from experiments.jmlr import phase2c as C

SRC = P.OUT / "phase2c_cf3_points.json"
REL = list(itertools.product((0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5), (0.0, 0.001, 0.005, 0.01, 0.02)))
PANELS = ("lobo/own_v2", "lobo/lcbench", "lobo/nb201", "lobo/pd1", "pooled")
LEARNED = (P.KAN_H, L.RIDGE, L.EBM)


def select_full(saved, risk_v, cap_max):
    return C.select(saved, risk_v, cap_max)["full"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", choices=("abs", "rel", "both"), default="abs")
    grid = ap.parse_args().grid
    absolute = list(L.PATIENCE)
    L.PATIENCE[:] = {"abs": absolute, "rel": REL, "both": absolute + REL}[grid]
    out_path = P.OUT / f"patience_per_source_{grid}.json"
    cohort, sources, panels = C.build()
    bench_of = {w: b for b, ws in sources.items() for w in ws}
    stored = json.loads(SRC.read_text(encoding="utf-8"))["panels"]
    out = {}
    for name in PANELS:
        jobs = panels[name]
        target_ix = np.concatenate([cohort.groups[g] for j in jobs for g in j[2]])
        target = L.restrict_target(cohort, target_ix)
        pos = {int(i): k for k, i in enumerate(target_ix)}
        variants = ("pooled", "balanced", "worst", "per_bench")
        pol = {}  # (variant, risk) -> [21, target curves, metrics]
        diag = {}
        for tag, src_groups, tgt_groups in jobs:
            train = np.concatenate([cohort.groups[g] for g in src_groups])
            test = np.concatenate([cohort.groups[g] for g in tgt_groups])
            cols = [pos[int(i)] for i in test]
            full_t = L.policy_outcomes(cohort, test, cohort.budgets[test])
            src_pat = L.policy_outcomes(cohort, train, cohort.patience[:, train])
            tgt_pat = L.policy_outcomes(cohort, test, cohort.patience[:, test])
            benches = sorted({bench_of[g] for g in src_groups})
            per = {}
            for b in benches:
                tr_b = np.concatenate([cohort.groups[g] for g in src_groups if bench_of[g] == b])
                mask = np.isin(train, tr_b)
                per[b] = (tr_b, src_pat[:, mask])
            for risk, (_, cap_max) in L.RISKS.items():
                s_pool, r_pool = C.source_risk(cohort, train, src_pat, risk)
                sr = {b: C.source_risk(cohort, tr_b, o, risk) for b, (tr_b, o) in per.items()}
                sr = {b: v for b, v in sr.items() if np.isfinite(v[1]).any()}
                S = np.array([v[0] for v in sr.values()])
                R = np.array([v[1] for v in sr.values()])
                s_bal, r_bal, r_worst = S.mean(0), R.mean(0), R.max(0)
                picks = {}
                picks["pooled"] = select_full(s_pool, r_pool, cap_max)
                picks["balanced"] = select_full(s_bal, r_bal, cap_max)
                picks["worst"] = select_full(s_bal, r_worst, cap_max)
                per_b = [select_full(S[k], R[k], cap_max) for k in range(len(S))]
                picks["per_bench"] = [-1 if any(p[c] < 0 for p in per_b) else
                                      min((p[c] for p in per_b), key=lambda i: s_bal[i])
                                      for c in range(len(per_b[0]))]
                diag.setdefault(tag, {})[risk] = {
                    "pooled_settings": [list(L.PATIENCE[i]) if i >= 0 else None for i in picks["pooled"]],
                    "min_source_risk_pooled": float(np.nanmin(r_pool)),
                    "min_source_risk_per_bench": {b: float(np.nanmin(v[1])) for b, v in sr.items()},
                    "cap_max": cap_max,
                    "picks": picks}
                for v in variants:
                    stack = np.stack([tgt_pat[i] if i >= 0 else full_t for i in picks[v]])
                    key = (v, risk)
                    if key not in pol:
                        pol[key] = np.full((len(stack), len(target_ix), len(L.METRICS)), np.nan)
                    pol[key][:, cols] = stack
        res = {}
        for risk, (metric, cap_max) in L.RISKS.items():
            scale = 100 if risk == "premature_rate_pct" else 1
            comparable = np.isfinite(cohort_full(cohort, target_ix)[:, metric])
            if risk == "test_accuracy_drop_pp":
                comparable &= target.complete_test_accuracy
            if not comparable.any():
                continue
            ix = np.flatnonzero(comparable)
            caps = np.linspace(0, cap_max, 201)
            row = {}
            for v in variants:
                s = L.finite_mean(pol[(v, risk)][:, ix, 0], axis=1)
                r = L.finite_mean(pol[(v, risk)][:, ix, metric] * scale, axis=1)
                row[f"patience_{v}"] = float(C.area(s[None], r[None], caps)[0])
            rep = stored[name]["comparison"].get(risk, {}).get("policies", {})
            row["stored_patience"] = rep.get(f"{C.PAT} | {risk} | full", {}).get("area")
            for m in LEARNED:
                row[m] = rep.get(f"{m} | {risk} | full", {}).get("area")
            res[risk] = row
        out[name] = {"areas_B_full": res, "diagnostics": diag}
        print(name)
        for risk, row in res.items():
            print(f"  {risk:24s} " + "  ".join(f"{k.replace('patience_', 'P_')}={v:6.1f}" for k, v in row.items() if v is not None))
    L.write_result(out_path, out)
    print(f"wrote {out_path}")


def cohort_full(cohort, ix):
    return L.policy_outcomes(cohort, ix, cohort.budgets[ix])


if __name__ == "__main__":
    main()
