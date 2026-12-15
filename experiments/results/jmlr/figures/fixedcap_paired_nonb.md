# Paired patience-grid comparisons at fixed source caps

Left archive: `phase2c_paired_nonb_union.json`. Right archive: `phase2c_paired_nonb_both.json`.
Savings differences are right minus left in percentage points. Point estimates weight workloads by their evaluable curve counts. Pointwise 95% percentile intervals use 5,000 paired workload resamples with replacement (seed 0), conditional on source-selected policies with full-budget fallback. Regret tails use finite per-curve uncapped validation regret in percent.

| Panel | Calibration risk | Source cap (%) | Workloads | Curves | Savings difference (pp) | 95% CI (pp) | Left P90 (%) | Left max (%) | Right P90 (%) | Right max (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| lobo/lcbench | Capped validation regret | 0.25 | 35 | 3500 | 19.26 | [17.41, 21.19] | 0.00 | 165.40 | 0.25 | 165.40 |
| lobo/lcbench | Capped validation regret | 0.50 | 35 | 3500 | 26.46 | [24.46, 28.41] | 0.00 | 165.40 | 0.92 | 165.40 |
| lobo/lcbench | Capped validation regret | 0.75 | 35 | 3500 | 26.14 | [23.87, 28.41] | 0.03 | 165.40 | 1.43 | 1594.76 |
| lobo/lcbench | Premature-stop rate | 1.25 | 35 | 3500 | 22.35 | [18.95, 25.75] | 0.00 | 0.02 | 0.08 | 165.40 |
| lobo/lcbench | Premature-stop rate | 2.50 | 35 | 3500 | 15.59 | [13.74, 17.48] | 0.00 | 165.40 | 0.10 | 165.40 |
| lobo/lcbench | Premature-stop rate | 3.75 | 35 | 3500 | 22.71 | [20.84, 24.55] | 0.00 | 165.40 | 0.50 | 165.40 |
