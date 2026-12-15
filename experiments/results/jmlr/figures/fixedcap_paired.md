# Paired patience-grid comparisons at fixed source caps

Left archive: `phase2c_paired_union.json`. Right archive: `phase2c_paired_both.json`.
Savings differences are right minus left in percentage points. Point estimates weight workloads by their evaluable curve counts. Pointwise 95% percentile intervals use 5,000 paired workload resamples with replacement (seed 0), conditional on source-selected policies with full-budget fallback. Regret tails use finite per-curve uncapped validation regret in percent.

| Panel | Calibration risk | Source cap (%) | Workloads | Curves | Savings difference (pp) | 95% CI (pp) | Left P90 (%) | Left max (%) | Right P90 (%) | Right max (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| lobo/lcbench | Capped validation regret | 0.25 | 35 | 3500 | 30.66 | [26.23, 35.00] | 0.00 | 0.00 | 0.20 | 165.40 |
| lobo/lcbench | Capped validation regret | 0.50 | 35 | 3500 | 36.76 | [32.96, 40.54] | 0.00 | 0.02 | 0.50 | 165.40 |
| lobo/lcbench | Capped validation regret | 0.75 | 35 | 3500 | 41.02 | [37.82, 44.15] | 0.00 | 0.22 | 0.92 | 165.40 |
| lobo/lcbench | Premature-stop rate | 1.25 | 35 | 3500 | 16.57 | [13.04, 20.31] | 0.00 | 0.00 | 0.00 | 165.40 |
| lobo/lcbench | Premature-stop rate | 2.50 | 35 | 3500 | 30.66 | [26.23, 35.00] | 0.00 | 0.00 | 0.20 | 165.40 |
| lobo/lcbench | Premature-stop rate | 3.75 | 35 | 3500 | 30.25 | [25.17, 35.50] | 0.00 | 0.00 | 0.10 | 165.40 |
| lobo/own_v2 | Capped validation regret | 0.25 | 4 | 144 | 22.43 | [19.95, 24.48] | 0.00 | 0.00 | 0.00 | 0.69 |
| lobo/own_v2 | Capped validation regret | 0.50 | 4 | 144 | 19.64 | [18.58, 20.69] | 0.00 | 0.00 | 0.00 | 7.07 |
| lobo/own_v2 | Capped validation regret | 0.75 | 4 | 144 | 14.70 | [14.08, 15.21] | 0.00 | 0.53 | 0.00 | 7.07 |
| lobo/own_v2 | Premature-stop rate | 1.25 | 4 | 144 | 18.91 | [16.72, 21.04] | 0.00 | 0.00 | 0.00 | 0.69 |
| lobo/own_v2 | Premature-stop rate | 2.50 | 4 | 144 | 23.73 | [21.32, 26.15] | 0.00 | 0.00 | 0.00 | 0.69 |
| lobo/own_v2 | Premature-stop rate | 3.75 | 4 | 144 | 19.98 | [17.95, 22.01] | 0.00 | 0.00 | 0.00 | 0.69 |
| lobo/pd1 | Capped validation regret | 0.25 | 14 | 1398 | 16.82 | [-0.98, 32.51] | 1.63 | 240.70 | 0.33 | 41325.17 |
| lobo/pd1 | Capped validation regret | 0.50 | 14 | 1398 | 11.32 | [-6.59, 27.49] | 4.73 | 271.61 | 0.47 | 41325.17 |
| lobo/pd1 | Capped validation regret | 0.75 | 14 | 1398 | -0.59 | [-16.31, 14.51] | 11.81 | 41325.17 | 0.89 | 41325.17 |
| lobo/pd1 | Premature-stop rate | 1.25 | 14 | 1398 | 17.40 | [2.07, 30.86] | 0.32 | 240.70 | 0.29 | 709.89 |
| lobo/pd1 | Premature-stop rate | 2.50 | 14 | 1398 | 22.65 | [6.86, 36.70] | 0.58 | 240.70 | 0.50 | 41325.17 |
| lobo/pd1 | Premature-stop rate | 3.75 | 14 | 1398 | 18.55 | [0.54, 34.49] | 2.45 | 268.08 | 0.47 | 41325.17 |
| pooled | Capped validation regret | 0.25 | 54 | 5242 | 21.28 | [12.78, 28.34] | 0.04 | 266.79 | 0.33 | 41325.17 |
| pooled | Capped validation regret | 0.50 | 54 | 5242 | 18.07 | [11.22, 24.04] | 0.38 | 266.79 | 0.63 | 42730.53 |
| pooled | Capped validation regret | 0.75 | 54 | 5242 | 13.01 | [6.43, 18.75] | 1.39 | 280.89 | 1.22 | 42730.53 |
| pooled | Premature-stop rate | 1.25 | 54 | 5242 | 20.21 | [11.77, 27.21] | 0.00 | 240.70 | 0.17 | 709.89 |
| pooled | Premature-stop rate | 2.50 | 54 | 5242 | 22.62 | [14.10, 29.72] | 0.02 | 266.79 | 0.33 | 41325.17 |
| pooled | Premature-stop rate | 3.75 | 54 | 5242 | 23.36 | [15.15, 30.08] | 0.10 | 244.96 | 0.60 | 41325.17 |
