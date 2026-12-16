# Paired patience-grid comparisons at fixed source caps

Left archive: `phase2c_paired_abs.json`. Right archive: `phase2c_paired_both.json`.
Savings differences are right minus left in percentage points. Point estimates weight workloads by their evaluable curve counts. Pointwise 95% percentile intervals use 5,000 paired workload resamples with replacement (seed 0), conditional on source-selected policies with full-budget fallback. Regret tails use finite per-curve uncapped validation regret in percent.

| Panel | Calibration risk | Source cap (%) | Workloads | Curves | Savings difference (pp) | 95% CI (pp) | Left P90 (%) | Left max (%) | Right P90 (%) | Right max (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| lobo/lcbench | Capped validation regret | 0.25 | 35 | 3500 | 30.66 | [26.23, 35.00] | 0.00 | 0.00 | 0.20 | 165.40 |
| lobo/lcbench | Capped validation regret | 0.50 | 35 | 3500 | 40.42 | [35.65, 45.17] | 0.00 | 0.00 | 0.50 | 165.40 |
| lobo/lcbench | Capped validation regret | 0.75 | 35 | 3500 | 48.01 | [43.20, 52.71] | 0.00 | 0.00 | 0.92 | 165.40 |
| lobo/lcbench | Premature-stop rate | 1.25 | 35 | 3500 | 16.57 | [13.04, 20.31] | 0.00 | 0.00 | 0.00 | 165.40 |
| lobo/lcbench | Premature-stop rate | 2.50 | 35 | 3500 | 30.66 | [26.23, 35.00] | 0.00 | 0.00 | 0.20 | 165.40 |
| lobo/lcbench | Premature-stop rate | 3.75 | 35 | 3500 | 30.25 | [25.17, 35.50] | 0.00 | 0.00 | 0.10 | 165.40 |
| lobo/own_v2 | Capped validation regret | 0.25 | 4 | 144 | 23.73 | [21.32, 26.15] | 0.00 | 0.00 | 0.00 | 0.69 |
| lobo/own_v2 | Capped validation regret | 0.50 | 4 | 144 | 14.86 | [13.99, 15.80] | 0.00 | 0.00 | 0.00 | 7.07 |
| lobo/own_v2 | Capped validation regret | 0.75 | 4 | 144 | 14.70 | [14.08, 15.21] | 0.00 | 0.53 | 0.00 | 7.07 |
| lobo/own_v2 | Premature-stop rate | 1.25 | 4 | 144 | 18.91 | [16.72, 21.04] | 0.00 | 0.00 | 0.00 | 0.69 |
| lobo/own_v2 | Premature-stop rate | 2.50 | 4 | 144 | 23.73 | [21.32, 26.15] | 0.00 | 0.00 | 0.00 | 0.69 |
| lobo/own_v2 | Premature-stop rate | 3.75 | 4 | 144 | 26.63 | [24.13, 29.13] | 0.00 | 0.00 | 0.00 | 0.69 |
| lobo/pd1 | Capped validation regret | 0.25 | 14 | 1398 | 33.41 | [26.54, 40.55] | 0.00 | 0.00 | 0.33 | 41325.17 |
| lobo/pd1 | Capped validation regret | 0.50 | 14 | 1398 | 12.40 | [-2.43, 26.08] | 1.09 | 271.61 | 0.47 | 41325.17 |
| lobo/pd1 | Capped validation regret | 0.75 | 14 | 1398 | -0.59 | [-16.31, 14.51] | 11.81 | 41325.17 | 0.89 | 41325.17 |
| lobo/pd1 | Premature-stop rate | 1.25 | 14 | 1398 | 28.29 | [22.05, 34.89] | 0.00 | 0.00 | 0.29 | 709.89 |
| lobo/pd1 | Premature-stop rate | 2.50 | 14 | 1398 | 37.09 | [30.41, 44.02] | 0.00 | 0.00 | 0.50 | 41325.17 |
| lobo/pd1 | Premature-stop rate | 3.75 | 14 | 1398 | 38.66 | [31.59, 46.07] | 0.00 | 0.00 | 0.47 | 41325.17 |
| pooled | Capped validation regret | 0.25 | 54 | 5242 | 27.33 | [19.19, 34.33] | 0.00 | 240.70 | 0.33 | 41325.17 |
| pooled | Capped validation regret | 0.50 | 54 | 5242 | 21.20 | [14.55, 27.18] | 0.16 | 266.79 | 0.63 | 42730.53 |
| pooled | Capped validation regret | 0.75 | 54 | 5242 | 12.95 | [6.32, 18.71] | 1.38 | 280.89 | 1.22 | 42730.53 |
| pooled | Premature-stop rate | 1.25 | 54 | 5242 | 22.18 | [14.47, 28.43] | 0.00 | 240.70 | 0.17 | 709.89 |
| pooled | Premature-stop rate | 2.50 | 54 | 5242 | 27.23 | [18.57, 34.48] | 0.00 | 266.79 | 0.33 | 41325.17 |
| pooled | Premature-stop rate | 3.75 | 54 | 5242 | 31.70 | [22.80, 39.21] | 0.01 | 240.70 | 0.60 | 41325.17 |
