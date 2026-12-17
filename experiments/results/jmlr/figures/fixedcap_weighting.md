# Source weighting at fixed caps on held-out LCBench

Calibration gives equal weight to source curves, source workload means, or source release means. Within each workload or release, evaluable curves are weighted equally. Both grids use the archived candidate order, selection rule, and full-budget fallback. The target curves and their weights stay the same. Savings and realized target risk are in percent. The savings gap is expanded-grid minus matched-count in percentage points, calculated before rounding.

| Source weighting | Risk | Source cap (%) | Matched saved (%) | Matched risk (%) | Expanded saved (%) | Expanded risk (%) | Savings gap (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Equal per curve | Capped validation regret | 0.25 | 0.00 | 0.000 | 30.66 | 0.092 | 30.66 |
| Equal per curve | Capped validation regret | 0.50 | 3.65 | 0.000 | 40.42 | 0.218 | 36.76 |
| Equal per curve | Capped validation regret | 0.75 | 7.00 | 0.000 | 48.01 | 0.422 | 41.02 |
| Equal per curve | Premature-stop rate | 1.25 | 0.00 | 0.000 | 16.57 | 0.114 | 16.57 |
| Equal per curve | Premature-stop rate | 2.50 | 0.00 | 0.000 | 30.66 | 0.571 | 30.66 |
| Equal per curve | Premature-stop rate | 3.75 | 0.00 | 0.000 | 30.25 | 1.114 | 30.25 |
| Equal per workload | Capped validation regret | 0.25 | 2.74 | 0.000 | 34.86 | 0.138 | 32.12 |
| Equal per workload | Capped validation regret | 0.50 | 11.30 | 0.005 | 41.45 | 0.250 | 30.15 |
| Equal per workload | Capped validation regret | 0.75 | 17.71 | 0.021 | 46.63 | 0.366 | 28.92 |
| Equal per workload | Premature-stop rate | 1.25 | 0.00 | 0.000 | 26.00 | 0.486 | 26.00 |
| Equal per workload | Premature-stop rate | 2.50 | 0.00 | 0.000 | 30.25 | 1.114 | 30.25 |
| Equal per workload | Premature-stop rate | 3.75 | 3.65 | 0.000 | 34.86 | 1.200 | 31.20 |
| Equal per release | Capped validation regret | 0.25 | 0.00 | 0.000 | 22.90 | 0.037 | 22.90 |
| Equal per release | Capped validation regret | 0.50 | 0.00 | 0.000 | 34.86 | 0.138 | 34.86 |
| Equal per release | Capped validation regret | 0.75 | 0.00 | 0.000 | 36.16 | 0.184 | 36.16 |
| Equal per release | Premature-stop rate | 1.25 | 0.00 | 0.000 | 0.00 | 0.000 | 0.00 |
| Equal per release | Premature-stop rate | 2.50 | 0.00 | 0.000 | 22.90 | 0.200 | 22.90 |
| Equal per release | Premature-stop rate | 3.75 | 0.00 | 0.000 | 30.66 | 0.571 | 30.66 |
