# PD1 dataset-cluster sensitivity for fixed-cap savings

Group 14 workloads into 9 datasets using the conversion audit. Use 5,000 paired draws with replacement (seed 0) and preserve curve weights within each draw. Dataset draws keep architecture and batch-size variants together. Percentile intervals are pointwise, condition on the archived source selections, and measure expanded minus matched.

| Risk | Source cap (%) | Workload interval (pp) | Dataset interval (pp) |
|---|---:|---:|---:|
| Capped validation regret | 0.25 | [-0.98, 32.51] | [-5.43, 37.21] |
| Capped validation regret | 0.50 | [-6.59, 27.49] | [-10.87, 32.20] |
| Capped validation regret | 0.75 | [-16.31, 14.51] | [-19.26, 18.64] |
| Premature-stop rate | 1.25 | [2.07, 30.86] | [-1.37, 34.64] |
| Premature-stop rate | 2.50 | [6.86, 36.70] | [3.09, 40.76] |
| Premature-stop rate | 3.75 | [0.54, 34.49] | [-4.25, 39.52] |
