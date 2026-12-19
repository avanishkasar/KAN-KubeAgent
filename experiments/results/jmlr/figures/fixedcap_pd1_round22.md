# Held-out PD1 full source-cap sweep

We replay archived full-budget-fallback choices on all 1,398 retained runs. We check per-run savings and realized risks against the archived operating points before rounding. Total-step savings divide avoided optimizer steps by total terminal steps.

| Risk | Cap (%) | Matched per run (%) | Matched total steps (%) | Matched risk (%) | Expanded per run (%) | Expanded total steps (%) | Expanded risk (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Capped validation regret | 0.00 | 3.63 | 14.76 | 0.027 | 0.00 | 0.00 | 0.000 |
| Capped validation regret | 0.05 | 9.49 | 29.63 | 0.201 | 15.84 | 10.93 | 0.049 |
| Capped validation regret | 0.10 | 10.89 | 32.21 | 0.297 | 24.87 | 19.89 | 0.103 |
| Capped validation regret | 0.15 | 9.33 | 24.99 | 0.118 | 28.29 | 24.60 | 0.165 |
| Capped validation regret | 0.20 | 14.44 | 35.37 | 0.431 | 33.41 | 28.39 | 0.244 |
| Capped validation regret | 0.25 | 16.59 | 40.11 | 0.742 | 33.41 | 28.39 | 0.244 |
| Capped validation regret | 0.30 | 17.05 | 34.52 | 0.331 | 37.09 | 33.50 | 0.329 |
| Capped validation regret | 0.35 | 20.11 | 42.59 | 0.873 | 38.66 | 32.58 | 0.385 |
| Capped validation regret | 0.40 | 22.73 | 41.78 | 0.715 | 38.66 | 32.58 | 0.385 |
| Capped validation regret | 0.45 | 25.10 | 46.33 | 1.025 | 38.66 | 32.58 | 0.385 |
| Capped validation regret | 0.50 | 27.33 | 48.27 | 1.117 | 38.66 | 32.58 | 0.385 |
| Capped validation regret | 0.55 | 30.56 | 48.64 | 1.003 | 42.63 | 37.81 | 0.512 |
| Capped validation regret | 0.60 | 33.91 | 53.96 | 1.351 | 42.63 | 37.81 | 0.512 |
| Capped validation regret | 0.65 | 37.07 | 54.11 | 1.302 | 42.63 | 37.81 | 0.512 |
| Capped validation regret | 0.70 | 40.90 | 57.30 | 1.477 | 42.63 | 37.81 | 0.512 |
| Capped validation regret | 0.75 | 43.22 | 59.21 | 1.597 | 42.63 | 37.81 | 0.512 |
| Capped validation regret | 0.80 | 45.83 | 61.18 | 1.731 | 48.31 | 43.43 | 0.722 |
| Capped validation regret | 0.85 | 48.61 | 63.06 | 1.865 | 48.31 | 43.43 | 0.722 |
| Capped validation regret | 0.90 | 47.77 | 65.01 | 2.017 | 48.31 | 43.43 | 0.722 |
| Capped validation regret | 0.95 | 54.33 | 65.35 | 2.137 | 48.31 | 43.43 | 0.722 |
| Capped validation regret | 1.00 | 50.37 | 66.78 | 2.154 | 48.31 | 43.43 | 0.722 |
| Premature-stop rate | 0.00 | 3.63 | 14.76 | 0.215 | 0.00 | 0.00 | 0.000 |
| Premature-stop rate | 0.25 | 6.44 | 24.56 | 1.502 | 0.00 | 0.00 | 0.000 |
| Premature-stop rate | 0.50 | 10.20 | 32.28 | 5.365 | 18.11 | 13.20 | 0.644 |
| Premature-stop rate | 0.75 | 9.82 | 30.24 | 3.362 | 20.72 | 16.88 | 0.715 |
| Premature-stop rate | 1.00 | 7.22 | 22.94 | 0.572 | 28.29 | 24.60 | 1.574 |
| Premature-stop rate | 1.25 | 10.89 | 32.21 | 4.578 | 28.29 | 24.60 | 1.574 |
| Premature-stop rate | 1.50 | 12.45 | 36.45 | 7.511 | 28.29 | 24.60 | 1.574 |
| Premature-stop rate | 1.75 | 5.16 | 13.52 | 0.715 | 30.29 | 25.09 | 2.504 |
| Premature-stop rate | 2.00 | 11.87 | 30.75 | 3.076 | 33.41 | 28.39 | 2.790 |
| Premature-stop rate | 2.25 | 12.66 | 31.31 | 3.433 | 37.09 | 33.50 | 3.934 |
| Premature-stop rate | 2.50 | 14.44 | 35.37 | 6.724 | 37.09 | 33.50 | 3.934 |
| Premature-stop rate | 2.75 | 16.59 | 40.11 | 9.514 | 37.09 | 33.50 | 3.934 |
| Premature-stop rate | 3.00 | 16.59 | 40.11 | 9.514 | 37.09 | 33.50 | 3.934 |
| Premature-stop rate | 3.25 | 17.74 | 37.77 | 7.511 | 38.66 | 32.58 | 4.363 |
| Premature-stop rate | 3.50 | 20.11 | 42.59 | 10.658 | 38.66 | 32.58 | 4.363 |
| Premature-stop rate | 3.75 | 20.11 | 42.59 | 10.658 | 38.66 | 32.58 | 4.363 |
| Premature-stop rate | 4.00 | 21.55 | 43.54 | 11.087 | 38.66 | 32.58 | 4.363 |
| Premature-stop rate | 4.25 | 22.73 | 41.78 | 9.227 | 38.66 | 32.58 | 4.363 |
| Premature-stop rate | 4.50 | 23.63 | 42.52 | 9.585 | 38.66 | 32.58 | 4.363 |
| Premature-stop rate | 4.75 | 25.10 | 46.33 | 12.303 | 42.63 | 37.81 | 6.438 |
| Premature-stop rate | 5.00 | 26.21 | 47.34 | 12.589 | 42.63 | 37.81 | 6.438 |

## Displayed caps on the 800 test-covered runs

We apply the same choices to runs with complete finite test-accuracy trajectories. Cap exceedances use unrounded risks.

| Risk | Cap (%) | Matched risk (%) | Expanded risk (%) | Grids exceeding the cap |
|---|---:|---:|---:|---|
| Capped validation regret | 0.25 | 0.005 | 0.295 | Expanded-grid |
| Capped validation regret | 0.50 | 0.030 | 0.506 | Expanded-grid |
| Capped validation regret | 0.75 | 0.365 | 0.657 | None |
| Premature-stop rate | 1.25 | 0.000 | 2.375 | Expanded-grid |
| Premature-stop rate | 2.50 | 0.125 | 5.875 | Expanded-grid |
| Premature-stop rate | 3.75 | 0.250 | 6.875 | Expanded-grid |
