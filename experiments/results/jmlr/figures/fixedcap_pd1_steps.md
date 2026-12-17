# Held-out PD1 savings per run and across all recorded optimizer steps

Per-run savings give every retained run equal weight. Total-step savings weight each run by its terminal optimizer step. Within each workload, the PD1 curves share a checkpoint schedule, so the total is recovered from the archived workload means, curve counts, and terminal steps. The per-run savings and realized risks agree with the archived release means before rounding.

| Risk | Cap (%) | Matched per run (%) | Matched total steps (%) | Matched risk (%) | Expanded per run (%) | Expanded total steps (%) | Expanded risk (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Capped validation regret | 0.25 | 16.59 | 40.11 | 0.742 | 33.41 | 28.39 | 0.244 |
| Capped validation regret | 0.50 | 27.33 | 48.27 | 1.117 | 38.66 | 32.58 | 0.385 |
| Capped validation regret | 0.75 | 43.22 | 59.21 | 1.597 | 42.63 | 37.81 | 0.512 |
| Premature-stop rate | 1.25 | 10.89 | 32.21 | 4.578 | 28.29 | 24.60 | 1.574 |
| Premature-stop rate | 2.50 | 14.44 | 35.37 | 6.724 | 37.09 | 33.50 | 3.934 |
| Premature-stop rate | 3.75 | 20.11 | 42.59 | 10.658 | 38.66 | 32.58 | 4.363 |
