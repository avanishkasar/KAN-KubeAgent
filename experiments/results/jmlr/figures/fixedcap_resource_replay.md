# Replayed resource savings for held-out LCBench and PD1

LCBench has 3,500 curves with complete usable epoch durations. Across curves, logged-time savings divide the sum of omitted epoch durations by the sum of full-run durations. Epoch savings weight runs equally. Timings come from the recorded traces and exclude deployment overhead.

| Risk | Source cap (%) | Matched epochs (%) | Expanded epochs (%) | Matched time (%) | Expanded time (%) |
|---|---:|---:|---:|---:|---:|
| Capped validation regret | 0.25 | 0.00 | 30.66 | 0.00 | 42.97 |
| Capped validation regret | 0.50 | 3.65 | 40.42 | 7.73 | 53.61 |
| Capped validation regret | 0.75 | 7.00 | 48.01 | 13.94 | 60.67 |
| Premature-stop rate | 1.25 | 0.00 | 16.57 | 0.00 | 28.36 |
| Premature-stop rate | 2.50 | 0.00 | 30.66 | 0.00 | 42.97 |
| Premature-stop rate | 3.75 | 0.00 | 30.25 | 0.00 | 45.61 |

PD1 compares the best total-step savings among 21 archived capped-regret operating points per grid. The total-step denominator sums terminal optimizer steps over runs. Selection at a realized ceiling uses PD1 outcomes retrospectively.

| Realized capped-regret ceiling (%) | Matched total steps (%) | Expanded total steps (%) |
|---:|---:|---:|
| 0.25 | 29.63 | 28.39 |
| 0.75 | 41.78 | 43.43 |
