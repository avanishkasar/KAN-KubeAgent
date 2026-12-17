# Fixed-deadline grid density on held-out LCBench

The original grid has 12 deadlines. The dense grid tests every 1% of the budget from 1% to 100%. Stops use the integer ceiling of the budget fraction times the run horizon and the common failure override. Both grids use the same curve weights, source-risk selection, and full-budget fallback. The original grid reproduces the archived source-cap sweep.

| Risk | Source cap (%) | Original deadline (%) | Original saved (%) | Original risk (%) | Dense deadline (%) | Dense saved (%) | Dense risk (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Capped validation regret | 0.25 | fallback | 0.00 | 0.000 | 94 | 6.00 | 0.009 |
| Capped validation regret | 0.50 | fallback | 0.00 | 0.000 | 91 | 8.00 | 0.017 |
| Capped validation regret | 0.75 | 90 | 10.00 | 0.032 | 86 | 14.00 | 0.071 |
| Premature-stop rate | 1.25 | fallback | 0.00 | 0.000 | 97 | 2.00 | 0.000 |
| Premature-stop rate | 2.50 | fallback | 0.00 | 0.000 | 96 | 4.00 | 0.000 |
| Premature-stop rate | 3.75 | fallback | 0.00 | 0.000 | 94 | 6.00 | 0.000 |
