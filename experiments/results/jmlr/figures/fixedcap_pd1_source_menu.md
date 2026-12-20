# Source-only matched-count patience

The archive-wide menu has 47 counts. The source-only menu has 17 for PD1 and 47 for LCBench. Both calibrate on the same source curves, maximizing mean per-run savings subject to the source risk cap. The replay uses full-budget fallback.

## PD1 across all 42 source caps

Cap exceedances use unrounded risk across 1,398 retained runs. The subset uses the same choices on 800 test-covered runs at six caps.

| Policy | Capped-regret exceedances /21 | Premature-stop exceedances /21 | Test-covered exceedances /6 |
|---|---:|---:|---:|
| Matched-count (archive-wide) | 20 | 19 | 0 |
| Matched-count (source-only) | 19 | 16 | 0 |
| Fraction-only | 5 | 17 | 5 |
| Expanded-grid | 5 | 17 | 5 |

Savings wins, losses, and ties are relative to each fractional policy across all 42 caps. Differences within 1e-10 percentage points count as ties.

| Matched-count menu | Comparator | Total-step wins / losses / ties | Mean per-run wins / losses / ties |
|---|---|---:|---:|
| Matched-count (archive-wide) | Fraction-only | 39 / 3 / 0 | 7 / 35 / 0 |
| Matched-count (archive-wide) | Expanded-grid | 39 / 3 / 0 | 7 / 35 / 0 |
| Matched-count (source-only) | Fraction-only | 36 / 3 / 3 | 2 / 37 / 3 |
| Matched-count (source-only) | Expanded-grid | 36 / 3 / 3 | 2 / 37 / 3 |

| Held-out benchmark | Changed capped-regret settings /21 | Changed premature-stop settings /21 |
|---|---:|---:|
| pd1 | 14 | 12 |
| lcbench | 0 | 0 |

## PD1 at six displayed caps

Mean per-run step savings weight runs equally. Total-step savings weight runs by terminal steps. Positive test-accuracy drops indicate worse accuracy at the retained checkpoint.

| Risk | Cap (%) | Policy | Mean per-run saved (%) | Total steps saved (%) | Retained risk (%) | Test-covered risk (%) | Mean test-accuracy drop (pp) |
|---|---:|---|---:|---:|---:|---:|---:|
| Capped validation regret | 0.25 | Matched-count (archive-wide) | 16.59 | 40.11 | 0.742 | 0.005 | 0.005 |
| Capped validation regret | 0.25 | Expanded-grid | 33.41 | 28.39 | 0.244 | 0.295 | 0.334 |
| Capped validation regret | 0.25 | Fraction-only | 33.41 | 28.39 | 0.244 | 0.295 | 0.334 |
| Capped validation regret | 0.25 | Matched-count (source-only) | 15.56 | 39.33 | 0.696 | 0.005 | 0.005 |
| Capped validation regret | 0.50 | Matched-count (archive-wide) | 27.33 | 48.27 | 1.117 | 0.030 | 0.019 |
| Capped validation regret | 0.50 | Expanded-grid | 38.66 | 32.58 | 0.385 | 0.506 | 0.444 |
| Capped validation regret | 0.50 | Fraction-only | 38.66 | 32.58 | 0.385 | 0.506 | 0.444 |
| Capped validation regret | 0.50 | Matched-count (source-only) | 26.25 | 42.28 | 0.625 | 0.026 | 0.017 |
| Capped validation regret | 0.75 | Matched-count (archive-wide) | 43.22 | 59.21 | 1.597 | 0.365 | 0.308 |
| Capped validation regret | 0.75 | Expanded-grid | 42.63 | 37.81 | 0.512 | 0.657 | 0.561 |
| Capped validation regret | 0.75 | Fraction-only | 42.63 | 37.81 | 0.512 | 0.657 | 0.561 |
| Capped validation regret | 0.75 | Matched-count (source-only) | 43.22 | 59.21 | 1.597 | 0.365 | 0.308 |
| Premature-stop rate | 1.25 | Matched-count (archive-wide) | 10.89 | 32.21 | 4.578 | 0.000 | 0.000 |
| Premature-stop rate | 1.25 | Expanded-grid | 28.29 | 24.60 | 1.574 | 2.375 | 0.221 |
| Premature-stop rate | 1.25 | Fraction-only | 28.29 | 24.60 | 1.574 | 2.375 | 0.221 |
| Premature-stop rate | 1.25 | Matched-count (source-only) | 10.89 | 32.21 | 4.578 | 0.000 | 0.000 |
| Premature-stop rate | 2.50 | Matched-count (archive-wide) | 14.44 | 35.37 | 6.724 | 0.125 | 0.005 |
| Premature-stop rate | 2.50 | Expanded-grid | 37.09 | 33.50 | 3.934 | 5.875 | 0.350 |
| Premature-stop rate | 2.50 | Fraction-only | 37.09 | 33.50 | 3.934 | 5.875 | 0.350 |
| Premature-stop rate | 2.50 | Matched-count (source-only) | 15.56 | 39.33 | 9.013 | 0.125 | 0.005 |
| Premature-stop rate | 3.75 | Matched-count (archive-wide) | 20.11 | 42.59 | 10.658 | 0.250 | 0.009 |
| Premature-stop rate | 3.75 | Expanded-grid | 38.66 | 32.58 | 4.363 | 6.875 | 0.444 |
| Premature-stop rate | 3.75 | Fraction-only | 38.66 | 32.58 | 4.363 | 6.875 | 0.444 |
| Premature-stop rate | 3.75 | Matched-count (source-only) | 19.30 | 39.01 | 8.083 | 0.250 | 0.011 |

## LCBench at six displayed caps

| Risk | Cap (%) | Policy | Mean epochs saved per run (%) | Realized risk (%) |
|---|---:|---|---:|---:|
| Capped validation regret | 0.25 | Matched-count (archive-wide) | 0.00 | 0.000 |
| Capped validation regret | 0.25 | Expanded-grid | 30.66 | 0.092 |
| Capped validation regret | 0.25 | Fraction-only | 30.66 | 0.092 |
| Capped validation regret | 0.25 | Matched-count (source-only) | 0.00 | 0.000 |
| Capped validation regret | 0.50 | Matched-count (archive-wide) | 3.65 | 0.000 |
| Capped validation regret | 0.50 | Expanded-grid | 40.42 | 0.218 |
| Capped validation regret | 0.50 | Fraction-only | 40.42 | 0.218 |
| Capped validation regret | 0.50 | Matched-count (source-only) | 3.65 | 0.000 |
| Capped validation regret | 0.75 | Matched-count (archive-wide) | 7.00 | 0.000 |
| Capped validation regret | 0.75 | Expanded-grid | 48.01 | 0.422 |
| Capped validation regret | 0.75 | Fraction-only | 48.01 | 0.422 |
| Capped validation regret | 0.75 | Matched-count (source-only) | 7.00 | 0.000 |
| Premature-stop rate | 1.25 | Matched-count (archive-wide) | 0.00 | 0.000 |
| Premature-stop rate | 1.25 | Expanded-grid | 16.57 | 0.114 |
| Premature-stop rate | 1.25 | Fraction-only | 16.57 | 0.114 |
| Premature-stop rate | 1.25 | Matched-count (source-only) | 0.00 | 0.000 |
| Premature-stop rate | 2.50 | Matched-count (archive-wide) | 0.00 | 0.000 |
| Premature-stop rate | 2.50 | Expanded-grid | 30.66 | 0.571 |
| Premature-stop rate | 2.50 | Fraction-only | 30.66 | 0.571 |
| Premature-stop rate | 2.50 | Matched-count (source-only) | 0.00 | 0.000 |
| Premature-stop rate | 3.75 | Matched-count (archive-wide) | 0.00 | 0.000 |
| Premature-stop rate | 3.75 | Expanded-grid | 30.25 | 1.114 |
| Premature-stop rate | 3.75 | Fraction-only | 30.25 | 1.114 |
| Premature-stop rate | 3.75 | Matched-count (source-only) | 0.00 | 0.000 |
