# Within-trace thinning replay

**Cadence alone does not explain the LCBench savings ordering.** The replay is exploratory. The planned training horizons remain fixed.

Stride 1 reproduced all archived full-source selections, per-run savings, and primary risks exactly on both targets across all 42 caps for each primary policy. Calibration uses the best retained source evaluation as its risk reference. The same settings are scored on the held-out curves against the original dense minimum and the observable thinned minimum. Savings use original epoch indices on LCBench and original optimizer steps on PD1. Both matched-count menus use their stride-1 candidate lists throughout.

## (i) Caps exceeded out of 21

Each cell gives dense / observable exceedances. Risks are averaged equally over offsets before comparison with the source cap. Comparisons use unrounded values.

| Target | Stride | Risk | Matched-count (archive-wide) | Matched-count (source-only) | Fraction-only | Expanded-grid |
|---|---:|---|---:|---:|---:|---:|
| LCBench | 1 | Capped validation regret | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| LCBench | 1 | Premature-stop rate | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| PD1 | 1 | Capped validation regret | 20 / 20 | 19 / 19 | 5 / 5 | 5 / 5 |
| PD1 | 1 | Premature-stop rate | 19 / 19 | 16 / 16 | 17 / 17 | 17 / 17 |
| LCBench | 2 | Capped validation regret | 4 / 0 | 4 / 0 | 5 / 0 | 5 / 0 |
| LCBench | 2 | Premature-stop rate | 9 / 0 | 9 / 0 | 11 / 0 | 11 / 0 |
| PD1 | 2 | Capped validation regret | 21 / 20 | 21 / 20 | 21 / 4 | 21 / 4 |
| PD1 | 2 | Premature-stop rate | 21 / 20 | 21 / 20 | 21 / 9 | 21 / 9 |
| LCBench | 4 | Capped validation regret | 7 / 0 | 7 / 0 | 9 / 0 | 9 / 0 |
| LCBench | 4 | Premature-stop rate | 17 / 0 | 17 / 0 | 21 / 0 | 21 / 0 |
| PD1 | 4 | Capped validation regret | 21 / 19 | 21 / 20 | 21 / 1 | 21 / 3 |
| PD1 | 4 | Premature-stop rate | 21 / 20 | 21 / 21 | 21 / 8 | 21 / 8 |

## (ii) Mean per-run savings at the six displayed caps

Each cell is the percentage of original logged epochs or optimizer steps saved per run, averaged equally over offsets.

### Per-run savings (%)

| Target | Stride | Risk | Cap (%) | Matched-count (archive-wide) | Matched-count (source-only) | Fraction-only | Expanded-grid |
|---|---:|---|---:|---:|---:|---:|---:|
| LCBench | 1 | Capped validation regret | 0.25 | 0.00 | 0.00 | 30.66 | 30.66 |
| LCBench | 1 | Capped validation regret | 0.50 | 3.65 | 3.65 | 40.42 | 40.42 |
| LCBench | 1 | Capped validation regret | 0.75 | 7.00 | 7.00 | 48.01 | 48.01 |
| LCBench | 1 | Premature-stop rate | 1.25 | 0.00 | 0.00 | 16.57 | 16.57 |
| LCBench | 1 | Premature-stop rate | 2.50 | 0.00 | 0.00 | 30.66 | 30.66 |
| LCBench | 1 | Premature-stop rate | 3.75 | 0.00 | 0.00 | 30.25 | 30.25 |
| PD1 | 1 | Capped validation regret | 0.25 | 16.59 | 15.56 | 33.41 | 33.41 |
| PD1 | 1 | Capped validation regret | 0.50 | 27.33 | 26.25 | 38.66 | 38.66 |
| PD1 | 1 | Capped validation regret | 0.75 | 43.22 | 43.22 | 42.63 | 42.63 |
| PD1 | 1 | Premature-stop rate | 1.25 | 10.89 | 10.89 | 28.29 | 28.29 |
| PD1 | 1 | Premature-stop rate | 2.50 | 14.44 | 15.56 | 37.09 | 37.09 |
| PD1 | 1 | Premature-stop rate | 3.75 | 20.11 | 19.30 | 38.66 | 38.66 |
| LCBench | 2 | Capped validation regret | 0.25 | 0.00 | 0.00 | 27.67 | 27.67 |
| LCBench | 2 | Capped validation regret | 0.50 | 1.00 | 1.00 | 34.91 | 34.91 |
| LCBench | 2 | Capped validation regret | 0.75 | 5.83 | 5.83 | 44.01 | 44.01 |
| LCBench | 2 | Premature-stop rate | 1.25 | 0.00 | 0.00 | 15.00 | 15.00 |
| LCBench | 2 | Premature-stop rate | 2.50 | 0.00 | 0.00 | 27.67 | 27.67 |
| LCBench | 2 | Premature-stop rate | 3.75 | 0.10 | 0.10 | 28.73 | 28.73 |
| PD1 | 2 | Capped validation regret | 0.25 | 13.03 | 14.45 | 32.20 | 32.20 |
| PD1 | 2 | Capped validation regret | 0.50 | 25.66 | 25.34 | 38.50 | 38.50 |
| PD1 | 2 | Capped validation regret | 0.75 | 40.91 | 40.91 | 40.51 | 40.51 |
| PD1 | 2 | Premature-stop rate | 1.25 | 8.20 | 9.29 | 24.65 | 24.65 |
| PD1 | 2 | Premature-stop rate | 2.50 | 13.47 | 13.46 | 33.97 | 33.97 |
| PD1 | 2 | Premature-stop rate | 3.75 | 17.23 | 17.23 | 36.23 | 36.23 |
| LCBench | 4 | Capped validation regret | 0.25 | 0.00 | 0.00 | 26.33 | 26.33 |
| LCBench | 4 | Capped validation regret | 0.50 | 0.00 | 0.00 | 31.21 | 31.21 |
| LCBench | 4 | Capped validation regret | 0.75 | 1.96 | 1.96 | 37.53 | 37.53 |
| LCBench | 4 | Premature-stop rate | 1.25 | 0.00 | 0.00 | 17.97 | 17.97 |
| LCBench | 4 | Premature-stop rate | 2.50 | 0.00 | 0.00 | 26.33 | 26.33 |
| LCBench | 4 | Premature-stop rate | 3.75 | 0.00 | 0.00 | 27.48 | 27.48 |
| PD1 | 4 | Capped validation regret | 0.25 | 10.79 | 10.79 | 28.03 | 28.03 |
| PD1 | 4 | Capped validation regret | 0.50 | 23.23 | 21.78 | 35.52 | 35.52 |
| PD1 | 4 | Capped validation regret | 0.75 | 39.29 | 38.15 | 43.85 | 43.85 |
| PD1 | 4 | Premature-stop rate | 1.25 | 9.00 | 10.45 | 20.13 | 20.13 |
| PD1 | 4 | Premature-stop rate | 2.50 | 10.58 | 11.02 | 28.03 | 28.03 |
| PD1 | 4 | Premature-stop rate | 3.75 | 15.71 | 15.03 | 32.99 | 32.99 |

### PD1 total-step savings (%)

| Target | Stride | Risk | Cap (%) | Matched-count (archive-wide) | Matched-count (source-only) | Fraction-only | Expanded-grid |
|---|---:|---|---:|---:|---:|---:|---:|
| PD1 | 1 | Capped validation regret | 0.25 | 40.11 | 39.33 | 28.39 | 28.39 |
| PD1 | 1 | Capped validation regret | 0.50 | 48.27 | 42.28 | 32.58 | 32.58 |
| PD1 | 1 | Capped validation regret | 0.75 | 59.21 | 59.21 | 37.81 | 37.81 |
| PD1 | 1 | Premature-stop rate | 1.25 | 32.21 | 32.21 | 24.60 | 24.60 |
| PD1 | 1 | Premature-stop rate | 2.50 | 35.37 | 39.33 | 33.50 | 33.50 |
| PD1 | 1 | Premature-stop rate | 3.75 | 42.59 | 39.01 | 32.58 | 32.58 |
| PD1 | 2 | Capped validation regret | 0.25 | 31.66 | 37.04 | 27.61 | 27.61 |
| PD1 | 2 | Capped validation regret | 0.50 | 44.59 | 42.98 | 33.01 | 33.01 |
| PD1 | 2 | Capped validation regret | 0.75 | 58.52 | 58.52 | 36.53 | 36.53 |
| PD1 | 2 | Premature-stop rate | 1.25 | 25.43 | 28.80 | 20.72 | 20.72 |
| PD1 | 2 | Premature-stop rate | 2.50 | 33.33 | 34.76 | 29.49 | 29.49 |
| PD1 | 2 | Premature-stop rate | 3.75 | 36.20 | 36.20 | 31.95 | 31.95 |
| PD1 | 4 | Capped validation regret | 0.25 | 28.91 | 28.91 | 25.54 | 25.54 |
| PD1 | 4 | Capped validation regret | 0.50 | 44.64 | 40.90 | 32.88 | 32.88 |
| PD1 | 4 | Capped validation regret | 0.75 | 57.97 | 57.53 | 41.77 | 41.77 |
| PD1 | 4 | Premature-stop rate | 1.25 | 28.25 | 32.22 | 18.72 | 18.72 |
| PD1 | 4 | Premature-stop rate | 2.50 | 29.43 | 31.06 | 25.54 | 25.54 |
| PD1 | 4 | Premature-stop rate | 3.75 | 36.60 | 35.87 | 30.55 | 30.55 |

## (iii) Settings changed from stride 1 out of 21

Changes compare each selected setting or full-budget fallback with its stride-1 counterpart at the same cap. Cells give the mean count across offsets, followed by the counts in offset order.

| Target | Stride | Risk | Matched-count (archive-wide) | Matched-count (source-only) | Fraction-only | Expanded-grid |
|---|---:|---|---:|---:|---:|---:|
| LCBench | 1 | Capped validation regret | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| LCBench | 1 | Premature-stop rate | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| PD1 | 1 | Capped validation regret | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| PD1 | 1 | Premature-stop rate | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| LCBench | 2 | Capped validation regret | 20.5 (21, 20) | 20.5 (21, 20) | 10.5 (7, 14) | 10.5 (7, 14) |
| LCBench | 2 | Premature-stop rate | 21 (21, 21) | 21 (21, 21) | 7 (4, 10) | 7 (4, 10) |
| PD1 | 2 | Capped validation regret | 21 (21, 21) | 21 (21, 21) | 7 (5, 9) | 7 (5, 9) |
| PD1 | 2 | Premature-stop rate | 21 (21, 21) | 21 (21, 21) | 9 (5, 13) | 9 (5, 13) |
| LCBench | 4 | Capped validation regret | 21 (21, 21, 21, 21) | 21 (21, 21, 21, 21) | 15 (15, 13, 15, 17) | 15 (15, 13, 15, 17) |
| LCBench | 4 | Premature-stop rate | 21 (21, 21, 21, 21) | 21 (21, 21, 21, 21) | 9.75 (8, 8, 14, 9) | 9.75 (8, 8, 14, 9) |
| PD1 | 4 | Capped validation regret | 21 (21, 21, 21, 21) | 21 (21, 21, 21, 21) | 12 (14, 12, 9, 13) | 12.25 (14, 12, 10, 13) |
| PD1 | 4 | Premature-stop rate | 21 (21, 21, 21, 21) | 21 (21, 21, 21, 21) | 15.25 (13, 18, 13, 17) | 15.25 (13, 18, 13, 17) |

## Interpretation rule

The savings gap is the fractional policy's mean per-run savings minus archive-wide matched-count savings, in percentage points. A negative gap at either thinned stride reverses the stride-1 ordering. At stride 4, a gap below half the stride-1 gap meets the second part of the rule.

| Policy | Risk | Cap (%) | Stride 1 gap | Stride 2 gap | Stride 4 gap | Flip | Shrinks by >50% |
|---|---|---:|---:|---:|---:|---|---|
| Fraction-only | Capped validation regret | 0.25 | 30.66 | 27.67 | 26.33 | No | No |
| Fraction-only | Capped validation regret | 0.50 | 36.76 | 33.91 | 31.21 | No | No |
| Fraction-only | Capped validation regret | 0.75 | 41.02 | 38.18 | 35.57 | No | No |
| Fraction-only | Premature-stop rate | 1.25 | 16.57 | 15.00 | 17.97 | No | No |
| Fraction-only | Premature-stop rate | 2.50 | 30.66 | 27.67 | 26.33 | No | No |
| Fraction-only | Premature-stop rate | 3.75 | 30.25 | 28.63 | 27.48 | No | No |
| Expanded-grid | Capped validation regret | 0.25 | 30.66 | 27.67 | 26.33 | No | No |
| Expanded-grid | Capped validation regret | 0.50 | 36.76 | 33.91 | 31.21 | No | No |
| Expanded-grid | Capped validation regret | 0.75 | 41.02 | 38.18 | 35.57 | No | No |
| Expanded-grid | Premature-stop rate | 1.25 | 16.57 | 15.00 | 17.97 | No | No |
| Expanded-grid | Premature-stop rate | 2.50 | 30.66 | 27.67 | 26.33 | No | No |
| Expanded-grid | Premature-stop rate | 3.75 | 30.25 | 28.63 | 27.48 | No | No |

Cadence alone does not explain the LCBench savings ordering.
