# Fractional warm-up replay

**Budget-fraction patience does more than delay the first stop.** This replay is exploratory.

The 700 settings use counts 1–20, seven warm-up fractions and five minimum-improvement values. The patience counter tracks all logged evaluations from the first evaluation. Calibration uses the full source mixture, curve weighting and full-budget fallback.

The replay exactly reproduced the archived dense comparator selections, mean savings and realized risks at all 42 caps per target. Zero warm-up reproduced every plain-patience stop across all 100 count/delta settings on all 5,242 runs.

## Cap exceedances across the full sweeps

| Target | Policy | Capped regret /21 | Premature stops /21 |
|---|---|---:|---:|
| LCBench | Warm-up count | 0 | 0 |
| LCBench | Matched-count (archive-wide) | 0 | 0 |
| LCBench | Matched-count (source-only) | 0 | 0 |
| LCBench | Fraction-only | 0 | 0 |
| LCBench | Expanded-grid | 0 | 0 |
| PD1 | Warm-up count | 13 | 3 |
| PD1 | Matched-count (archive-wide) | 20 | 19 |
| PD1 | Matched-count (source-only) | 19 | 16 |
| PD1 | Fraction-only | 5 | 17 |
| PD1 | Expanded-grid | 5 | 17 |
| PD1 test-covered | Warm-up count | 1 | 0 |
| PD1 test-covered | Matched-count (archive-wide) | 1 | 0 |
| PD1 test-covered | Matched-count (source-only) | 0 | 0 |
| PD1 test-covered | Fraction-only | 16 | 19 |
| PD1 test-covered | Expanded-grid | 16 | 19 |

## Six displayed source caps

Risk and savings are percentages. Mean savings weight runs equally. PD1 total savings weight runs by their recorded terminal optimizer steps. PD1 subset rows use the same choices and the 800 runs with complete test accuracy, drawn from the 1,398 retained PD1 runs.

| Target | Risk | Cap (%) | Policy | Mean saved (%) | Realized risk (%) | Total steps saved (%) |
|---|---|---:|---|---:|---:|---:|
| LCBench | Capped validation regret | 0.25 | Warm-up count | 0.00 | 0.0000 | — |
| LCBench | Capped validation regret | 0.25 | Matched-count (archive-wide) | 0.00 | 0.0000 | — |
| LCBench | Capped validation regret | 0.25 | Matched-count (source-only) | 0.00 | 0.0000 | — |
| LCBench | Capped validation regret | 0.25 | Fraction-only | 30.66 | 0.0916 | — |
| LCBench | Capped validation regret | 0.25 | Expanded-grid | 30.66 | 0.0916 | — |
| LCBench | Capped validation regret | 0.50 | Warm-up count | 0.00 | 0.0000 | — |
| LCBench | Capped validation regret | 0.50 | Matched-count (archive-wide) | 3.65 | 0.0000 | — |
| LCBench | Capped validation regret | 0.50 | Matched-count (source-only) | 3.65 | 0.0000 | — |
| LCBench | Capped validation regret | 0.50 | Fraction-only | 40.42 | 0.2182 | — |
| LCBench | Capped validation regret | 0.50 | Expanded-grid | 40.42 | 0.2182 | — |
| LCBench | Capped validation regret | 0.75 | Warm-up count | 12.00 | 0.0131 | — |
| LCBench | Capped validation regret | 0.75 | Matched-count (archive-wide) | 7.00 | 0.0002 | — |
| LCBench | Capped validation regret | 0.75 | Matched-count (source-only) | 7.00 | 0.0002 | — |
| LCBench | Capped validation regret | 0.75 | Fraction-only | 48.01 | 0.4224 | — |
| LCBench | Capped validation regret | 0.75 | Expanded-grid | 48.01 | 0.4224 | — |
| LCBench | Premature-stop rate | 1.25 | Warm-up count | 0.00 | 0.0000 | — |
| LCBench | Premature-stop rate | 1.25 | Matched-count (archive-wide) | 0.00 | 0.0000 | — |
| LCBench | Premature-stop rate | 1.25 | Matched-count (source-only) | 0.00 | 0.0000 | — |
| LCBench | Premature-stop rate | 1.25 | Fraction-only | 16.57 | 0.1143 | — |
| LCBench | Premature-stop rate | 1.25 | Expanded-grid | 16.57 | 0.1143 | — |
| LCBench | Premature-stop rate | 2.50 | Warm-up count | 0.00 | 0.0000 | — |
| LCBench | Premature-stop rate | 2.50 | Matched-count (archive-wide) | 0.00 | 0.0000 | — |
| LCBench | Premature-stop rate | 2.50 | Matched-count (source-only) | 0.00 | 0.0000 | — |
| LCBench | Premature-stop rate | 2.50 | Fraction-only | 30.66 | 0.5714 | — |
| LCBench | Premature-stop rate | 2.50 | Expanded-grid | 30.66 | 0.5714 | — |
| LCBench | Premature-stop rate | 3.75 | Warm-up count | 0.00 | 0.0000 | — |
| LCBench | Premature-stop rate | 3.75 | Matched-count (archive-wide) | 0.00 | 0.0000 | — |
| LCBench | Premature-stop rate | 3.75 | Matched-count (source-only) | 0.00 | 0.0000 | — |
| LCBench | Premature-stop rate | 3.75 | Fraction-only | 30.25 | 1.1143 | — |
| LCBench | Premature-stop rate | 3.75 | Expanded-grid | 30.25 | 1.1143 | — |
| PD1 | Capped validation regret | 0.25 | Warm-up count | 0.00 | 0.0000 | 0.00 |
| PD1 | Capped validation regret | 0.25 | Matched-count (archive-wide) | 16.59 | 0.7419 | 40.11 |
| PD1 | Capped validation regret | 0.25 | Matched-count (source-only) | 15.56 | 0.6960 | 39.33 |
| PD1 | Capped validation regret | 0.25 | Fraction-only | 33.41 | 0.2444 | 28.39 |
| PD1 | Capped validation regret | 0.25 | Expanded-grid | 33.41 | 0.2444 | 28.39 |
| PD1 | Capped validation regret | 0.50 | Warm-up count | 29.47 | 0.8060 | 37.07 |
| PD1 | Capped validation regret | 0.50 | Matched-count (archive-wide) | 27.33 | 1.1167 | 48.27 |
| PD1 | Capped validation regret | 0.50 | Matched-count (source-only) | 26.25 | 0.6254 | 42.28 |
| PD1 | Capped validation regret | 0.50 | Fraction-only | 38.66 | 0.3852 | 32.58 |
| PD1 | Capped validation regret | 0.50 | Expanded-grid | 38.66 | 0.3852 | 32.58 |
| PD1 | Capped validation regret | 0.75 | Warm-up count | 41.15 | 1.4573 | 55.71 |
| PD1 | Capped validation regret | 0.75 | Matched-count (archive-wide) | 43.22 | 1.5972 | 59.21 |
| PD1 | Capped validation regret | 0.75 | Matched-count (source-only) | 43.22 | 1.5972 | 59.21 |
| PD1 | Capped validation regret | 0.75 | Fraction-only | 42.63 | 0.5123 | 37.81 |
| PD1 | Capped validation regret | 0.75 | Expanded-grid | 42.63 | 0.5123 | 37.81 |
| PD1 | Premature-stop rate | 1.25 | Warm-up count | 0.00 | 0.0000 | 0.00 |
| PD1 | Premature-stop rate | 1.25 | Matched-count (archive-wide) | 10.89 | 4.5780 | 32.21 |
| PD1 | Premature-stop rate | 1.25 | Matched-count (source-only) | 10.89 | 4.5780 | 32.21 |
| PD1 | Premature-stop rate | 1.25 | Fraction-only | 28.29 | 1.5737 | 24.60 |
| PD1 | Premature-stop rate | 1.25 | Expanded-grid | 28.29 | 1.5737 | 24.60 |
| PD1 | Premature-stop rate | 2.50 | Warm-up count | 0.00 | 0.0000 | 0.00 |
| PD1 | Premature-stop rate | 2.50 | Matched-count (archive-wide) | 14.44 | 6.7239 | 35.37 |
| PD1 | Premature-stop rate | 2.50 | Matched-count (source-only) | 15.56 | 9.0129 | 39.33 |
| PD1 | Premature-stop rate | 2.50 | Fraction-only | 37.09 | 3.9342 | 33.50 |
| PD1 | Premature-stop rate | 2.50 | Expanded-grid | 37.09 | 3.9342 | 33.50 |
| PD1 | Premature-stop rate | 3.75 | Warm-up count | 12.86 | 0.8584 | 17.46 |
| PD1 | Premature-stop rate | 3.75 | Matched-count (archive-wide) | 20.11 | 10.6581 | 42.59 |
| PD1 | Premature-stop rate | 3.75 | Matched-count (source-only) | 19.30 | 8.0830 | 39.01 |
| PD1 | Premature-stop rate | 3.75 | Fraction-only | 38.66 | 4.3634 | 32.58 |
| PD1 | Premature-stop rate | 3.75 | Expanded-grid | 38.66 | 4.3634 | 32.58 |

### PD1 test-covered subset

| Risk | Cap (%) | Policy | Mean saved (%) | Realized risk (%) | Total steps saved (%) | Accuracy drop (pp) |
|---|---:|---|---:|---:|---:|---:|
| Capped validation regret | 0.25 | Warm-up count | 0.00 | 0.0000 | 0.00 | 0.0000 |
| Capped validation regret | 0.25 | Matched-count (archive-wide) | 3.95 | 0.0053 | 4.85 | 0.0052 |
| Capped validation regret | 0.25 | Matched-count (source-only) | 2.83 | 0.0050 | 3.51 | 0.0050 |
| Capped validation regret | 0.25 | Fraction-only | 37.81 | 0.2954 | 37.76 | 0.3336 |
| Capped validation regret | 0.25 | Expanded-grid | 37.81 | 0.2954 | 37.76 | 0.3336 |
| Capped validation regret | 0.50 | Warm-up count | 25.52 | 0.1797 | 28.76 | 0.0530 |
| Capped validation regret | 0.50 | Matched-count (archive-wide) | 16.51 | 0.0295 | 19.25 | 0.0190 |
| Capped validation regret | 0.50 | Matched-count (source-only) | 19.56 | 0.0265 | 22.61 | 0.0168 |
| Capped validation regret | 0.50 | Fraction-only | 43.81 | 0.5055 | 43.60 | 0.4443 |
| Capped validation regret | 0.50 | Expanded-grid | 43.81 | 0.5055 | 43.60 | 0.4443 |
| Capped validation regret | 0.75 | Warm-up count | 32.47 | 0.3122 | 36.74 | 0.1829 |
| Capped validation regret | 0.75 | Matched-count (archive-wide) | 34.93 | 0.3650 | 39.51 | 0.3083 |
| Capped validation regret | 0.75 | Matched-count (source-only) | 34.93 | 0.3650 | 39.51 | 0.3083 |
| Capped validation regret | 0.75 | Fraction-only | 46.54 | 0.6574 | 46.21 | 0.5611 |
| Capped validation regret | 0.75 | Expanded-grid | 46.54 | 0.6574 | 46.21 | 0.5611 |
| Premature-stop rate | 1.25 | Warm-up count | 0.00 | 0.0000 | 0.00 | 0.0000 |
| Premature-stop rate | 1.25 | Matched-count (archive-wide) | 0.02 | 0.0000 | 0.03 | 0.0000 |
| Premature-stop rate | 1.25 | Matched-count (source-only) | 0.02 | 0.0000 | 0.03 | 0.0000 |
| Premature-stop rate | 1.25 | Fraction-only | 31.03 | 2.3750 | 30.61 | 0.2213 |
| Premature-stop rate | 1.25 | Expanded-grid | 31.03 | 2.3750 | 30.61 | 0.2213 |
| Premature-stop rate | 2.50 | Warm-up count | 0.00 | 0.0000 | 0.00 | 0.0000 |
| Premature-stop rate | 2.50 | Matched-count (archive-wide) | 3.76 | 0.1250 | 4.62 | 0.0050 |
| Premature-stop rate | 2.50 | Matched-count (source-only) | 2.83 | 0.1250 | 3.51 | 0.0050 |
| Premature-stop rate | 2.50 | Fraction-only | 39.97 | 5.8750 | 39.71 | 0.3501 |
| Premature-stop rate | 2.50 | Expanded-grid | 39.97 | 5.8750 | 39.71 | 0.3501 |
| Premature-stop rate | 3.75 | Warm-up count | 12.35 | 0.2500 | 14.44 | 0.0017 |
| Premature-stop rate | 3.75 | Matched-count (archive-wide) | 8.09 | 0.2500 | 9.80 | 0.0087 |
| Premature-stop rate | 3.75 | Matched-count (source-only) | 9.46 | 0.2500 | 11.34 | 0.0111 |
| Premature-stop rate | 3.75 | Fraction-only | 43.81 | 6.8750 | 43.60 | 0.4443 |
| Premature-stop rate | 3.75 | Expanded-grid | 43.81 | 6.8750 | 43.60 | 0.4443 |

## Retrospective common realized-risk ceilings

Each row maximizes mean per-run savings across the 21 capped-regret source-cap selections using their realized target risk. The common-risk procedure assigns zero savings when no positive-saving selection qualifies. The PD1 secondary column maximizes total-step savings separately on the same sweep.

| Target | Ceiling (%) | Policy | Mean saved (%) | Best total steps saved (%) | Decision cadence |
|---|---:|---|---:|---:|---|
| LCBench | 0.005 | Warm-up count | 0.00 | — | Every logged evaluation |
| LCBench | 0.005 | Matched-count (archive-wide) | 9.99 | — | Every logged evaluation |
| LCBench | 0.005 | Matched-count (source-only) | 9.99 | — | Every logged evaluation |
| LCBench | 0.005 | Fraction-only | 0.00 | — | Every logged evaluation |
| LCBench | 0.005 | Expanded-grid | 0.00 | — | Every logged evaluation |
| LCBench | 0.005 | Wide fixed-count | 11.70 | — | Every logged evaluation |
| LCBench | 0.005 | Additive EBM | 13.85 | — | Every 2 evaluations from evaluation 4, before the final evaluation |
| PD1 | 0.250 | Warm-up count | 0.00 | 0.00 | Every logged evaluation |
| PD1 | 0.250 | Matched-count (archive-wide) | 9.49 | 29.63 | Every logged evaluation |
| PD1 | 0.250 | Matched-count (source-only) | 9.33 | 24.99 | Every logged evaluation |
| PD1 | 0.250 | Fraction-only | 33.41 | 28.39 | Every logged evaluation |
| PD1 | 0.250 | Expanded-grid | 33.41 | 28.39 | Every logged evaluation |

The wide fixed-count and additive EBM rows are archive-only checks using `phase2c_widepat.json` and `phase2c_paired_both.json`.

## Frozen interpretation rule

| LCBench risk | Cap (%) | Warm-up savings as % of fraction-only savings | Meets cap |
|---|---:|---:|---|
| Capped validation regret | 0.25 | 0.00 | Yes |
| Capped validation regret | 0.50 | 0.00 | Yes |
| Capped validation regret | 0.75 | 24.99 | Yes |
| Premature-stop rate | 1.25 | 0.00 | Yes |
| Premature-stop rate | 2.50 | 0.00 | Yes |
| Premature-stop rate | 3.75 | 0.00 | Yes |
