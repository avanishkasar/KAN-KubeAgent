# Expanded-grid patience selection stability

Source selections from `phase2c_cf3_relpat.json` with full-budget fallback.
The three columns use the source grid points nearest 25%, 50%, and 75% of each risk's cap range.
Each summary entry gives the most frequent exact setting and its fraction of outer splits.
Tied settings are listed together and each has the displayed frequency.
Full budget means no patience setting met the source cap and is counted as its own outcome.
Single-split LOBO results give the selected setting for that split.
Where target risk is unavailable, the report uses the shared source cap range and the archived source choices.

| Panel | Risk | 25% of range | 50% of range | 75% of range |
|---|---|---|---|---|
| lobo/lcbench | Capped validation regret | 40% budget, min_delta=0.02 (1/1) | 30% budget, min_delta=0.02 (1/1) | 25% budget, min_delta=0.02 (1/1) |
| lobo/lcbench | Premature-stop rate | 50% budget, min_delta=0.005 (1/1) | 40% budget, min_delta=0.02 (1/1) | 30% budget, min_delta=0.005 (1/1) |
| lobo/lcbench | Mean validation regret | Full budget (1/1) | Full budget (1/1) | Full budget (1/1) |
| lobo/lcbench | Test accuracy drop | 12 evals, min_delta=0.005 (1/1) | 8 evals, min_delta=0.001 (1/1) | 7 evals, min_delta=0.001 (1/1) |
| lobo/nb201 | Capped validation regret | 30% budget, min_delta=0.02 (1/1) | 15% budget, min_delta=0.005 (1/1) | 15% budget, min_delta=0.01 (1/1) |
| lobo/nb201 | Premature-stop rate | 40% budget, min_delta=0.02 (1/1) | 30% budget, min_delta=0.02 (1/1) | 20% budget, min_delta=0.005 (1/1) |
| lobo/nb201 | Mean validation regret | 40% budget, min_delta=0.01 (1/1) | 40% budget, min_delta=0.02 (1/1) | 40% budget, min_delta=0.02 (1/1) |
| lobo/nb201 | Test accuracy drop | 11 evals, min_delta=0.001 (1/1) | 11 evals, min_delta=0.005 (1/1) | 6 evals, min_delta=0.001 (1/1) |
| lobo/own_v2 | Capped validation regret | 30% budget, min_delta=0.01 (1/1) | 20% budget, min_delta=0.005 (1/1) | 15% budget, min_delta=0.005 (1/1) |
| lobo/own_v2 | Premature-stop rate | 40% budget, min_delta=0.02 (1/1) | 30% budget, min_delta=0.01 (1/1) | 25% budget, min_delta=0.01 (1/1) |
| lobo/own_v2 | Mean validation regret | Full budget (1/1) | 50% budget, min_delta=0.01 (1/1) | 40% budget, min_delta=0.01 (1/1) |
| lobo/own_v2 | Test accuracy drop | 15 evals, min_delta=0.005 (1/1) | 25% budget, min_delta=0.005 (1/1) | 6 evals, min_delta=0.001 (1/1) |
| lobo/pd1 | Capped validation regret | 30% budget, min_delta=0.01 (1/1) | 25% budget, min_delta=0.01 (1/1) | 25% budget, min_delta=0.02 (1/1) |
| lobo/pd1 | Premature-stop rate | 40% budget, min_delta=0.02 (1/1) | 30% budget, min_delta=0.02 (1/1) | 25% budget, min_delta=0.01 (1/1) |
| lobo/pd1 | Mean validation regret | Full budget (1/1) | Full budget (1/1) | 40% budget, min_delta=0.02 (1/1) |
| lobo/pd1 | Test accuracy drop | 11 evals, min_delta=0.001 (1/1) | 7 evals, min_delta=0.001 (1/1) | 10% budget, min_delta=0.001 (1/1) |
| lowo/lcbench | Capped validation regret | 15 evals, min_delta=0.02 (26/35) | 7 evals, min_delta=0.005 (33/35) | 5 evals, min_delta=0.005 (24/35) |
| lowo/lcbench | Premature-stop rate | 17 evals, min_delta=0.02 (18/35) | 14 evals, min_delta=0.02 (30/35) | 12 evals, min_delta=0.02 (33/35) |
| lowo/lcbench | Mean validation regret | 17 evals, min_delta=0.02 (33/35) | 14 evals, min_delta=0.02 (32/35) | 12 evals, min_delta=0.02 (35/35) |
| lowo/lcbench | Test accuracy drop | 11 evals, min_delta=0.001 (21/35) | 7 evals, min_delta=0.001 (35/35) | 5 evals, min_delta=0.001 (25/35) |
| lowo/own_v2 | Capped validation regret | 6 evals, min_delta=0.001 (2/4) | 6 evals, min_delta=0.01 (2/4) | 5 evals, min_delta=0.005 (2/4) |
| lowo/own_v2 | Premature-stop rate | 8 evals, min_delta=0.005 (2/4) | 6 evals, min_delta=0.001 / 7 evals, min_delta=0.001 (2/4) | 6 evals, min_delta=0.005 (3/4) |
| lowo/own_v2 | Mean validation regret | 6 evals, min_delta=0.001 (2/4) | 6 evals, min_delta=0.01 (2/4) | 5 evals, min_delta=0.01 (2/4) |
| lowo/own_v2 | Test accuracy drop | 5 evals, min_delta=0.001 / 6 evals, min_delta=0.001 (2/4) | 5 evals, min_delta=0.01 (2/4) | 6 evals, min_delta=0.02 (2/4) |
| lowo/pd1 | Capped validation regret | 30% budget, min_delta=0.01 (7/14) | 20% budget, min_delta=0.005 (7/14) | 20% budget, min_delta=0.02 (7/14) |
| lowo/pd1 | Premature-stop rate | 40% budget, min_delta=0.01 (13/14) | 40% budget, min_delta=0.02 (9/14) | 30% budget, min_delta=0.01 (12/14) |
| lowo/pd1 | Mean validation regret | 40% budget, min_delta=0 (12/14) | 40% budget, min_delta=0.01 (14/14) | 40% budget, min_delta=0.01 (13/14) |
| lowo/pd1 | Test accuracy drop | 12 evals, min_delta=0.005 (7/14) | 8 evals, min_delta=0.001 (8/14) | 25% budget, min_delta=0.005 (6/14) |
| pooled | Capped validation regret | 30% budget, min_delta=0.01 (4/5) | 20% budget, min_delta=0.005 (4/5) | 15% budget, min_delta=0.005 / 20% budget, min_delta=0.01 (2/5) |
| pooled | Premature-stop rate | 40% budget, min_delta=0.01 / 40% budget, min_delta=0.02 (2/5) | 30% budget, min_delta=0.01 (4/5) | 25% budget, min_delta=0.01 / 30% budget, min_delta=0.02 (2/5) |
| pooled | Mean validation regret | Full budget (4/5) | 50% budget, min_delta=0 (4/5) | 40% budget, min_delta=0.01 (3/5) |
| pooled | Test accuracy drop | 15 evals, min_delta=0.005 (2/5) | 25% budget, min_delta=0.005 (2/5) | 6 evals, min_delta=0.001 (3/5) |

## lobo/lcbench

| Outer split | Risk | 25% of range | 50% of range | 75% of range |
|---|---|---|---|---|
| `lcbench` | Capped validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.02 | 25% budget, min_delta=0.02 |
| `lcbench` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 50% budget, min_delta=0.005 | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.005 |
| `lcbench` | Mean validation regret (0.25%, 0.5%, 0.75%) | Full budget | Full budget | Full budget |
| `lcbench` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 12 evals, min_delta=0.005 | 8 evals, min_delta=0.001 | 7 evals, min_delta=0.001 |

## lobo/nb201

| Outer split | Risk | 25% of range | 50% of range | 75% of range |
|---|---|---|---|---|
| `nb201` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.02 | 15% budget, min_delta=0.005 | 15% budget, min_delta=0.01 |
| `nb201` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.02 | 20% budget, min_delta=0.005 |
| `nb201` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 | 40% budget, min_delta=0.02 |
| `nb201` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 11 evals, min_delta=0.005 | 6 evals, min_delta=0.001 |

## lobo/own_v2

| Outer split | Risk | 25% of range | 50% of range | 75% of range |
|---|---|---|---|---|
| `own_v2` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 | 15% budget, min_delta=0.005 |
| `own_v2` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 | 25% budget, min_delta=0.01 |
| `own_v2` | Mean validation regret (0.25%, 0.5%, 0.75%) | Full budget | 50% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `own_v2` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 15 evals, min_delta=0.005 | 25% budget, min_delta=0.005 | 6 evals, min_delta=0.001 |

## lobo/pd1

| Outer split | Risk | 25% of range | 50% of range | 75% of range |
|---|---|---|---|---|
| `pd1` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 25% budget, min_delta=0.01 | 25% budget, min_delta=0.02 |
| `pd1` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.02 | 25% budget, min_delta=0.01 |
| `pd1` | Mean validation regret (0.25%, 0.5%, 0.75%) | Full budget | Full budget | 40% budget, min_delta=0.02 |
| `pd1` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 10% budget, min_delta=0.001 |

## lowo/lcbench

| Outer split | Risk | 25% of range | 50% of range | 75% of range |
|---|---|---|---|---|
| `lcbench/APSFailure` | Capped validation regret (0.25%, 0.5%, 0.75%) | 14 evals, min_delta=0.02 | 6 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/Amazon_employee_access` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/Australian` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 7 evals, min_delta=0.01 |
| `lcbench/Fashion-MNIST` | Capped validation regret (0.25%, 0.5%, 0.75%) | 12 evals, min_delta=0.01 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/KDDCup09_appetency` | Capped validation regret (0.25%, 0.5%, 0.75%) | 12 evals, min_delta=0.01 | 8 evals, min_delta=0.01 | 5 evals, min_delta=0.005 |
| `lcbench/MiniBooNE` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/adult` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/airlines` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 7 evals, min_delta=0.01 |
| `lcbench/albert` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 7 evals, min_delta=0.01 |
| `lcbench/bank-marketing` | Capped validation regret (0.25%, 0.5%, 0.75%) | 12 evals, min_delta=0.01 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/blood-transfusion-service-center` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/car` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/christine` | Capped validation regret (0.25%, 0.5%, 0.75%) | 12 evals, min_delta=0.01 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/cnae-9` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 7 evals, min_delta=0.01 |
| `lcbench/connect-4` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/covertype` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/credit-g` | Capped validation regret (0.25%, 0.5%, 0.75%) | 12 evals, min_delta=0.01 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/dionis` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 7 evals, min_delta=0.01 |
| `lcbench/fabert` | Capped validation regret (0.25%, 0.5%, 0.75%) | 12 evals, min_delta=0.01 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/helena` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 7 evals, min_delta=0.01 |
| `lcbench/higgs` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 7 evals, min_delta=0.01 |
| `lcbench/jannis` | Capped validation regret (0.25%, 0.5%, 0.75%) | 12 evals, min_delta=0.01 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/jasmine` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/jungle_chess_2pcs_raw_endgame_complete` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/kc1` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/kr-vs-kp` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/mfeat-factors` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 7 evals, min_delta=0.01 |
| `lcbench/nomao` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/numerai28.6` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 7 evals, min_delta=0.01 |
| `lcbench/phoneme` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/segment` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 7 evals, min_delta=0.01 |
| `lcbench/shuttle` | Capped validation regret (0.25%, 0.5%, 0.75%) | 12 evals, min_delta=0.01 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/sylvine` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 7 evals, min_delta=0.01 |
| `lcbench/vehicle` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/volkert` | Capped validation regret (0.25%, 0.5%, 0.75%) | 15 evals, min_delta=0.02 | 7 evals, min_delta=0.005 | 5 evals, min_delta=0.005 |
| `lcbench/APSFailure` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 15 evals, min_delta=0.02 | 10 evals, min_delta=0.01 | 9 evals, min_delta=0.01 |
| `lcbench/Amazon_employee_access` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/Australian` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/Fashion-MNIST` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 13 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/KDDCup09_appetency` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 13 evals, min_delta=0.02 | 7 evals, min_delta=0.005 |
| `lcbench/MiniBooNE` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/adult` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/airlines` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/albert` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/bank-marketing` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/blood-transfusion-service-center` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/car` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/christine` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 11 evals, min_delta=0.01 | 12 evals, min_delta=0.02 |
| `lcbench/cnae-9` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/connect-4` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/covertype` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/credit-g` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/dionis` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/fabert` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/helena` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/higgs` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/jannis` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/jasmine` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/jungle_chess_2pcs_raw_endgame_complete` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/kc1` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/kr-vs-kp` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/mfeat-factors` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/nomao` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 11 evals, min_delta=0.01 | 12 evals, min_delta=0.02 |
| `lcbench/numerai28.6` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/phoneme` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/segment` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/shuttle` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/sylvine` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/vehicle` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/volkert` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 16 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/APSFailure` | Mean validation regret (0.25%, 0.5%, 0.75%) | 16 evals, min_delta=0.02 | 13 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/Amazon_employee_access` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/Australian` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/Fashion-MNIST` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/KDDCup09_appetency` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 13 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/MiniBooNE` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/adult` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/airlines` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/albert` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/bank-marketing` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/blood-transfusion-service-center` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/car` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/christine` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/cnae-9` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/connect-4` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/covertype` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/credit-g` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/dionis` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/fabert` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/helena` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/higgs` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/jannis` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/jasmine` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/jungle_chess_2pcs_raw_endgame_complete` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/kc1` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/kr-vs-kp` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/mfeat-factors` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/nomao` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/numerai28.6` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/phoneme` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/segment` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/shuttle` | Mean validation regret (0.25%, 0.5%, 0.75%) | 16 evals, min_delta=0.02 | 13 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/sylvine` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/vehicle` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/volkert` | Mean validation regret (0.25%, 0.5%, 0.75%) | 17 evals, min_delta=0.02 | 14 evals, min_delta=0.02 | 12 evals, min_delta=0.02 |
| `lcbench/APSFailure` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/Amazon_employee_access` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/Australian` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 16 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.001 |
| `lcbench/Fashion-MNIST` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/KDDCup09_appetency` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/MiniBooNE` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 16 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.001 |
| `lcbench/adult` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/airlines` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 16 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.001 |
| `lcbench/albert` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/bank-marketing` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.001 |
| `lcbench/blood-transfusion-service-center` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/car` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/christine` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 16 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.001 |
| `lcbench/cnae-9` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 15 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/connect-4` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 10 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/covertype` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/credit-g` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/dionis` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 15 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/fabert` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/helena` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.001 |
| `lcbench/higgs` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/jannis` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/jasmine` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.001 |
| `lcbench/jungle_chess_2pcs_raw_endgame_complete` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/kc1` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 15 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/kr-vs-kp` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/mfeat-factors` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 16 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/nomao` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 16 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.001 |
| `lcbench/numerai28.6` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/phoneme` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/segment` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 16 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/shuttle` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 10 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/sylvine` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 16 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.001 |
| `lcbench/vehicle` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `lcbench/volkert` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 16 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.001 |

## lowo/own_v2

| Outer split | Risk | 25% of range | 50% of range | 75% of range |
|---|---|---|---|---|
| `own_v2/cifar10_cnn` | Capped validation regret (0.25%, 0.5%, 0.75%) | 6 evals, min_delta=0.001 | 6 evals, min_delta=0.01 | 5 evals, min_delta=0.005 |
| `own_v2/fmnist_cnn` | Capped validation regret (0.25%, 0.5%, 0.75%) | 6 evals, min_delta=0.005 | 5 evals, min_delta=0.001 | 5 evals, min_delta=0.01 |
| `own_v2/fmnist_mlp_sgd` | Capped validation regret (0.25%, 0.5%, 0.75%) | 7 evals, min_delta=0.02 | 6 evals, min_delta=0.02 | 4 evals, min_delta=0 |
| `own_v2/mnist_cnn` | Capped validation regret (0.25%, 0.5%, 0.75%) | 6 evals, min_delta=0.001 | 6 evals, min_delta=0.01 | 5 evals, min_delta=0.005 |
| `own_v2/cifar10_cnn` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 8 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.005 |
| `own_v2/fmnist_cnn` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 6 evals, min_delta=0.001 | 6 evals, min_delta=0.001 | 6 evals, min_delta=0.005 |
| `own_v2/fmnist_mlp_sgd` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 9 evals, min_delta=0.02 | 6 evals, min_delta=0.001 | 6 evals, min_delta=0.005 |
| `own_v2/mnist_cnn` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 8 evals, min_delta=0.005 | 7 evals, min_delta=0.001 | 6 evals, min_delta=0.001 |
| `own_v2/cifar10_cnn` | Mean validation regret (0.25%, 0.5%, 0.75%) | 6 evals, min_delta=0.001 | 6 evals, min_delta=0.01 | 6 evals, min_delta=0.02 |
| `own_v2/fmnist_cnn` | Mean validation regret (0.25%, 0.5%, 0.75%) | 6 evals, min_delta=0.005 | 5 evals, min_delta=0 | 5 evals, min_delta=0.01 |
| `own_v2/fmnist_mlp_sgd` | Mean validation regret (0.25%, 0.5%, 0.75%) | 7 evals, min_delta=0.02 | 6 evals, min_delta=0.02 | 5 evals, min_delta=0.01 |
| `own_v2/mnist_cnn` | Mean validation regret (0.25%, 0.5%, 0.75%) | 6 evals, min_delta=0.001 | 6 evals, min_delta=0.01 | 5 evals, min_delta=0.001 |
| `own_v2/cifar10_cnn` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 6 evals, min_delta=0.001 | 5 evals, min_delta=0.01 | 4 evals, min_delta=0.001 |
| `own_v2/fmnist_cnn` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 5 evals, min_delta=0.001 | 5 evals, min_delta=0.01 | 6 evals, min_delta=0.02 |
| `own_v2/fmnist_mlp_sgd` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 5 evals, min_delta=0.001 | 4 evals, min_delta=0.001 | 4 evals, min_delta=0.005 |
| `own_v2/mnist_cnn` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 6 evals, min_delta=0.001 | 5 evals, min_delta=0.005 | 6 evals, min_delta=0.02 |

## lowo/pd1

| Outer split | Risk | 25% of range | 50% of range | 75% of range |
|---|---|---|---|---|
| `pd1/cifar100__wide_resnet__256` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.01 | 15% budget, min_delta=0.01 |
| `pd1/cifar10__wide_resnet__256` | Capped validation regret (0.25%, 0.5%, 0.75%) | 25% budget, min_delta=0.005 | 20% budget, min_delta=0.01 | 15% budget, min_delta=0.01 |
| `pd1/fashion_mnist__max_pooling_cnn__256` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.005 | 20% budget, min_delta=0.005 | 20% budget, min_delta=0.01 |
| `pd1/fashion_mnist__simple_cnn__256` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.005 | 25% budget, min_delta=0.01 | 20% budget, min_delta=0.01 |
| `pd1/imagenet__resnet__1024` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.005 | 25% budget, min_delta=0.01 | 20% budget, min_delta=0.02 |
| `pd1/imagenet__resnet__256` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 | 20% budget, min_delta=0.02 |
| `pd1/imagenet__resnet__512` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 | 20% budget, min_delta=0.02 |
| `pd1/lm1b__transformer__2048` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.005 | 25% budget, min_delta=0.01 | 20% budget, min_delta=0.01 |
| `pd1/mnist__max_pooling_cnn__256` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 | 20% budget, min_delta=0.02 |
| `pd1/mnist__simple_cnn__256` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.005 | 25% budget, min_delta=0.01 | 20% budget, min_delta=0.01 |
| `pd1/svhn_no_extra__wide_resnet__1024` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 | 20% budget, min_delta=0.02 |
| `pd1/svhn_no_extra__wide_resnet__256` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 | 20% budget, min_delta=0.02 |
| `pd1/translate_wmt__xformer_translate__64` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.005 | 25% budget, min_delta=0.01 | 20% budget, min_delta=0.01 |
| `pd1/uniref50__transformer__128` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 | 20% budget, min_delta=0.02 |
| `pd1/cifar100__wide_resnet__256` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 | 25% budget, min_delta=0.01 |
| `pd1/cifar10__wide_resnet__256` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 |
| `pd1/fashion_mnist__max_pooling_cnn__256` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 |
| `pd1/fashion_mnist__simple_cnn__256` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 |
| `pd1/imagenet__resnet__1024` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 |
| `pd1/imagenet__resnet__256` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 30% budget, min_delta=0.005 | 30% budget, min_delta=0.01 |
| `pd1/imagenet__resnet__512` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 |
| `pd1/lm1b__transformer__2048` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 |
| `pd1/mnist__max_pooling_cnn__256` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 30% budget, min_delta=0.005 | 30% budget, min_delta=0.01 |
| `pd1/mnist__simple_cnn__256` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 |
| `pd1/svhn_no_extra__wide_resnet__1024` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 30% budget, min_delta=0.005 | 30% budget, min_delta=0.01 |
| `pd1/svhn_no_extra__wide_resnet__256` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 |
| `pd1/translate_wmt__xformer_translate__64` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 |
| `pd1/uniref50__transformer__128` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 |
| `pd1/cifar100__wide_resnet__256` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/cifar10__wide_resnet__256` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/fashion_mnist__max_pooling_cnn__256` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/fashion_mnist__simple_cnn__256` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/imagenet__resnet__1024` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/imagenet__resnet__256` | Mean validation regret (0.25%, 0.5%, 0.75%) | 50% budget, min_delta=0.005 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/imagenet__resnet__512` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/lm1b__transformer__2048` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/mnist__max_pooling_cnn__256` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/mnist__simple_cnn__256` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/svhn_no_extra__wide_resnet__1024` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0.005 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/svhn_no_extra__wide_resnet__256` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 |
| `pd1/translate_wmt__xformer_translate__64` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/uniref50__transformer__128` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0 | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.01 |
| `pd1/cifar100__wide_resnet__256` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 12 evals, min_delta=0.005 | 8 evals, min_delta=0.001 | 5 evals, min_delta=0 |
| `pd1/cifar10__wide_resnet__256` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 8 evals, min_delta=0.001 | 6 evals, min_delta=0 | 20% budget, min_delta=0.001 |
| `pd1/fashion_mnist__max_pooling_cnn__256` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 14 evals, min_delta=0.005 | 9 evals, min_delta=0.001 | 8 evals, min_delta=0.001 |
| `pd1/fashion_mnist__simple_cnn__256` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 14 evals, min_delta=0.005 | 9 evals, min_delta=0.001 | 8 evals, min_delta=0.001 |
| `pd1/imagenet__resnet__1024` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 12 evals, min_delta=0.005 | 8 evals, min_delta=0.001 | 25% budget, min_delta=0.005 |
| `pd1/imagenet__resnet__256` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 12 evals, min_delta=0.005 | 8 evals, min_delta=0.001 | 25% budget, min_delta=0.005 |
| `pd1/imagenet__resnet__512` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 12 evals, min_delta=0.005 | 8 evals, min_delta=0.001 | 25% budget, min_delta=0.005 |
| `pd1/lm1b__transformer__2048` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 12 evals, min_delta=0.005 | 8 evals, min_delta=0.001 | 25% budget, min_delta=0.005 |
| `pd1/mnist__max_pooling_cnn__256` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 13 evals, min_delta=0.005 | 9 evals, min_delta=0.001 | 8 evals, min_delta=0.001 |
| `pd1/mnist__simple_cnn__256` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 13 evals, min_delta=0.005 | 8 evals, min_delta=0.001 | 8 evals, min_delta=0.001 |
| `pd1/svhn_no_extra__wide_resnet__1024` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 30% budget, min_delta=0.005 | 9 evals, min_delta=0.001 | 8 evals, min_delta=0.001 |
| `pd1/svhn_no_extra__wide_resnet__256` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 13 evals, min_delta=0.01 | 10 evals, min_delta=0.02 | 7 evals, min_delta=0.001 |
| `pd1/translate_wmt__xformer_translate__64` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 12 evals, min_delta=0.005 | 8 evals, min_delta=0.001 | 25% budget, min_delta=0.005 |
| `pd1/uniref50__transformer__128` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 12 evals, min_delta=0.005 | 8 evals, min_delta=0.001 | 25% budget, min_delta=0.005 |

## pooled

| Outer split | Risk | 25% of range | 50% of range | 75% of range |
|---|---|---|---|---|
| `fold_0` | Capped validation regret (0.25%, 0.5%, 0.75%) | 25% budget, min_delta=0.01 | 15% budget, min_delta=0.005 | 15% budget, min_delta=0.01 |
| `fold_1` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 | 15% budget, min_delta=0.005 |
| `fold_2` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 | 20% budget, min_delta=0.01 |
| `fold_3` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 | 20% budget, min_delta=0.01 |
| `fold_4` | Capped validation regret (0.25%, 0.5%, 0.75%) | 30% budget, min_delta=0.01 | 20% budget, min_delta=0.005 | 15% budget, min_delta=0.005 |
| `fold_0` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 30% budget, min_delta=0.01 | 25% budget, min_delta=0.01 | 25% budget, min_delta=0.02 |
| `fold_1` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 | 25% budget, min_delta=0.01 |
| `fold_2` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 30% budget, min_delta=0.01 | 30% budget, min_delta=0.02 |
| `fold_3` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.01 | 30% budget, min_delta=0.01 | 30% budget, min_delta=0.02 |
| `fold_4` | Premature-stop rate (1.25%, 2.5%, 3.75%) | 40% budget, min_delta=0.02 | 30% budget, min_delta=0.01 | 25% budget, min_delta=0.01 |
| `fold_0` | Mean validation regret (0.25%, 0.5%, 0.75%) | 40% budget, min_delta=0.01 | 40% budget, min_delta=0.02 | 40% budget, min_delta=0.02 |
| `fold_1` | Mean validation regret (0.25%, 0.5%, 0.75%) | Full budget | 50% budget, min_delta=0 | 40% budget, min_delta=0.02 |
| `fold_2` | Mean validation regret (0.25%, 0.5%, 0.75%) | Full budget | 50% budget, min_delta=0 | 40% budget, min_delta=0.01 |
| `fold_3` | Mean validation regret (0.25%, 0.5%, 0.75%) | Full budget | 50% budget, min_delta=0 | 40% budget, min_delta=0.01 |
| `fold_4` | Mean validation regret (0.25%, 0.5%, 0.75%) | Full budget | 50% budget, min_delta=0 | 40% budget, min_delta=0.01 |
| `fold_0` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 30% budget, min_delta=0.005 | 15% budget, min_delta=0.001 | 6 evals, min_delta=0.001 |
| `fold_1` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 10 evals, min_delta=0.001 | 7 evals, min_delta=0.001 | 5 evals, min_delta=0.001 |
| `fold_2` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 15 evals, min_delta=0.005 | 25% budget, min_delta=0.005 | 10 evals, min_delta=0.005 |
| `fold_3` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 15 evals, min_delta=0.005 | 25% budget, min_delta=0.005 | 6 evals, min_delta=0.001 |
| `fold_4` | Test accuracy drop (0.125pp, 0.25pp, 0.375pp) | 11 evals, min_delta=0.001 | 11 evals, min_delta=0.005 | 6 evals, min_delta=0.001 |
