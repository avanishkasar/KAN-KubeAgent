# Held-out test accuracy for validation-calibrated fixed-cap patience

Policies use the archived source selections and full-budget fallback. Retain the first validation-loss minimum at or before the stop. The reference retains the first minimum over the full trajectory. Only curves with complete recorded test accuracy contribute. Mean, P90 and maximum use signed per-curve drops (reference minus retained), so positive drops indicate worse accuracy. The mean weights curves equally. Workload counts use mean signed drop strictly above 1 pp before rounding. Joint counts require a signed drop strictly above 5 pp and uncapped validation regret at most 2% on the same run, before rounding. PD1 rows cover the accuracy-reporting subset of the validation cohort.

| Archive | Panel | Grid | Source risk | Cap (%) | Curves | Workloads | Mean drop (pp) | P90 drop (pp) | Max drop (pp) | Workloads above threshold | Runs meeting both criteria |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `phase2c_paired_both.json` | LOBO LCBench | Expanded-grid | Capped validation regret | 0.25 | 3500 | 35 | 0.216 | 0.359 | 30.216 | 0 | 31 |
| `phase2c_paired_both.json` | LOBO LCBench | Expanded-grid | Capped validation regret | 0.50 | 3500 | 35 | 0.386 | 0.841 | 31.942 | 2 | 76 |
| `phase2c_paired_both.json` | LOBO LCBench | Expanded-grid | Capped validation regret | 0.75 | 3500 | 35 | 0.608 | 1.515 | 31.942 | 7 | 118 |
| `phase2c_paired_both.json` | LOBO LCBench | Expanded-grid | Premature-stop rate | 1.25 | 3500 | 35 | 0.037 | 0.000 | 13.817 | 0 | 6 |
| `phase2c_paired_both.json` | LOBO LCBench | Expanded-grid | Premature-stop rate | 2.50 | 3500 | 35 | 0.216 | 0.359 | 30.216 | 0 | 31 |
| `phase2c_paired_both.json` | LOBO LCBench | Expanded-grid | Premature-stop rate | 3.75 | 3500 | 35 | 0.131 | 0.181 | 31.708 | 0 | 21 |
| `phase2c_paired_both.json` | LOBO PD1 | Expanded-grid | Capped validation regret | 0.25 | 800 | 8 | 0.334 | 0.090 | 73.317 | 1 | 0 |
| `phase2c_paired_both.json` | LOBO PD1 | Expanded-grid | Capped validation regret | 0.50 | 800 | 8 | 0.444 | 0.191 | 73.317 | 1 | 0 |
| `phase2c_paired_both.json` | LOBO PD1 | Expanded-grid | Capped validation regret | 0.75 | 800 | 8 | 0.561 | 0.341 | 73.317 | 2 | 0 |
| `phase2c_paired_both.json` | LOBO PD1 | Expanded-grid | Premature-stop rate | 1.25 | 800 | 8 | 0.221 | 0.050 | 73.095 | 0 | 0 |
| `phase2c_paired_both.json` | LOBO PD1 | Expanded-grid | Premature-stop rate | 2.50 | 800 | 8 | 0.350 | 0.130 | 73.317 | 1 | 0 |
| `phase2c_paired_both.json` | LOBO PD1 | Expanded-grid | Premature-stop rate | 3.75 | 800 | 8 | 0.444 | 0.191 | 73.317 | 1 | 0 |
| `phase2c_paired_union.json` | LOBO LCBench | Matched-count | Capped validation regret | 0.25 | 3500 | 35 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_union.json` | LOBO LCBench | Matched-count | Capped validation regret | 0.50 | 3500 | 35 | 0.000 | 0.000 | 0.550 | 0 | 0 |
| `phase2c_paired_union.json` | LOBO LCBench | Matched-count | Capped validation regret | 0.75 | 3500 | 35 | 0.001 | 0.000 | 1.657 | 0 | 0 |
| `phase2c_paired_union.json` | LOBO LCBench | Matched-count | Premature-stop rate | 1.25 | 3500 | 35 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_union.json` | LOBO LCBench | Matched-count | Premature-stop rate | 2.50 | 3500 | 35 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_union.json` | LOBO LCBench | Matched-count | Premature-stop rate | 3.75 | 3500 | 35 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_union.json` | LOBO PD1 | Matched-count | Capped validation regret | 0.25 | 800 | 8 | 0.005 | 0.000 | 2.935 | 0 | 0 |
| `phase2c_paired_union.json` | LOBO PD1 | Matched-count | Capped validation regret | 0.50 | 800 | 8 | 0.019 | 0.000 | 3.603 | 0 | 0 |
| `phase2c_paired_union.json` | LOBO PD1 | Matched-count | Capped validation regret | 0.75 | 800 | 8 | 0.308 | 0.080 | 73.079 | 1 | 0 |
| `phase2c_paired_union.json` | LOBO PD1 | Matched-count | Premature-stop rate | 1.25 | 800 | 8 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_union.json` | LOBO PD1 | Matched-count | Premature-stop rate | 2.50 | 800 | 8 | 0.005 | 0.000 | 2.935 | 0 | 0 |
| `phase2c_paired_union.json` | LOBO PD1 | Matched-count | Premature-stop rate | 3.75 | 800 | 8 | 0.009 | 0.000 | 3.284 | 0 | 0 |
| `phase2c_paired_nonb_both.json` | LOBO LCBench | Expanded-grid | Capped validation regret | 0.25 | 3500 | 35 | 0.237 | 0.407 | 31.708 | 0 | 44 |
| `phase2c_paired_nonb_both.json` | LOBO LCBench | Expanded-grid | Capped validation regret | 0.50 | 3500 | 35 | 0.608 | 1.515 | 31.942 | 7 | 118 |
| `phase2c_paired_nonb_both.json` | LOBO LCBench | Expanded-grid | Capped validation regret | 0.75 | 3500 | 35 | 0.927 | 2.430 | 75.303 | 13 | 143 |
| `phase2c_paired_nonb_both.json` | LOBO LCBench | Expanded-grid | Premature-stop rate | 1.25 | 3500 | 35 | 0.123 | 0.136 | 30.216 | 0 | 16 |
| `phase2c_paired_nonb_both.json` | LOBO LCBench | Expanded-grid | Premature-stop rate | 2.50 | 3500 | 35 | 0.131 | 0.181 | 31.708 | 0 | 21 |
| `phase2c_paired_nonb_both.json` | LOBO LCBench | Expanded-grid | Premature-stop rate | 3.75 | 3500 | 35 | 0.386 | 0.841 | 31.942 | 2 | 76 |
| `phase2c_paired_nonb_union.json` | LOBO LCBench | Matched-count | Capped validation regret | 0.25 | 3500 | 35 | 0.012 | 0.000 | 12.410 | 0 | 2 |
| `phase2c_paired_nonb_union.json` | LOBO LCBench | Matched-count | Capped validation regret | 0.50 | 3500 | 35 | 0.020 | 0.000 | 21.324 | 0 | 3 |
| `phase2c_paired_nonb_union.json` | LOBO LCBench | Matched-count | Capped validation regret | 0.75 | 3500 | 35 | 0.068 | 0.018 | 30.216 | 0 | 10 |
| `phase2c_paired_nonb_union.json` | LOBO LCBench | Matched-count | Premature-stop rate | 1.25 | 3500 | 35 | 0.000 | 0.000 | 0.550 | 0 | 0 |
| `phase2c_paired_nonb_union.json` | LOBO LCBench | Matched-count | Premature-stop rate | 2.50 | 3500 | 35 | 0.013 | 0.000 | 12.410 | 0 | 2 |
| `phase2c_paired_nonb_union.json` | LOBO LCBench | Matched-count | Premature-stop rate | 3.75 | 3500 | 35 | 0.010 | 0.000 | 12.410 | 0 | 2 |
| `phase2c_paired_abs.json` | LOBO LCBench | Absolute-count | Capped validation regret | 0.25 | 3500 | 35 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_abs.json` | LOBO LCBench | Absolute-count | Capped validation regret | 0.50 | 3500 | 35 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_abs.json` | LOBO LCBench | Absolute-count | Capped validation regret | 0.75 | 3500 | 35 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_abs.json` | LOBO LCBench | Absolute-count | Premature-stop rate | 1.25 | 3500 | 35 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_abs.json` | LOBO LCBench | Absolute-count | Premature-stop rate | 2.50 | 3500 | 35 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_abs.json` | LOBO LCBench | Absolute-count | Premature-stop rate | 3.75 | 3500 | 35 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_abs.json` | LOBO PD1 | Absolute-count | Capped validation regret | 0.25 | 800 | 8 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_abs.json` | LOBO PD1 | Absolute-count | Capped validation regret | 0.50 | 800 | 8 | 0.017 | 0.000 | 4.018 | 0 | 0 |
| `phase2c_paired_abs.json` | LOBO PD1 | Absolute-count | Capped validation regret | 0.75 | 800 | 8 | 0.308 | 0.080 | 73.079 | 1 | 0 |
| `phase2c_paired_abs.json` | LOBO PD1 | Absolute-count | Premature-stop rate | 1.25 | 800 | 8 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_abs.json` | LOBO PD1 | Absolute-count | Premature-stop rate | 2.50 | 800 | 8 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| `phase2c_paired_abs.json` | LOBO PD1 | Absolute-count | Premature-stop rate | 3.75 | 800 | 8 | 0.000 | 0.000 | 0.000 | 0 | 0 |

## Implied patience counts on the calibration workloads

Full-source LOBO LCBench at the 0.25% capped-regret cap.

| Source workload | Logged horizons | Expanded-grid counts | Matched-count counts |
|---|---|---|---|
| own_v2/fmnist_cnn | 40 | 16 | 60 |
| own_v2/mnist_cnn | 40 | 16 | 60 |
| own_v2/cifar10_cnn | 40 | 16 | 60 |
| own_v2/fmnist_mlp_sgd | 40 | 16 | 60 |
| nb201/cifar10-valid | 200 | 80 | 60 |
| pd1/cifar100__wide_resnet__256 | 36 | 14 | 60 |
| pd1/cifar10__wide_resnet__256 | 53 | 21 | 60 |
| pd1/fashion_mnist__max_pooling_cnn__256 | 36 | 14 | 60 |
| pd1/fashion_mnist__simple_cnn__256 | 44 | 18 | 60 |
| pd1/imagenet__resnet__1024 | 126 | 50 | 60 |
| pd1/imagenet__resnet__256 | 501 | 200 | 60 |
| pd1/imagenet__resnet__512 | 251 | 100 | 60 |
| pd1/lm1b__transformer__2048 | 38 | 15 | 60 |
| pd1/mnist__max_pooling_cnn__256 | 40 | 16 | 60 |
| pd1/mnist__simple_cnn__256 | 49 | 20 | 60 |
| pd1/svhn_no_extra__wide_resnet__1024 | 13 | 5 | 60 |
| pd1/svhn_no_extra__wide_resnet__256 | 52 | 21 | 60 |
| pd1/translate_wmt__xformer_translate__64 | 1414 | 566 | 60 |
| pd1/uniref50__transformer__128 | 22 | 9 | 60 |
