# Source-calibrated operating points

Full-budget fallback. Caps are the grid points nearest 25%, 50%, and 75% of the upper bound for each risk. Both target risks use the same percent units as their source caps. Exceedance uses the unrounded target risk.
Standalone policies use the expanded-grid replay. Vetoes and fixed delay use the fixed-delay control replay.

| Panel | Risk | Source cap (%) | Policy | Saved (%) | Risk (%) | Exceeds cap? |
|---|---|---|---|---|---|---|
| LOBO LCBench | Capped validation regret | 0.25 | Patience x min_delta | 30.66 | 0.092 | No |
| LOBO LCBench | Capped validation regret | 0.25 | KAN (hindsight) | 12.00 | 0.010 | No |
| LOBO LCBench | Capped validation regret | 0.25 | Patience + KAN veto | 27.64 | 0.079 | No |
| LOBO LCBench | Capped validation regret | 0.25 | Patience + ridge veto | 30.66 | 0.092 | No |
| LOBO LCBench | Capped validation regret | 0.25 | Patience + fixed delay | 30.66 | 0.092 | No |
| LOBO LCBench | Capped validation regret | 0.50 | Patience x min_delta | 40.42 | 0.218 | No |
| LOBO LCBench | Capped validation regret | 0.50 | KAN (hindsight) | 15.76 | 0.021 | No |
| LOBO LCBench | Capped validation regret | 0.50 | Patience + KAN veto | 40.42 | 0.218 | No |
| LOBO LCBench | Capped validation regret | 0.50 | Patience + ridge veto | 40.42 | 0.218 | No |
| LOBO LCBench | Capped validation regret | 0.50 | Patience + fixed delay | 40.42 | 0.218 | No |
| LOBO LCBench | Capped validation regret | 0.75 | Patience x min_delta | 48.01 | 0.422 | No |
| LOBO LCBench | Capped validation regret | 0.75 | KAN (hindsight) | 20.47 | 0.053 | No |
| LOBO LCBench | Capped validation regret | 0.75 | Patience + KAN veto | 48.01 | 0.422 | No |
| LOBO LCBench | Capped validation regret | 0.75 | Patience + ridge veto | 48.01 | 0.422 | No |
| LOBO LCBench | Capped validation regret | 0.75 | Patience + fixed delay | 48.01 | 0.422 | No |
| LOBO PD1 | Capped validation regret | 0.25 | Patience x min_delta | 33.41 | 0.244 | No |
| LOBO PD1 | Capped validation regret | 0.25 | KAN (hindsight) | 9.15 | 0.090 | No |
| LOBO PD1 | Capped validation regret | 0.25 | Patience + KAN veto | 35.11 | 0.307 | Yes |
| LOBO PD1 | Capped validation regret | 0.25 | Patience + ridge veto | 35.08 | 0.301 | Yes |
| LOBO PD1 | Capped validation regret | 0.25 | Patience + fixed delay | 33.41 | 0.244 | No |
| LOBO PD1 | Capped validation regret | 0.50 | Patience x min_delta | 38.66 | 0.385 | No |
| LOBO PD1 | Capped validation regret | 0.50 | KAN (hindsight) | 14.55 | 0.268 | No |
| LOBO PD1 | Capped validation regret | 0.50 | Patience + KAN veto | 42.12 | 0.485 | No |
| LOBO PD1 | Capped validation regret | 0.50 | Patience + ridge veto | 44.18 | 0.517 | Yes |
| LOBO PD1 | Capped validation regret | 0.50 | Patience + fixed delay | 37.22 | 0.473 | No |
| LOBO PD1 | Capped validation regret | 0.75 | Patience x min_delta | 42.63 | 0.512 | No |
| LOBO PD1 | Capped validation regret | 0.75 | KAN (hindsight) | 30.18 | 0.874 | Yes |
| LOBO PD1 | Capped validation regret | 0.75 | Patience + KAN veto | 47.50 | 0.654 | No |
| LOBO PD1 | Capped validation regret | 0.75 | Patience + ridge veto | 47.11 | 0.645 | No |
| LOBO PD1 | Capped validation regret | 0.75 | Patience + fixed delay | 42.63 | 0.512 | No |
| LOBO own v2 | Capped validation regret | 0.25 | Patience x min_delta | 23.73 | 0.005 | No |
| LOBO own v2 | Capped validation regret | 0.25 | KAN (hindsight) | 19.33 | 0.073 | No |
| LOBO own v2 | Capped validation regret | 0.25 | Patience + KAN veto | 23.73 | 0.005 | No |
| LOBO own v2 | Capped validation regret | 0.25 | Patience + ridge veto | 23.73 | 0.005 | No |
| LOBO own v2 | Capped validation regret | 0.25 | Patience + fixed delay | 23.73 | 0.005 | No |
| LOBO own v2 | Capped validation regret | 0.50 | Patience x min_delta | 29.83 | 0.066 | No |
| LOBO own v2 | Capped validation regret | 0.50 | KAN (hindsight) | 23.06 | 0.200 | No |
| LOBO own v2 | Capped validation regret | 0.50 | Patience + KAN veto | 27.12 | 0.028 | No |
| LOBO own v2 | Capped validation regret | 0.50 | Patience + ridge veto | 27.00 | 0.035 | No |
| LOBO own v2 | Capped validation regret | 0.50 | Patience + fixed delay | 29.83 | 0.066 | No |
| LOBO own v2 | Capped validation regret | 0.75 | Patience x min_delta | 34.03 | 0.244 | No |
| LOBO own v2 | Capped validation regret | 0.75 | KAN (hindsight) | 27.69 | 0.565 | No |
| LOBO own v2 | Capped validation regret | 0.75 | Patience + KAN veto | 31.67 | 0.227 | No |
| LOBO own v2 | Capped validation regret | 0.75 | Patience + ridge veto | 31.67 | 0.227 | No |
| LOBO own v2 | Capped validation regret | 0.75 | Patience + fixed delay | 34.03 | 0.244 | No |
| Pooled | Capped validation regret | 0.25 | Patience x min_delta | 34.85 | 0.266 | Yes |
| Pooled | Capped validation regret | 0.25 | KAN (hindsight) | 24.96 | 0.351 | Yes |
| Pooled | Capped validation regret | 0.25 | Patience + KAN veto | 34.85 | 0.266 | Yes |
| Pooled | Capped validation regret | 0.25 | Patience + ridge veto | 34.85 | 0.266 | Yes |
| Pooled | Capped validation regret | 0.25 | Patience + fixed delay | 34.85 | 0.266 | Yes |
| Pooled | Capped validation regret | 0.50 | Patience x min_delta | 42.00 | 0.569 | Yes |
| Pooled | Capped validation regret | 0.50 | KAN (hindsight) | 32.18 | 0.613 | Yes |
| Pooled | Capped validation regret | 0.50 | Patience + KAN veto | 44.36 | 0.637 | Yes |
| Pooled | Capped validation regret | 0.50 | Patience + ridge veto | 42.89 | 0.539 | Yes |
| Pooled | Capped validation regret | 0.50 | Patience + fixed delay | 42.00 | 0.569 | Yes |
| Pooled | Capped validation regret | 0.75 | Patience x min_delta | 47.30 | 0.723 | No |
| Pooled | Capped validation regret | 0.75 | KAN (hindsight) | 36.98 | 0.822 | Yes |
| Pooled | Capped validation regret | 0.75 | Patience + KAN veto | 50.02 | 0.935 | Yes |
| Pooled | Capped validation regret | 0.75 | Patience + ridge veto | 49.29 | 0.803 | Yes |
| Pooled | Capped validation regret | 0.75 | Patience + fixed delay | 47.18 | 0.736 | No |
| LOBO LCBench | Premature-stop rate | 1.25 | Patience x min_delta | 16.57 | 0.114 | No |
| LOBO LCBench | Premature-stop rate | 1.25 | KAN (hindsight) | 4.92 | 0.006 | No |
| LOBO LCBench | Premature-stop rate | 1.25 | Patience + KAN veto | 22.79 | 0.114 | No |
| LOBO LCBench | Premature-stop rate | 1.25 | Patience + ridge veto | 22.82 | 0.114 | No |
| LOBO LCBench | Premature-stop rate | 1.25 | Patience + fixed delay | 16.57 | 0.114 | No |
| LOBO LCBench | Premature-stop rate | 2.50 | Patience x min_delta | 30.66 | 0.571 | No |
| LOBO LCBench | Premature-stop rate | 2.50 | KAN (hindsight) | 10.84 | 0.017 | No |
| LOBO LCBench | Premature-stop rate | 2.50 | Patience + KAN veto | 30.66 | 0.571 | No |
| LOBO LCBench | Premature-stop rate | 2.50 | Patience + ridge veto | 30.66 | 0.571 | No |
| LOBO LCBench | Premature-stop rate | 2.50 | Patience + fixed delay | 30.66 | 0.571 | No |
| LOBO LCBench | Premature-stop rate | 3.75 | Patience x min_delta | 30.25 | 1.114 | No |
| LOBO LCBench | Premature-stop rate | 3.75 | KAN (hindsight) | 12.11 | 0.029 | No |
| LOBO LCBench | Premature-stop rate | 3.75 | Patience + KAN veto | 34.83 | 1.171 | No |
| LOBO LCBench | Premature-stop rate | 3.75 | Patience + ridge veto | 34.79 | 1.143 | No |
| LOBO LCBench | Premature-stop rate | 3.75 | Patience + fixed delay | 30.25 | 1.114 | No |
| LOBO PD1 | Premature-stop rate | 1.25 | Patience x min_delta | 28.29 | 1.574 | Yes |
| LOBO PD1 | Premature-stop rate | 1.25 | KAN (hindsight) | 2.66 | 0.486 | No |
| LOBO PD1 | Premature-stop rate | 1.25 | Patience + KAN veto | 28.29 | 1.574 | Yes |
| LOBO PD1 | Premature-stop rate | 1.25 | Patience + ridge veto | 28.29 | 1.574 | Yes |
| LOBO PD1 | Premature-stop rate | 1.25 | Patience + fixed delay | 28.29 | 1.574 | Yes |
| LOBO PD1 | Premature-stop rate | 2.50 | Patience x min_delta | 37.09 | 3.934 | Yes |
| LOBO PD1 | Premature-stop rate | 2.50 | KAN (hindsight) | 8.61 | 1.259 | No |
| LOBO PD1 | Premature-stop rate | 2.50 | Patience + KAN veto | 37.09 | 3.934 | Yes |
| LOBO PD1 | Premature-stop rate | 2.50 | Patience + ridge veto | 37.09 | 3.934 | Yes |
| LOBO PD1 | Premature-stop rate | 2.50 | Patience + fixed delay | 37.09 | 3.934 | Yes |
| LOBO PD1 | Premature-stop rate | 3.75 | Patience x min_delta | 38.66 | 4.363 | Yes |
| LOBO PD1 | Premature-stop rate | 3.75 | KAN (hindsight) | 10.64 | 1.960 | No |
| LOBO PD1 | Premature-stop rate | 3.75 | Patience + KAN veto | 38.66 | 4.363 | Yes |
| LOBO PD1 | Premature-stop rate | 3.75 | Patience + ridge veto | 38.66 | 4.363 | Yes |
| LOBO PD1 | Premature-stop rate | 3.75 | Patience + fixed delay | 36.00 | 4.793 | Yes |
| LOBO own v2 | Premature-stop rate | 1.25 | Patience x min_delta | 18.91 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 1.25 | KAN (hindsight) | 15.56 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 1.25 | Patience + KAN veto | 18.91 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 1.25 | Patience + ridge veto | 18.91 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 1.25 | Patience + fixed delay | 18.91 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 2.50 | Patience x min_delta | 23.73 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 2.50 | KAN (hindsight) | 18.54 | 0.556 | No |
| LOBO own v2 | Premature-stop rate | 2.50 | Patience + KAN veto | 23.89 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 2.50 | Patience + ridge veto | 23.92 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 2.50 | Patience + fixed delay | 23.73 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 3.75 | Patience x min_delta | 26.63 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 3.75 | KAN (hindsight) | 21.08 | 1.528 | No |
| LOBO own v2 | Premature-stop rate | 3.75 | Patience + KAN veto | 26.63 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 3.75 | Patience + ridge veto | 26.63 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 3.75 | Patience + fixed delay | 26.63 | 0.000 | No |
| Pooled | Premature-stop rate | 1.25 | Patience x min_delta | 28.09 | 1.564 | Yes |
| Pooled | Premature-stop rate | 1.25 | KAN (hindsight) | 18.67 | 2.167 | Yes |
| Pooled | Premature-stop rate | 1.25 | Patience + KAN veto | 29.56 | 1.526 | Yes |
| Pooled | Premature-stop rate | 1.25 | Patience + ridge veto | 29.63 | 1.526 | Yes |
| Pooled | Premature-stop rate | 1.25 | Patience + fixed delay | 28.09 | 1.564 | Yes |
| Pooled | Premature-stop rate | 2.50 | Patience x min_delta | 34.85 | 2.766 | Yes |
| Pooled | Premature-stop rate | 2.50 | KAN (hindsight) | 24.11 | 3.838 | Yes |
| Pooled | Premature-stop rate | 2.50 | Patience + KAN veto | 35.81 | 3.415 | Yes |
| Pooled | Premature-stop rate | 2.50 | Patience + ridge veto | 35.70 | 3.548 | Yes |
| Pooled | Premature-stop rate | 2.50 | Patience + fixed delay | 34.85 | 2.766 | Yes |
| Pooled | Premature-stop rate | 3.75 | Patience x min_delta | 40.31 | 3.930 | Yes |
| Pooled | Premature-stop rate | 3.75 | KAN (hindsight) | 28.21 | 5.376 | Yes |
| Pooled | Premature-stop rate | 3.75 | Patience + KAN veto | 40.31 | 3.930 | Yes |
| Pooled | Premature-stop rate | 3.75 | Patience + ridge veto | 40.31 | 3.930 | Yes |
| Pooled | Premature-stop rate | 3.75 | Patience + fixed delay | 40.31 | 3.930 | Yes |

- Patience x min_delta exceeds the source cap in 8 of 24 cells.
- KAN (hindsight) exceeds the source cap in 7 of 24 cells.
- Patience + KAN veto exceeds the source cap in 10 of 24 cells.
- Patience + ridge veto exceeds the source cap in 11 of 24 cells.
- Patience + fixed delay exceeds the source cap in 8 of 24 cells.
