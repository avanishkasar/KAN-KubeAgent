# Source-calibrated operating points for patience grids and fixed-fraction stop

Full-budget fallback. Caps are the grid points nearest 25%, 50%, and 75% of the upper bound for each risk. Both target risks use the same percent units as their source caps. Exceedance uses the unrounded target risk.
Saved (%) is the recorded budget saved on the target. Risk (%) is the realized target risk.

| Panel | Risk | Source cap (%) | Policy | Saved (%) | Risk (%) | Exceeds cap? |
|---|---|---|---|---|---|---|
| LOBO LCBench | Capped validation regret | 0.25 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Capped validation regret | 0.25 | Patience x min_delta (wide absolute-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Capped validation regret | 0.25 | Patience x min_delta (matched-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Capped validation regret | 0.25 | Patience x min_delta (fraction-only) | 30.66 | 0.092 | No |
| LOBO LCBench | Capped validation regret | 0.25 | Patience x min_delta (expanded) | 30.66 | 0.092 | No |
| LOBO LCBench | Capped validation regret | 0.25 | Fixed-fraction stop | 0.00 | 0.000 | No |
| LOBO LCBench | Capped validation regret | 0.50 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Capped validation regret | 0.50 | Patience x min_delta (wide absolute-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Capped validation regret | 0.50 | Patience x min_delta (matched-count) | 3.65 | 0.000 | No |
| LOBO LCBench | Capped validation regret | 0.50 | Patience x min_delta (fraction-only) | 40.42 | 0.218 | No |
| LOBO LCBench | Capped validation regret | 0.50 | Patience x min_delta (expanded) | 40.42 | 0.218 | No |
| LOBO LCBench | Capped validation regret | 0.50 | Fixed-fraction stop | 0.00 | 0.000 | No |
| LOBO LCBench | Capped validation regret | 0.75 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Capped validation regret | 0.75 | Patience x min_delta (wide absolute-count) | 5.15 | 0.001 | No |
| LOBO LCBench | Capped validation regret | 0.75 | Patience x min_delta (matched-count) | 7.00 | 0.000 | No |
| LOBO LCBench | Capped validation regret | 0.75 | Patience x min_delta (fraction-only) | 48.01 | 0.422 | No |
| LOBO LCBench | Capped validation regret | 0.75 | Patience x min_delta (expanded) | 48.01 | 0.422 | No |
| LOBO LCBench | Capped validation regret | 0.75 | Fixed-fraction stop | 10.00 | 0.032 | No |
| LOBO PD1 | Capped validation regret | 0.25 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO PD1 | Capped validation regret | 0.25 | Patience x min_delta (wide absolute-count) | 15.56 | 0.696 | Yes |
| LOBO PD1 | Capped validation regret | 0.25 | Patience x min_delta (matched-count) | 16.59 | 0.742 | Yes |
| LOBO PD1 | Capped validation regret | 0.25 | Patience x min_delta (fraction-only) | 33.41 | 0.244 | No |
| LOBO PD1 | Capped validation regret | 0.25 | Patience x min_delta (expanded) | 33.41 | 0.244 | No |
| LOBO PD1 | Capped validation regret | 0.25 | Fixed-fraction stop | 8.05 | 0.354 | Yes |
| LOBO PD1 | Capped validation regret | 0.50 | Patience x min_delta (absolute-count) | 26.25 | 0.625 | Yes |
| LOBO PD1 | Capped validation regret | 0.50 | Patience x min_delta (wide absolute-count) | 26.25 | 0.625 | Yes |
| LOBO PD1 | Capped validation regret | 0.50 | Patience x min_delta (matched-count) | 27.33 | 1.117 | Yes |
| LOBO PD1 | Capped validation regret | 0.50 | Patience x min_delta (fraction-only) | 38.66 | 0.385 | No |
| LOBO PD1 | Capped validation regret | 0.50 | Patience x min_delta (expanded) | 38.66 | 0.385 | No |
| LOBO PD1 | Capped validation regret | 0.50 | Fixed-fraction stop | 18.03 | 0.738 | Yes |
| LOBO PD1 | Capped validation regret | 0.75 | Patience x min_delta (absolute-count) | 43.22 | 1.597 | Yes |
| LOBO PD1 | Capped validation regret | 0.75 | Patience x min_delta (wide absolute-count) | 43.22 | 1.597 | Yes |
| LOBO PD1 | Capped validation regret | 0.75 | Patience x min_delta (matched-count) | 43.22 | 1.597 | Yes |
| LOBO PD1 | Capped validation regret | 0.75 | Patience x min_delta (fraction-only) | 42.63 | 0.512 | No |
| LOBO PD1 | Capped validation regret | 0.75 | Patience x min_delta (expanded) | 42.63 | 0.512 | No |
| LOBO PD1 | Capped validation regret | 0.75 | Fixed-fraction stop | 18.03 | 0.738 | No |
| LOBO own v2 | Capped validation regret | 0.25 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO own v2 | Capped validation regret | 0.25 | Patience x min_delta (wide absolute-count) | 0.00 | 0.000 | No |
| LOBO own v2 | Capped validation regret | 0.25 | Patience x min_delta (matched-count) | 1.30 | 0.000 | No |
| LOBO own v2 | Capped validation regret | 0.25 | Patience x min_delta (fraction-only) | 23.73 | 0.005 | No |
| LOBO own v2 | Capped validation regret | 0.25 | Patience x min_delta (expanded) | 23.73 | 0.005 | No |
| LOBO own v2 | Capped validation regret | 0.25 | Fixed-fraction stop | 10.00 | 1.039 | Yes |
| LOBO own v2 | Capped validation regret | 0.50 | Patience x min_delta (absolute-count) | 14.97 | 0.000 | No |
| LOBO own v2 | Capped validation regret | 0.50 | Patience x min_delta (wide absolute-count) | 14.97 | 0.000 | No |
| LOBO own v2 | Capped validation regret | 0.50 | Patience x min_delta (matched-count) | 10.19 | 0.000 | No |
| LOBO own v2 | Capped validation regret | 0.50 | Patience x min_delta (fraction-only) | 29.83 | 0.066 | No |
| LOBO own v2 | Capped validation regret | 0.50 | Patience x min_delta (expanded) | 29.83 | 0.066 | No |
| LOBO own v2 | Capped validation regret | 0.50 | Fixed-fraction stop | 20.00 | 2.130 | Yes |
| LOBO own v2 | Capped validation regret | 0.75 | Patience x min_delta (absolute-count) | 19.32 | 0.004 | No |
| LOBO own v2 | Capped validation regret | 0.75 | Patience x min_delta (wide absolute-count) | 19.32 | 0.004 | No |
| LOBO own v2 | Capped validation regret | 0.75 | Patience x min_delta (matched-count) | 19.32 | 0.004 | No |
| LOBO own v2 | Capped validation regret | 0.75 | Patience x min_delta (fraction-only) | 34.03 | 0.244 | No |
| LOBO own v2 | Capped validation regret | 0.75 | Patience x min_delta (expanded) | 34.03 | 0.244 | No |
| LOBO own v2 | Capped validation regret | 0.75 | Fixed-fraction stop | 20.00 | 2.130 | Yes |
| Pooled | Capped validation regret | 0.25 | Patience x min_delta (absolute-count) | 7.52 | 0.450 | Yes |
| Pooled | Capped validation regret | 0.25 | Patience x min_delta (wide absolute-count) | 12.54 | 0.517 | Yes |
| Pooled | Capped validation regret | 0.25 | Patience x min_delta (matched-count) | 13.57 | 0.548 | Yes |
| Pooled | Capped validation regret | 0.25 | Patience x min_delta (fraction-only) | 34.85 | 0.266 | Yes |
| Pooled | Capped validation regret | 0.25 | Patience x min_delta (expanded) | 34.85 | 0.266 | Yes |
| Pooled | Capped validation regret | 0.25 | Fixed-fraction stop | 9.48 | 0.195 | No |
| Pooled | Capped validation regret | 0.50 | Patience x min_delta (absolute-count) | 20.80 | 0.574 | Yes |
| Pooled | Capped validation regret | 0.50 | Patience x min_delta (wide absolute-count) | 23.48 | 0.663 | Yes |
| Pooled | Capped validation regret | 0.50 | Patience x min_delta (matched-count) | 23.93 | 0.664 | Yes |
| Pooled | Capped validation regret | 0.50 | Patience x min_delta (fraction-only) | 42.00 | 0.569 | Yes |
| Pooled | Capped validation regret | 0.50 | Patience x min_delta (expanded) | 42.00 | 0.569 | Yes |
| Pooled | Capped validation regret | 0.50 | Fixed-fraction stop | 13.78 | 0.404 | No |
| Pooled | Capped validation regret | 0.75 | Patience x min_delta (absolute-count) | 34.35 | 0.844 | Yes |
| Pooled | Capped validation regret | 0.75 | Patience x min_delta (wide absolute-count) | 34.35 | 0.844 | Yes |
| Pooled | Capped validation regret | 0.75 | Patience x min_delta (matched-count) | 34.29 | 0.829 | Yes |
| Pooled | Capped validation regret | 0.75 | Patience x min_delta (fraction-only) | 47.30 | 0.723 | No |
| Pooled | Capped validation regret | 0.75 | Patience x min_delta (expanded) | 47.30 | 0.723 | No |
| Pooled | Capped validation regret | 0.75 | Fixed-fraction stop | 21.76 | 0.622 | No |
| LOBO LCBench | Premature-stop rate | 1.25 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Premature-stop rate | 1.25 | Patience x min_delta (wide absolute-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Premature-stop rate | 1.25 | Patience x min_delta (matched-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Premature-stop rate | 1.25 | Patience x min_delta (fraction-only) | 16.57 | 0.114 | No |
| LOBO LCBench | Premature-stop rate | 1.25 | Patience x min_delta (expanded) | 16.57 | 0.114 | No |
| LOBO LCBench | Premature-stop rate | 1.25 | Fixed-fraction stop | 0.00 | 0.000 | No |
| LOBO LCBench | Premature-stop rate | 2.50 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Premature-stop rate | 2.50 | Patience x min_delta (wide absolute-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Premature-stop rate | 2.50 | Patience x min_delta (matched-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Premature-stop rate | 2.50 | Patience x min_delta (fraction-only) | 30.66 | 0.571 | No |
| LOBO LCBench | Premature-stop rate | 2.50 | Patience x min_delta (expanded) | 30.66 | 0.571 | No |
| LOBO LCBench | Premature-stop rate | 2.50 | Fixed-fraction stop | 0.00 | 0.000 | No |
| LOBO LCBench | Premature-stop rate | 3.75 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Premature-stop rate | 3.75 | Patience x min_delta (wide absolute-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Premature-stop rate | 3.75 | Patience x min_delta (matched-count) | 0.00 | 0.000 | No |
| LOBO LCBench | Premature-stop rate | 3.75 | Patience x min_delta (fraction-only) | 30.25 | 1.114 | No |
| LOBO LCBench | Premature-stop rate | 3.75 | Patience x min_delta (expanded) | 30.25 | 1.114 | No |
| LOBO LCBench | Premature-stop rate | 3.75 | Fixed-fraction stop | 0.00 | 0.000 | No |
| LOBO PD1 | Premature-stop rate | 1.25 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO PD1 | Premature-stop rate | 1.25 | Patience x min_delta (wide absolute-count) | 10.89 | 4.578 | Yes |
| LOBO PD1 | Premature-stop rate | 1.25 | Patience x min_delta (matched-count) | 10.89 | 4.578 | Yes |
| LOBO PD1 | Premature-stop rate | 1.25 | Patience x min_delta (fraction-only) | 28.29 | 1.574 | Yes |
| LOBO PD1 | Premature-stop rate | 1.25 | Patience x min_delta (expanded) | 28.29 | 1.574 | Yes |
| LOBO PD1 | Premature-stop rate | 1.25 | Fixed-fraction stop | 0.00 | 0.000 | No |
| LOBO PD1 | Premature-stop rate | 2.50 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO PD1 | Premature-stop rate | 2.50 | Patience x min_delta (wide absolute-count) | 15.56 | 9.013 | Yes |
| LOBO PD1 | Premature-stop rate | 2.50 | Patience x min_delta (matched-count) | 14.44 | 6.724 | Yes |
| LOBO PD1 | Premature-stop rate | 2.50 | Patience x min_delta (fraction-only) | 37.09 | 3.934 | Yes |
| LOBO PD1 | Premature-stop rate | 2.50 | Patience x min_delta (expanded) | 37.09 | 3.934 | Yes |
| LOBO PD1 | Premature-stop rate | 2.50 | Fixed-fraction stop | 8.05 | 5.508 | Yes |
| LOBO PD1 | Premature-stop rate | 3.75 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO PD1 | Premature-stop rate | 3.75 | Patience x min_delta (wide absolute-count) | 19.30 | 8.083 | Yes |
| LOBO PD1 | Premature-stop rate | 3.75 | Patience x min_delta (matched-count) | 20.11 | 10.658 | Yes |
| LOBO PD1 | Premature-stop rate | 3.75 | Patience x min_delta (fraction-only) | 38.66 | 4.363 | Yes |
| LOBO PD1 | Premature-stop rate | 3.75 | Patience x min_delta (expanded) | 38.66 | 4.363 | Yes |
| LOBO PD1 | Premature-stop rate | 3.75 | Fixed-fraction stop | 8.05 | 5.508 | Yes |
| LOBO own v2 | Premature-stop rate | 1.25 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 1.25 | Patience x min_delta (wide absolute-count) | 0.00 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 1.25 | Patience x min_delta (matched-count) | 0.00 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 1.25 | Patience x min_delta (fraction-only) | 18.91 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 1.25 | Patience x min_delta (expanded) | 18.91 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 1.25 | Fixed-fraction stop | 0.00 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 2.50 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 2.50 | Patience x min_delta (wide absolute-count) | 0.00 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 2.50 | Patience x min_delta (matched-count) | 0.00 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 2.50 | Patience x min_delta (fraction-only) | 23.73 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 2.50 | Patience x min_delta (expanded) | 23.73 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 2.50 | Fixed-fraction stop | 10.00 | 17.361 | Yes |
| LOBO own v2 | Premature-stop rate | 3.75 | Patience x min_delta (absolute-count) | 0.00 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 3.75 | Patience x min_delta (wide absolute-count) | 6.65 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 3.75 | Patience x min_delta (matched-count) | 6.65 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 3.75 | Patience x min_delta (fraction-only) | 26.63 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 3.75 | Patience x min_delta (expanded) | 26.63 | 0.000 | No |
| LOBO own v2 | Premature-stop rate | 3.75 | Fixed-fraction stop | 10.00 | 17.361 | Yes |
| Pooled | Premature-stop rate | 1.25 | Patience x min_delta (absolute-count) | 5.91 | 4.292 | Yes |
| Pooled | Premature-stop rate | 1.25 | Patience x min_delta (wide absolute-count) | 7.73 | 4.960 | Yes |
| Pooled | Premature-stop rate | 1.25 | Patience x min_delta (matched-count) | 7.88 | 5.456 | Yes |
| Pooled | Premature-stop rate | 1.25 | Patience x min_delta (fraction-only) | 28.09 | 1.564 | Yes |
| Pooled | Premature-stop rate | 1.25 | Patience x min_delta (expanded) | 28.09 | 1.564 | Yes |
| Pooled | Premature-stop rate | 1.25 | Fixed-fraction stop | 0.00 | 0.000 | No |
| Pooled | Premature-stop rate | 2.50 | Patience x min_delta (absolute-count) | 7.62 | 5.055 | Yes |
| Pooled | Premature-stop rate | 2.50 | Patience x min_delta (wide absolute-count) | 11.49 | 5.570 | Yes |
| Pooled | Premature-stop rate | 2.50 | Patience x min_delta (matched-count) | 12.22 | 5.647 | Yes |
| Pooled | Premature-stop rate | 2.50 | Patience x min_delta (fraction-only) | 34.85 | 2.766 | Yes |
| Pooled | Premature-stop rate | 2.50 | Patience x min_delta (expanded) | 34.85 | 2.766 | Yes |
| Pooled | Premature-stop rate | 2.50 | Fixed-fraction stop | 4.17 | 2.137 | No |
| Pooled | Premature-stop rate | 3.75 | Patience x min_delta (absolute-count) | 8.61 | 5.208 | Yes |
| Pooled | Premature-stop rate | 3.75 | Patience x min_delta (wide absolute-count) | 16.95 | 6.066 | Yes |
| Pooled | Premature-stop rate | 3.75 | Patience x min_delta (matched-count) | 16.95 | 6.066 | Yes |
| Pooled | Premature-stop rate | 3.75 | Patience x min_delta (fraction-only) | 40.31 | 3.930 | Yes |
| Pooled | Premature-stop rate | 3.75 | Patience x min_delta (expanded) | 40.31 | 3.930 | Yes |
| Pooled | Premature-stop rate | 3.75 | Fixed-fraction stop | 11.82 | 4.559 | Yes |

- Patience x min_delta (absolute-count) exceeds the source cap in 8 of 24 cells.
- Patience x min_delta (wide absolute-count) exceeds the source cap in 12 of 24 cells.
- Patience x min_delta (matched-count) exceeds the source cap in 12 of 24 cells.
- Patience x min_delta (fraction-only) exceeds the source cap in 8 of 24 cells.
- Patience x min_delta (expanded) exceeds the source cap in 8 of 24 cells.
- Fixed-fraction stop exceeds the source cap in 10 of 24 cells.
