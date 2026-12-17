# Source-workload resampling on held-out LCBench

Each source mixture uses 5,000 paired draws (NumPy seed 0). Within each source release, sample its workloads with replacement, then calibrate both grids on the sampled curves using equal curve weights. Select at each fixed source cap with full-budget fallback and evaluate on the fixed LCBench curves. Report the percentage of draws above the source cap on LCBench and the percentage in which expanded-grid patience saves less than or the same as matched-count patience. These are descriptive sensitivity results conditional on the observed releases.

| Source mixture | Risk | Cap (%) | Matched above cap (%) | Expanded above cap (%) | Expanded saves less (%) | Equal savings (%) |
|---|---|---:|---:|---:|---:|---:|
| Full source mixture | Capped validation regret | 0.25 | 0.00 | 0.00 | 0.00 | 0.00 |
| Full source mixture | Capped validation regret | 0.50 | 0.00 | 0.00 | 0.00 | 0.00 |
| Full source mixture | Capped validation regret | 0.75 | 0.00 | 0.00 | 0.00 | 0.00 |
| Full source mixture | Premature-stop rate | 1.25 | 0.00 | 0.00 | 0.00 | 3.28 |
| Full source mixture | Premature-stop rate | 2.50 | 0.00 | 0.00 | 0.00 | 0.00 |
| Full source mixture | Premature-stop rate | 3.75 | 0.00 | 0.00 | 0.00 | 0.00 |
| Excluding NAS-Bench-201 | Capped validation regret | 0.25 | 0.58 | 9.86 | 2.08 | 0.28 |
| Excluding NAS-Bench-201 | Capped validation regret | 0.50 | 0.58 | 15.06 | 1.36 | 0.62 |
| Excluding NAS-Bench-201 | Capped validation regret | 0.75 | 0.56 | 7.92 | 1.72 | 0.96 |
| Excluding NAS-Bench-201 | Premature-stop rate | 1.25 | 0.60 | 5.14 | 2.16 | 1.08 |
| Excluding NAS-Bench-201 | Premature-stop rate | 2.50 | 0.44 | 11.60 | 2.26 | 0.76 |
| Excluding NAS-Bench-201 | Premature-stop rate | 3.75 | 0.28 | 2.48 | 2.38 | 0.56 |
