# Held-out PD1 test coverage and full candidate replay

The release has 1,398 runs. The same archived source selections are replayed on 800 runs across 8 workloads with complete finite test-accuracy trajectories. Risks and signed test-accuracy drops weight runs equally. Positive drops mean the retained checkpoint had lower accuracy than the full-budget validation-selected checkpoint. Each row uses the risk calibrated at that source cap.

| Source risk | Cap (%) | Matched release risk (%) | Expanded release risk (%) | Matched covered risk (%) | Expanded covered risk (%) | Matched drop (pp) | Expanded drop (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Capped validation regret | 0.25 | 0.742 | 0.244 | 0.005 | 0.295 | 0.005 | 0.334 |
| Capped validation regret | 0.50 | 1.117 | 0.385 | 0.030 | 0.506 | 0.019 | 0.444 |
| Capped validation regret | 0.75 | 1.597 | 0.512 | 0.365 | 0.657 | 0.308 | 0.561 |
| Premature-stop rate | 1.25 | 4.578 | 1.574 | 0.000 | 2.375 | 0.000 | 0.221 |
| Premature-stop rate | 2.50 | 6.724 | 3.934 | 0.125 | 5.875 | 0.005 | 0.350 |
| Premature-stop rate | 3.75 | 10.658 | 4.363 | 0.250 | 6.875 | 0.009 | 0.444 |

The retrospective sweep compares all 235 matched-count and 140 expanded-grid archived candidates and includes full-budget fallback. Selection uses full-release realized capped regret and maximizes the share of total recorded optimizer steps saved, with lower risk breaking savings ties.

| Realized capped-regret ceiling (%) | Grid | Setting | Total steps saved (%) | Realized capped regret (%) |
|---:|---|---|---:|---:|
| 0.25 | matched | count 22, 0.001 relative minimum improvement | 31.96 | 0.241 |
| 0.75 | matched | count 18, 0.005 relative minimum improvement | 44.91 | 0.749 |
| 0.25 | expanded | 30.0% of budget, 0.01 relative minimum improvement | 28.39 | 0.244 |
| 0.75 | expanded | count 18, 0.005 relative minimum improvement | 44.91 | 0.749 |
