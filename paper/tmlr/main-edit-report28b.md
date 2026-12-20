# Round 28b · Within-trace thinning

**Verdict.** Cadence alone does not explain the LCBench savings ordering under the frozen rule. Fraction-only and expanded-grid patience each saved more original epochs per run than archive-wide matched-count patience at all six displayed caps at strides 1, 2, and 4. The largest stride-4 gap reduction was 15.10%, from 36.76 to 31.21 percentage points at the 0.50% capped-regret cap. No comparison crossed the 50% threshold. The source-only matched-count menu gave identical LCBench results. This exploratory replay held the planned training horizons and training schedules fixed.

## Replay

The replay used the 5,242 original runs, the full source mixture, and the archived leave-one-benchmark-out splits. LCBench held out 3,500 curves and PD1 held out 1,398. The run covered stride 1, both offsets of stride 2, and all four offsets of stride 4. Each trace retained its final evaluation. Both matched-count menus were fixed to their dense-trace candidate lists. Fractional candidates converted their fractions to counts on each thinned trace.

Calibration used curve-weighted source risk relative to the best evaluation observable at that stride and offset, and used the full-budget fallback. The replay then scored the same selections against both the dense and observable target minima. Savings used the original logged epoch indices on LCBench and optimizer steps on PD1. PD1 total-step savings weighted runs by their terminal step counts. The report compares offset-averaged target risk with the source caps and counts setting changes within offset before averaging those counts.

Before running any thinned condition, the module verified exact agreement with the archive for the three primary policies' selections, per-run savings, and realized risks at all 42 caps on each target. The six LCBench savings ranged from 16.57–48.01% for both fractional policies and 0–7.00% for matched-count. On PD1, the capped-regret and premature-stop exceedances were 5/21 and 17/21 for both fractional policies and 20/21 and 19/21 for matched-count.

## Thinned results

| Stride | LCBench fractional savings at displayed caps (%) | LCBench matched-count savings at displayed caps (%) |
|---:|---:|---:|
| 1 | 16.57–48.01 | 0.00–7.00 |
| 2 | 15.00–44.01 | 0.00–5.83 |
| 4 | 17.97–37.53 | 0.00–1.96 |

Thinning changed the selected setting or fallback at all 21 caps for each risk at stride 4 and every offset for matched-count on LCBench. Against the dense minimum, both fractional policies exceeded 9/21 capped-regret and 21/21 premature-stop caps at stride 4. Both matched-count menus exceeded 7/21 and 17/21, respectively. Every LCBench policy met all 42 stride-4 caps against the observable minimum. On PD1, every policy exceeded all 42 caps against the dense minimum at strides 2 and 4. At stride 4 against the observable minimum, fraction-only exceeded 1/21 capped-regret and 8/21 premature-stop caps, and expanded-grid exceeded 3/21 and 8/21.

## Reproduction and deviations

Run `python -m experiments.jmlr.thinning_replay` from the repository root. The default ignored cache holds one completed entry per stride and offset. Results resume when the data, archive, and replay fingerprints agree. The study ran in one process with a single numerical-library thread and stayed under 1 GiB peak working set.

There were no deviations from the frozen plan. [Frozen plan](thinning-plan.md)

- [Generated report with all three pre-stated outputs](../../experiments/results/jmlr/figures/thinning_replay.md)
- [Per-offset and offset-averaged results](../../experiments/results/jmlr/thinning_replay.json)
