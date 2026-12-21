# Round 29a · Fractional warm-up control

**The frozen rule finds that budget-fraction patience does more than delay the first stop.** Warm-up recovered less than half of fraction-only savings at all six displayed LCBench caps. It saved zero at five caps and 12.00% of epochs per run at the 0.75% capped-regret source cap, where fraction-only saved 48.01%. The selected warm-up setting there was 20 evaluations, a 50% warm-up, and zero minimum improvement. Its realized capped regret was 0.0131%. Warm-up met all 42 LCBench release-average caps. This is an exploratory replay.

## PD1

On 1,398 retained runs, warm-up exceeded 13 of 21 capped-regret caps and 3 of 21 premature-stop caps. At the displayed 0.50% and 0.75% capped-regret source caps, it saved 29.47% and 41.15% of optimizer steps per run and 37.07% and 55.71% of total steps. Realized capped regret was 0.8060% and 1.4573%, respectively. At the 3.75% premature-stop cap, it saved 12.86% per run and 17.46% of total steps at 0.8584% realized risk. It used the full budget at the other three displayed caps. Applying the same choices to the 800 test-covered runs met all six displayed caps.

## Common realized capped-regret ceilings

At LCBench's 0.005% ceiling, the highest mean per-run savings were 0% for warm-up, fraction-only and expanded-grid, and 9.99% for both matched-count menus. The archive-only checks confirm the reviewer's values using the same retrospective selection across 21 source-calibrated operating points.

| LCBench policy | Mean epochs saved per run (%) | Realized risk (%) | Source cap (%) | Decision cadence |
|---|---:|---:|---:|---|
| Wide fixed-count patience | 11.70 | 0.002818 | 0.95 | Every logged evaluation |
| Additive EBM | 13.85 | 0.004887 | 0.50 and 0.55, tied | Every two logged evaluations from evaluation 4, before the final evaluation |

At PD1's 0.25% ceiling, mean per-run savings were 0% for warm-up, 9.33% for source-only matched-count, 9.49% for archive-wide matched-count, and 33.41% for both fraction-based policies. Optimizing total-step savings separately at the same ceiling gave 0%, 24.99%, 29.63%, and 28.39%, respectively.

## Verification

The dense replay reproduced all four comparators' settings, mean savings, and realized risks exactly at all 42 caps on each target. At the six displayed LCBench caps, both fractional policies saved 16.57–48.01% versus 0–7.00% for both matched-count menus. The PD1 capped-regret and premature-stop exceedances were 5/21 and 17/21 for each fractional policy, 19/21 and 16/21 for source-only matched-count, and 20/21 and 19/21 for archive-wide matched-count. Zero warm-up matched plain patience stops for all 100 count/delta settings on all 5,242 runs.

Run `python -m experiments.jmlr.warmup_replay` from the repository root. The replay ran with one worker and one numerical-library thread. The input-fingerprinted checkpoints resume completed comparator and warm-up stages independently. There were zero deviations from the frozen plan. [Frozen plan](warmup-plan.md)

- [Replay code](../../experiments/jmlr/warmup_replay.py)
- [Full results](../../experiments/results/jmlr/warmup_replay.json)
- [Tables and interpretation](../../experiments/results/jmlr/figures/warmup_replay.md)
