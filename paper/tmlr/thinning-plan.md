# Frozen plan: within-trace logging-cadence (thinning) study

Written and committed before any thinning result was computed. Any later change to this plan is listed in a dated "Deviations" section below, with its reason.

## Question
On the same recorded curves, does logging cadence alone change which patience policy source calibration selects, and how the policies trade savings against realized risk? This separates cadence from benchmark identity. It does not vary the planned training horizon, because that would need new training runs: the learning-rate schedule depends on the horizon.

## Data
- Same cohorts, source mixtures and LOBO splits as the primary replay (full source mixture, curve-weighted calibration, full-budget fallback).
- Primary target: held-out LCBench. Secondary target: held-out PD1 (1,398 retained runs).

## Thinning
- Strides s in {2, 4}. Stride 1 (the original traces) is the reference.
- Offsets: every offset o in {0, ..., s-1}. Results are averaged over offsets with equal weight. Per-offset values go in the archive.
- The thinned trace keeps evaluations o, o+s, o+2s, ... and always keeps the final recorded evaluation.
- Thinning is applied to source and target curves alike. Calibration runs on the thinned source curves.

## Policies (menus frozen as in the primary replay)
1. Matched-count patience, with the archive-wide menu (primary) and the source-only menu (sensitivity). Counts are in logged evaluations of the thinned trace.
2. Fraction-only patience: fraction of the thinned trace's evaluation count.
3. Expanded-grid patience: counts 1-20 plus the same fractions.
All with the same five minimum-improvement values.

## Metrics
- Capped regret (clipped at 10%) and premature-stop rate (regret above 2%), with two references:
  (a) the best validation loss on the dense (stride 1) trace (primary);
  (b) the best validation loss observable on the thinned trace.
- Savings: mean per-run share of logged epochs (LCBench) or optimizer steps (PD1) saved. PD1 total-step savings are reported as secondary.
- Caps: the same 21 caps per risk as the primary replay (capped regret 0-1%, premature stop 0-5%). Headline: the six displayed caps (25%, 50%, 75% of each range).

## Pre-stated outputs
For each stride, target and risk: (i) how many of the 21 caps are exceeded on the target, per policy; (ii) mean per-run savings at the six displayed caps; (iii) how many selected settings change relative to stride 1.

## Interpretation rule (fixed in advance)
- If the savings ordering between fraction-based and matched-count patience at the six displayed LCBench caps is the same at strides 1, 2 and 4, cadence alone does not explain it.
- If the ordering flips or the gap shrinks by more than half at stride 4, cadence is a plausible contributor. The paper will say so and not claim a horizon effect.
- Either result is reported. The study is exploratory, since the primary results were already seen.

## Deviations
(none yet)
