# Frozen plan: fixed-count patience with a fractional warm-up

Written and committed before any warm-up result was computed. Any change goes in a dated "Deviations" section below, with its reason.

## Question
Does budget-fraction patience help only because it delays the earliest possible stop? The control keeps patience in logged evaluations but forbids stopping before a fixed fraction of the planned budget.

## Policy
Warm-up count patience: stop at the first logged evaluation t such that (i) the patience-k, minimum-improvement-delta condition holds at t, and (ii) t is at or after evaluation ceil(w * T), where T is the run's planned evaluation count. Otherwise run the full budget. This differs from the existing fixed-delay control, which adds a delay after the patience stop.

## Menu (fixed in advance)
- k in 1..20 (the fixed counts of the expanded grid). This menu is source-only by construction, because it does not depend on any horizon.
- w in {0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5}.
- delta: the same five minimum-improvement values as every other policy.
- 20 x 7 x 5 = 700 settings, selected on source curves with the same selection rule.

## Comparators (unchanged)
Fraction-only, expanded-grid, source-only matched-count (primary) and archive-wide matched-count (sensitivity).

## Data, splits and metrics
As in the primary replay: full source mixture, curve-weighted calibration, full-budget fallback, LOBO targets LCBench and PD1 (1,398 retained runs; 800 test-covered subset); 21 caps per risk; six displayed caps; capped regret and premature-stop rate.
Outputs: per-run savings at the six displayed caps; cap exceedances out of 21 per risk; PD1 total-step savings (secondary); mean per-run savings at the retrospective common realized-risk ceilings already reported (LCBench 0.005% capped regret; PD1 0.25% capped regret).

## Interpretation rule (fixed in advance)
- On LCBench at the six displayed caps, if warm-up count patience reaches at least 80% of the fraction-only mean per-run savings at every cap while also meeting the release-average cap, then delaying the earliest stop explains most of the fractional advantage. The paper will say so and reframe.
- If it reaches less than 50% at a majority of the caps, the fraction does more than delay the first stop.
- Between 50% and 80%: report it as a partial explanation.
- All results are reported either way. The study is exploratory.

## Deviations
(none yet)
