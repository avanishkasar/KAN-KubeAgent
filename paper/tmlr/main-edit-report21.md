# TMLR main edit report 21

Review baseline e673aca. The ledger quotes the TeX for each added, replaced, or removed sentence. Appendix moves are listed separately. All tabular environments and their cells match the baseline.

## Evidence by review item

- **1. PD1 scope.** The six displayed rows in the [step-savings report](../../experiments/results/jmlr/figures/fixedcap_pd1_steps.md) use the full-source paired archives. They establish both displayed orderings. The archives and conversion audit agree on 1,398 retained runs. For the omitted cap, [the new replay](../../experiments/results/jmlr/figures/fixedcap_pd1_round21.md) uses the archived selected settings and sums avoided and terminal optimizer steps from the raw traces. The equal-run savings and realized risks agree with the archive before rounding. Matched-count uses count 40 with zero minimum improvement. Expanded-grid uses fraction 0.30 with a 0.5% minimum improvement.
- **2. GL/UP.** [The replay](../../experiments/jmlr/phase2c.py#L195) evaluates the deterministic candidate outcomes on the outer split's source curves. Its source-risk function applies the per-metric eligibility mask. Cross-fitting is in the learned-score fitting path. The Prechelt JSON's candidate list agrees with the nine GL thresholds and the 7-by-4 UP grid in code.
- **3. LC-PFN.** [The scorer](../../experiments/jmlr/lcpfn_scores.py#L68) clips to the interval from 0 to 1 and feeds the accuracy prefix to the model. Adriaensen et al. apply prefix normalization to accuracy curves as well as loss curves. The signed contrasts come from the historical absolute-count and expanded-grid LC-PFN JSONs, respectively. [Published normalization, Appendix A](https://papers.nips.cc/paper/2023/file/3f1a5e8bfcc3005724d246abe454c1e5-Paper-Conference.pdf#page=13)
- **4. Bootstrap.** The [dataset bootstrap](../../experiments/jmlr/fixedcap_pd1_dataset_bootstrap.py) groups the 14 PD1 workloads into nine datasets using the conversion audit, preserves run weights, and takes the 2.5th and 97.5th percentiles over the paired draws. The regenerated intervals agree with the [archived report](../../experiments/results/jmlr/figures/fixedcap_pd1_dataset_bootstrap.md).
- **5. Comparator.** Rounding the eight archived fractions over all evaluation horizons in the cohort JSON yields exactly the 47 counts in the matched-count archive and in the replay grid. The calibrator selects one eligible setting per split and cap, with full-budget fallback as already specified in Methods.
- **6. WMT and cadence.** Data inventories and checkpoint code confirm variation in horizons and cadence. The expanded-grid WMT-exclusion JSON and the full-source delay/veto JSON support the four rounded differences. Applying the source fold assignment before and after dropping WMT changes the fold of the retained UniRef50 workload in LOBO LCBench.
- **7. Secondary outcomes.** The fixed-10% JSON and replay agree on the single fraction, zero minimum improvement, and full-budget fallback. The seven-feature and delay-control JSONs give the 3.7- and 7.6-point mean-validation-regret gains on LOBO LCBench, with both vetoes at zero. [Truong et al., Appendix C.3](https://arxiv.org/html/2610.09287v2#A3.SS3)
- **8. Delay and veto counts.** Recomputing the archived selection-usage arrays from the stored choices reproduces the JSON. Each split and cap contributes one choice for these controls, including repeated choices and the full-budget fallback index.
- **9. Page trim.** The detailed controls and module inventory moved to the appendix, with the wording changes documented below. The held-out LCBench synopsis uses the archived six-cap grid and dense-deadline replay.

## Sentence ledger

### Abstract

Previous

```tex
At all six displayed PD1 caps, matched-count patience saved more total optimizer steps.
Expanded-grid patience had lower release-wide risk.
On runs with complete test-accuracy trajectories, it had higher risk and larger accuracy drops than matched-count patience.
```

Revised

```tex
At the six displayed PD1 source caps, matched-count patience saved more total optimizer steps, and expanded-grid patience had lower mean validation risk across the 1,398 retained runs.
On test-covered PD1 runs, expanded-grid had higher risk and larger accuracy drops than matched-count.
```

### Abstract

Previous

```tex
Replay assumes a known horizon and logging schedule.
We designed the grid comparisons after inspecting earlier target results.
```

Revised

```tex
Replay assumes known horizons and logging schedules.
Grid comparisons followed inspection of target results.
```

### Introduction

Previous

```tex
The benchmarks vary in both planned horizon and evaluation cadence.
```

Revised

```tex
Planned horizon and logging cadence vary together across releases, so this replay cannot isolate their separate effects.
```

### Methods, patience grids

Added

```tex
Fraction-only patience uses the eight budget fractions.
Matched-count patience uses the 47 distinct fixed counts those fractions induce across all archived evaluation horizons, including target horizons.
Within an outer split, calibration selects a count or fraction and its minimum-improvement threshold per source cap.
```

### PD1 omitted source cap

Added

```tex
At the 1.75\% premature-stop source cap, expanded-grid patience saves 25.09\% of total steps versus 13.52\% for matched-count patience, with realized premature-stop rates of 2.504\% and 0.715\%, respectively.
```

### PD1 dataset-bootstrap intervals

Previous

```tex
Grouping PD1 workloads by dataset results in savings intervals that include zero at the 1.25\% and 3.75\% source caps (Table~\ref{tab:pd1-dataset-bootstrap}).
```

Revised

```tex
For the expanded-minus-matched difference in mean per-run step savings, resampling PD1's nine datasets gives 95\% intervals of [\(-1.37\), 34.64] and [\(-4.25\), 39.52] percentage points at the 1.25\% and 3.75\% premature-stop source caps, respectively (Table~\ref{tab:pd1-dataset-bootstrap}).
```

### Conclusion, PD1 scope

Previous

```tex
Expanded-grid patience had lower release-wide risk at those caps.
```

Revised

```tex
Expanded-grid patience had lower mean validation risk across the retained runs at those caps.
```

### GL/UP body text

Previous

```tex
We compare expanded-grid patience with the adapted generalization-loss (GL) and successive-increase (UP) rules of \citet{prechelt1998} under the same cross-fitted (\(K=3\)) protocol with full-budget fallback.
Source calibration jointly considers 9 generalization-loss (GL) thresholds and 28 successive-increase (UP) settings in a single candidate family.
```

Revised

```tex
We compare expanded-grid patience with the adapted generalization-loss (GL) and successive-increase (UP) rules of \citet{prechelt1998} with full-budget fallback.
Within each outer split, source calibration selects among 9 GL thresholds and 28 UP settings in a single candidate family using all eligible source curves.
Cross-fitting applies only to the learned gate scores.
```

### Detailed comparison callouts

Previous

```tex
Tables~\ref{tab:lowo-own-v2}, \ref{tab:lowo-lcbench}, and \ref{tab:lowo-pd1} give the LOWO results.
Tables~\ref{tab:lobo-own-v2}, \ref{tab:lobo-lcbench}, \ref{tab:lobo-pd1}, and \ref{tab:lobo-nasbench201} give the LOBO results, and Table~\ref{tab:pooled} gives the pooled results.
```

### Seven-feature KAN secondary outcome

Previous

```tex
For mean validation regret, the seven-feature KAN gains 3.7 percentage points in frontier area over a zero-savings expanded-grid patience frontier on LOBO LCBench.
```

Revised

```tex
For the secondary mean-validation-regret outcome, the seven-feature KAN gains 3.7 percentage points in frontier area over a zero-savings expanded-grid patience frontier on LOBO LCBench.
```

### Fixed-delay secondary outcome

Previous

```tex
On LOBO LCBench, fixed delay gains \(7.6\) percentage points in frontier area for mean validation regret over expanded-grid patience, and both vetoes gain \(0.0\).
```

Revised

```tex
For the secondary mean-validation-regret outcome on LOBO LCBench, fixed delay gains \(7.6\) percentage points in frontier area over expanded-grid patience, and both vetoes gain \(0.0\).
```

### WMT exclusion

Previous

```tex
On LOBO LCBench, removing WMT reduces the KAN veto's frontier-area difference for capped regret from \(+2.2\) to \(+0.0\) percentage points.
For the premature-stop rate, the difference falls from \(+4.4\) to \(+0.2\) percentage points.
```

Revised

```tex
In the exploratory rerun that excluded WMT and reassigned folds, the LOBO LCBench KAN veto's frontier-area differences versus expanded-grid patience changed from \(+2.2\) to \(+0.0\) percentage points for capped regret and from \(+4.4\) to \(+0.2\) for the premature-stop rate.
```

### GL/UP caption

Previous

```tex
\caption{Prechelt's adapted generalization-loss (GL) and successive validation-loss increase (UP) rules calibrated on source curves using three-fold cross-fitting and full-budget fallback.
```

Revised

```tex
\caption{Prechelt's adapted generalization-loss (GL) and successive validation-loss increase (UP) rules.
Within each outer split, calibration selects from the combined GL/UP grid using all eligible source curves, with full-budget fallback.
```

### Delay and veto caption

Previous

```tex
For evaluable risks, parentheses show the percentage of source-selected policies that use the indicated delay or veto.
We average equally over outer splits at each source cap, then over source caps.
Full-budget fallbacks stay in the denominator.
```

Revised

```tex
For evaluable risks, parentheses give the percentage of split-by-cap selections using the indicated delay or veto.
Repeated choices count each time, and full-budget fallbacks remain in the denominator.
```

### LC-PFN appendix

Previous

```tex
The implementation uses validation accuracy where available, including on PD1.
```

Revised

```tex
The implementation feeds validation accuracy clipped to \([0,1]\) directly to the model, including on PD1 where accuracy is available.
\citet[Appendix~A]{adriaensen2023} normalize each observed prefix, including accuracy curves.
```

### LC-PFN appendix

Previous

```tex
On LOBO LCBench, LC-PFN gains \(14.9\) percentage points in frontier area for capped regret and \(6.2\) percentage points for the premature-stop rate.
```

Revised

```tex
In the same absolute-count comparison, LC-PFN gains \(14.9\) percentage points in frontier area for capped regret and \(6.2\) percentage points for the premature-stop rate on LOBO LCBench.
```

### Moved grid controls and Methods definition

Previous

```tex
The fraction-only grid uses the eight budget fractions from expanded-grid patience.
```

### Moved grid controls and prior work

Previous

```tex
A third control fixes patience at 10\% of the budget with \(\delta=0\), following the precedent in Section~\ref{sec:intro}.
We use the same source calibration and fallback for this untuned setting.
```

Revised

```tex
Prior work motivates the 10\% patience fraction (Section~\ref{sec:intro}).
For this untuned control, we set \(\delta=0\) and apply our source-cap calibration with full-budget fallback.
```

### Moved matched-count definition

Previous

```tex
The matched-count grid uses the 47 absolute counts obtained by applying the fraction-only grid to every archived evaluation horizon, with the same rounding rule and \(\delta\) settings.
```

Revised

```tex
The matched-count and fraction-only grids use the same \(\delta\) settings.
```

### Moved matched-count definition

Previous

```tex
For each split and source cap, the matched-count grid selects a global count if a setting qualifies.
```

### Main-text synopsis and appendix moves

Added in the main text

```tex
On held-out LCBench with the full source mixture, fraction-only and expanded-grid patience tie at all six reported caps.
Widening the fixed-count grid or using a denser fixed-deadline grid recovers only part of the savings.
Appendix~\ref{app:historical} details these controls and the matched-count comparison.
```

Moved to Calibration and grid diagnostics. The grid descriptions, frontier and operating-point results, and their caveats appear there. The edits within the moved text are listed above.

```tex
We replay two exploratory control grids on the evaluated benchmarks with source-calibrated patience, full-budget fallback, and the same protocol for the learned gate, with \(K=3\) source folds for cross-fitting.
The wide absolute-count grid adds to counts 1--20 the counts \(25,30,40,50,60,80,100,150,200,300,500,700\), so its largest absolute count is comparable to the largest count produced by a budget fraction across all runs.
Both controls pair each setting with the same relative minimum improvements, \(\delta\in\{0\%,0.1\%,0.5\%,1\%,2\%\}\).
On LOBO LCBench, widening the absolute-count grid raises frontier areas for capped regret and the premature-stop rate from \(0.0/0.0\) to \(12.0/2.7\).
Each pair lists capped regret first and the premature-stop rate second.
The fraction-only grid reaches \(42.3/32.4\) on LOBO LCBench.
Fraction-only and expanded-grid patience have the same displayed areas on both primary risks in six of eight overlapping panels (Table~\ref{tab:controls}).
On LOWO own v2, fraction-only patience gives higher frontier areas for capped regret and the premature-stop rate than expanded-grid patience (\(33.3/27.5\) versus \(32.4/19.5\)).
On LOWO LCBench its areas are slightly lower (\(45.4/39.5\) versus \(45.6/39.9\)).
On LOBO PD1, adding the absolute-count settings yields a signed test-accuracy-drop frontier area of \(33.1\%\), compared with \(21.0\%\) for fraction-only patience.
This descriptive grid comparison uses source test trajectories for calibration and averages signed accuracy changes over the 800 target curves with complete test-accuracy trajectories.
The four-feature KAN remains ahead of wide absolute-count patience on both risks in LOBO LCBench and the pooled panel.
Prior work motivates the 10\% patience fraction (Section~\ref{sec:intro}).
For this untuned control, we set \(\delta=0\) and apply our source-cap calibration with full-budget fallback.
In most panel--risk combinations, its source risk exceeds most source caps, so selection falls back to the full budget.
Its frontier areas for capped regret and the premature-stop rate are \(0.0/0.0\) on LOBO LCBench and at most \(20.0/1.8\) in any panel (LOWO LCBench), against \(45.6/39.9\) there for expanded-grid patience.
In these replays, the untuned 10\% rule with \(\delta=0\) has lower frontier areas than patience with the budget fraction and \(\delta\) selected on source curves.
This comparison is descriptive.
The fourth control sets the stopping time before training.
It stops at evaluation \(\lceil qT\rceil\), with \(q\in\{0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7,0.8,0.9\}\) selected on source curves using the same caps and fallback.
Validation loss still determines which checkpoint is retained.
On LOBO NAS-Bench-201, fixed-deadline stopping trails expanded-grid patience on capped regret and ties on the premature-stop rate.
On LOBO LCBench, its frontier areas for capped regret and the premature-stop rate are \(9.7/0.0\) against \(42.3/32.4\).
A denser grid tests deadlines in 1\% increments from 1\% to 100\% under the same calibration and fallback.
In ascending source-cap order on LOBO LCBench, the denser grid saves 6\%, 8\%, and 14\% for capped regret and 2\%, 4\%, and 6\% for the premature-stop rate.
All six realized risks are below their caps.
On every LOBO panel, source calibration of expanded-grid patience selects a budget-fraction setting on both primary risks at each reported source cap.
Under LOWO, selections vary across outer splits, and the replay archives record the per-split choices.
The matched-count and fraction-only grids use the same \(\delta\) settings.
The matched-count and expanded grids share absolute counts.
The matched-count grid omits count 17 from the original absolute-count grid.
A calibrated fraction can assign different counts to runs of different horizons under the same setting.
On LOBO LCBench, matched-count patience yields frontier areas of \(12.0/2.7\) for capped regret and the premature-stop rate, respectively.
The corresponding areas are \(42.3/32.4\) for both fraction-only and expanded-grid patience and \(0.0/0.0\) for the original absolute-count grid.
Matched-count patience recovers less than half the fraction-only gain over the original grid on both primary risks for LOBO own v2, LOBO PD1, LOWO PD1, and the pooled panel.
On LOBO NAS-Bench-201, all patience grids tie on the premature-stop rate.
On capped regret, the matched-count and original absolute-count grids tie.
All runs share a horizon within LOWO LCBench and within LOWO own v2, so each fraction is equivalent to its rounded fixed count.
The matched-count grid also offers counts induced by other horizons.
It slightly exceeds expanded-grid patience on both primary risks on LOWO LCBench and on capped regret on LOWO own v2, where the grids tie on the premature-stop rate (Table~\ref{tab:controls}).
On held-out LCBench, budget-relative parameterization changes which policy calibration selects for a common target horizon in this retrospective replay.
The savings advantage persists on the same target curves and shrinks at each capped-regret cap after removing NAS-Bench-201 from calibration.
```

Moved to Protocol details under Reproducing fixed-cap results. The repository URL and data credits stay under Code and data availability.

Previous

```tex
The fixed-cap test-accuracy report includes the implied counts by source workload for the illustrated full-source calibration.
Table~\ref{tab:lcbench-caps} uses the workload records in \texttt{phase2c\_paired\_union.json} and \texttt{phase2c\_paired\_both.json} and their \texttt{paired\_nonb} counterparts.
The \texttt{fixedcap\_source\_bootstrap} and \texttt{fixedcap\_pd1\_steps} modules regenerate the source-workload resampling and PD1 optimizer-step savings reports, respectively.
The \texttt{fixedcap\_deadline\_grid} and \texttt{fixedcap\_common\_risk} modules regenerate the denser fixed-deadline grid and common-risk reports, respectively.
All these modules are under \texttt{experiments/jmlr}.
The \texttt{fixedcap\_resource\_replay} and \texttt{fixedcap\_pd1\_dataset\_bootstrap} modules regenerate the logged-time, common-risk PD1 step savings, and PD1 dataset-bootstrap reports.
The \texttt{fixedcap\_pd1\_test\_coverage} module regenerates the PD1 replay for runs with complete test-accuracy trajectories and full candidate sweep.
```

Revised

```tex
The fixed-cap test-accuracy report gives implied counts by workload for the illustrated full-source calibration.
Table~\ref{tab:lcbench-caps} uses workload records from \texttt{phase2c\_paired\_union.json}, \texttt{phase2c\_paired\_both.json}, and their \texttt{paired\_nonb} counterparts.
Under \texttt{experiments/jmlr}, \texttt{fixedcap\_source\_bootstrap} replays source-workload resampling, \texttt{fixedcap\_pd1\_steps} computes optimizer-step savings, and \texttt{fixedcap\_deadline\_grid} and \texttt{fixedcap\_common\_risk} reproduce the dense-deadline and common-risk results.
\texttt{fixedcap\_resource\_replay} computes logged-time and common-risk PD1 step savings, and \texttt{fixedcap\_pd1\_dataset\_bootstrap} resamples PD1 datasets.
\texttt{fixedcap\_pd1\_test\_coverage} replays PD1 runs with complete test-accuracy trajectories and the full candidate sweep.
```

The eight named comparison captions each lost the repeated sentence 'Full-budget fallback.' and the shared five-sentence caption macro. The opening of the section already states full-budget fallback. The consolidated wording and table reference follow.

```tex
Tables~\ref{tab:lowo-own-v2}--\ref{tab:pooled} give the detailed LOWO, LOBO, and pooled results.
The expanded-grid patience row gives frontier areas in percent.
Other rows give paired differences from expanded-grid patience in percentage points.
Brackets give descriptive 95\% paired bootstrap percentile intervals.
Dashes mark unavailable results.
EBM means explainable boosting model, and KAN means Kolmogorov--Arnold network.
```

- Leave-one-workload-out locally recorded cohort (own v2).

- Leave-one-workload-out Learning Curve Benchmark (LCBench).

- Leave-one-workload-out Neural Net Tuning Dataset (PD1).

- Leave-one-benchmark-out locally recorded cohort (own v2).

- Leave-one-benchmark-out Learning Curve Benchmark (LCBench).

- Leave-one-benchmark-out Neural Net Tuning Dataset (PD1).

- Leave-one-benchmark-out NAS-Bench-201.

- Workload-disjoint pooled splits with all releases as the target cohort.

The explicit page break before Detailed source-calibrated comparisons was removed.

## Verification

- The numerical verifier reported **3,684 PASS, 0 FAIL, 0 UNMATCHED**. Ruff and `git diff --check` passed.
- The abstract has **249 words**, counted by whitespace in the TeX and confirmed in the PDF after rejoining line-broken words.
- Tectonic rebuilt the **32-page PDF**. The conclusion starts on PDF page 10, ahead of page 11 in the baseline. The appendix starts on page 13, ahead of page 14. The total page count stayed at 32, with a short continuation of Protocol details on the last page.
- The rebuilt PDF displays the five omitted-cap values, and visual checks covered the revised abstract, PD1 results, appendix comparisons, and Protocol details. Tectonic emitted a Fontconfig diagnostic and underfull-box warnings.
- All review items were applied. The appendix comparison tables retain their original cells. No commit was made.

## Files

- Updated [main.tex](main.tex), [main.pdf](main.pdf), and [verify_paper_numbers.py](../../experiments/jmlr/verify_paper_numbers.py).
- Added [fixedcap_pd1_round21.py](../../experiments/jmlr/fixedcap_pd1_round21.py), [its generated report](../../experiments/results/jmlr/figures/fixedcap_pd1_round21.md), and this edit report.
