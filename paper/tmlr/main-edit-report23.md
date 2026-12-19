# TMLR paper edit report, round 23

Applied review items 1–4. Item 5 was skipped as requested.

1. Verified the PD1 cap-exceedance counts by comparing unrounded held-out risk with each source cap in the Round 22 replay. The replay applies the archived source-selected policies with full-budget fallback to all 1,398 retained PD1 runs. The manuscript also identifies the pointwise intervals as differences in mean per-run step savings at the three displayed capped-regret caps and describes the total-step comparisons as descriptive. [PD1 sweep](../../experiments/results/jmlr/figures/fixedcap_pd1_round22.md)

   | Risk | Source caps | Matched-count exceedances | Expanded-grid exceedances |
   |---|---:|---:|---:|
   | Capped validation regret | 21 | 20 | 5 |
   | Premature-stop rate | 21 | 19 | 17 |

2. Specified that the PD1 test-accuracy analysis applies the same source-selected policies to the 800 runs from eight image-classification workloads with complete test-accuracy trajectories. Expanded-grid patience has higher realized validation risk and larger mean test-accuracy drops at all six displayed caps on this subset. [PD1 test coverage](../../experiments/results/jmlr/figures/fixedcap_pd1_test_coverage.md)
3. Clarified in the abstract that the tightest reported LCBench capped-regret result comes from retrospective selection among source-calibrated policies using realized LCBench risk.
4. Verified the LC-PFN scorer's `range(FIRST, T, EVERY)` with `FIRST = 4` and `EVERY = 2`. The checks occur after evaluations 4, 6, 8, and so on, strictly before the final evaluation. The candidate score threshold of 95 corresponds to a predicted terminal improvement probability of at most 0.05 against the run's best observed validation accuracy. [LC-PFN scorer](../../experiments/jmlr/lcpfn_scores.py)

## Verification

- `.venv-p1/Scripts/python.exe experiments/jmlr/verify_paper_numbers.py` reported **4,063 PASS, 0 FAIL, 0 UNMATCHED**. The audit derives the cap counts from the unrounded replay and checks the test subset size, pointwise intervals, and LC-PFN cadence and threshold.
- Tectonic rebuilt [main.pdf](main.pdf) at **33 pages**. The PDF text has no unresolved reference markers. The build emitted a Fontconfig diagnostic and underfull-box warnings.
- The abstract has **250 words** in both the TeX source and the extracted PDF text after rejoining line-break hyphenation.
- Ruff and `git diff --check` passed. No commit was made.

## Files

- Updated [main.tex](main.tex), [main.pdf](main.pdf), and [verify_paper_numbers.py](../../experiments/jmlr/verify_paper_numbers.py).
- Added this edit report.
