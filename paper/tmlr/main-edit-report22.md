# TMLR paper edit report, round 22

Applied all six items from `review-8e6afd/out.md`. No items were skipped.

1. Replayed the archived full-source patience choices at all 42 PD1 source caps. Matched-count saved more total optimizer steps at all 21 capped-regret caps and 18 of 21 premature-stop caps. Expanded-grid saved more and had higher realized risk at the three remaining caps. The results and conclusion summarize the full sweep, and Appendix Table 8 lists its 42 rows.

   | Premature-stop source cap (%) | Matched total steps saved (%) | Expanded total steps saved (%) | Matched realized risk (%) | Expanded realized risk (%) |
   |---:|---:|---:|---:|---:|
   | 1.00 | 22.94 | 24.60 | 0.572 | 1.574 |
   | 1.75 | 13.52 | 25.09 | 0.715 | 2.504 |
   | 2.25 | 31.31 | 33.50 | 3.433 | 3.934 |

2. Specified which policies enter each common-risk comparison. At the 0.25% and 0.75% realized ceilings, the best source-selected PD1 policies save 29.63% / 28.39% and 41.78% / 43.43% of total steps, respectively, in matched-count / expanded-grid order. Across all archived candidates, the corresponding pairs are 31.96% / 28.39% and 44.91% / 44.91%. The latter pair uses count 18 with a 0.5% minimum improvement. [Source-selected replay](../../experiments/results/jmlr/figures/fixedcap_resource_replay.md) and [full candidate replay](../../experiments/results/jmlr/figures/fixedcap_pd1_test_coverage.md).
3. Applied the same selected policies to 800 runs with complete finite test-accuracy trajectories. Expanded-grid realized capped regrets of 0.295% and 0.506% at source caps of 0.25% and 0.50%. Across all 1,398 retained runs, its risks at those caps were 0.244% and 0.385%. On the test-covered subset, expanded-grid exceeded all three displayed premature-stop caps and matched-count met all six displayed caps. [Full sweep and subset replay](../../experiments/results/jmlr/figures/fixedcap_pd1_round22.md).
4. Clarified that replay score 95 concerns terminal improvement over the same run's best observed validation accuracy. The published LC-PFN uses confidence 0.95 against a cross-run incumbent at future epochs and normalizes the observed prefix. The local scorer passes validation-accuracy prefixes clipped to `[0,1]` directly to the model. [LC-PFN paper, Section 4.3 and Appendix A](https://arxiv.org/html/2310.20447) and [local scorer](../../experiments/jmlr/lcpfn_scores.py).
5. Clarified that the percentages in the delay and veto table count candidate selections. Recomputed the selection series in all eight archived panels from their fold choices and patience grid sizes. The denominator includes repeated selections, plain patience, and full-budget fallback. [Selection code](../../experiments/jmlr/phase2c.py).
6. Restored the source-workload qualifier in the fixed-cap test-accuracy inventory and added the round 21 and round 22 replay modules to the reproduction notes.

## Verification

- Replayed the archived candidate choices using recorded optimizer-step clocks and per-checkpoint metrics. The replay checks full-release per-run savings and realized risks against both archives before rounding. The separate round 18 test-coverage replay reproduced its archived report.
- Regenerate the round 22 report from the repository root with `.venv-p1/Scripts/python.exe -m experiments.jmlr.fixedcap_pd1_round22`.
- Numeric audit with `.venv-p1/Scripts/python.exe experiments/jmlr/verify_paper_numbers.py` reported **4,050 PASS, 0 FAIL, 0 UNMATCHED**.
- Tectonic rebuilt a **33-page PDF**. All 294 numeric cells in the appendix sweep match the replay report on PDF page 14. PDF text contains no unresolved references. The build emitted a Fontconfig diagnostic and underfull-box warnings.
- The abstract is **245 words** in TeX and in the PDF after rejoining line breaks. The opening sentence is preserved, and the sentence introducing the replay is shorter.
- Ruff and `git diff --check` passed. No commit was made.

## Files

- Updated [main.tex](main.tex), [main.pdf](main.pdf), and [verify_paper_numbers.py](../../experiments/jmlr/verify_paper_numbers.py).
- Added [fixedcap_pd1_round22.py](../../experiments/jmlr/fixedcap_pd1_round22.py), [its generated report](../../experiments/results/jmlr/figures/fixedcap_pd1_round22.md), and this edit report.
