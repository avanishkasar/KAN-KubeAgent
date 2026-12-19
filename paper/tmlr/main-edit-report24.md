# TMLR manuscript edit report, round 24

The title and PDF metadata now read **Budget-Relative Patience for Early Stopping: Savings on LCBench, Cap Failures on PD1**. The abstract, introduction, and conclusion present the LCBench savings and the limits of transfer to PD1 together.

## Policy selection check

Fraction-only and expanded-grid patience chose identical settings or full-budget fallback at every primary source cap on held-out PD1 and held-out LCBench under the two LCBench calibration mixtures. Other reported panels produced different selections. The manuscript therefore keeps the two policy names and Table 24. The identity statement in Results and the PD1 sweep caption applies to the two primary risks.

The table counts **different selections / split-by-cap comparisons** under full-budget fallback. Each comparison uses the selected count or fraction and its minimum-improvement threshold, or an explicit fallback. Candidate slot numbers belong to different grids and cannot be compared directly.

| Source mixture and target panel | Capped regret | Premature-stop rate |
|---|---:|---:|
| Full, LOBO PD1 (1,398 retained runs) | 0/21 | 0/21 |
| Full, LOBO LCBench | 0/21 | 0/21 |
| Excluding NAS-Bench-201, LOBO LCBench | 0/21 | 0/21 |
| Full, LOBO own v2 | 0/21 | 0/21 |
| Full, LOBO NAS-Bench-201 | 0/21 | 0/21 |
| Full, LOWO own v2 | 81/84 | 84/84 |
| Full, LOWO LCBench | 700/735 | 665/735 |
| Full, LOWO PD1 | 0/294 | 0/294 |
| Full, pooled | 0/105 | 0/105 |

Replaying source calibration on the full-source traces independently reproduced all 5,208 primary-risk settings or fallbacks across the two policies and eight panels. We decoded every archived patience choice in `phase2c_relonly.json` and `phase2c_cf3_relpat.json` and cross-checked the four overlapping panels against `phase2c_paired_both.json`. For example, on the first positive capped-regret cap of the LOWO LCBench APSFailure split, expanded-grid chose 20 evaluations and fraction-only chose 40% of the budget, each with a 1% minimum improvement. Secondary-risk calibration can differ even on held-out PD1. When the source objective was signed test-accuracy drop, 12 of 21 settings differed. The PD1 test-subset results below instead evaluate the policies calibrated for the primary risks. [Archive selection rule](../../experiments/jmlr/phase2c.py)

For the NAS-Bench-201 exclusion, the paired archives contain matched-count and expanded-grid runs. We rebuilt the excluded cohort, reproduced the expanded-grid choices from `phase2c_paired_nonb_both.json`, and recalibrated using the ordered candidates from `phase2c_relonly.json`. We used `phase2c_paired_nonb_union.json` for the matched-count savings comparison. The WMT-exclusion replay also agreed on the primary risks in each of its six reported panels except for one of 105 pooled capped-regret split-by-cap choices. [Source exclusion and aggregation](../../experiments/jmlr/fixedcap_source_bootstrap.py)

As sensitivity checks, we repeated the comparison with equal curve, workload, and release weights. Selections agreed at every primary cap for each weighting on full-source held-out LCBench. In the source-workload bootstrap they agreed in every full-source draw at the displayed caps. Without NAS-Bench-201, the respective counts of differing selections out of 5,000 draws were 3, 3, and 3 across the displayed capped-regret caps and 27, 32, and 21 across the premature-stop caps. The five-fold, delay, extra-feature, GL/UP, and veto archives reproduced the original expanded-grid primary selections wherever they recorded the same panel. The deadline, cadence, and LC-PFN comparison archives store target operating points without fold choices. Their expanded-grid reference points matched throughout; we did not infer independent setting identity from that agreement. [Weighting replay](../../experiments/jmlr/fixedcap_weighting.py) · [Bootstrap replay](../../experiments/jmlr/fixedcap_source_bootstrap.py)

## Manuscript and verifier changes

- The abstract retains the full-source LCBench savings of 16.6–48.0% of logged epochs per run for fraction-only and expanded-grid patience, versus at most 7.0% for matched-count at the six reported caps. It combines the two risk definitions, drops the workload-level exceedance sentence, and qualifies the non-transfer result in terms of total optimizer steps. The final introduction paragraph gives the LCBench and PD1 comparisons with their respective savings units.
- On all **1,398 retained PD1 runs**, fraction-only and expanded-grid patience each exceeded **5 of 21** capped-regret and **17 of 21** premature-stop source caps. Matched-count exceeded **20 of 21** and **19 of 21**, respectively. Exceedances use unrounded held-out risk. [Sweep replay](../../experiments/jmlr/fixedcap_pd1_round22.py)
- On the **800 runs with complete test trajectories**, fraction-only and expanded-grid patience each exceeded **five of six** displayed caps and had larger mean test-accuracy drops than matched-count at all six. Matched-count met all six on that subset. [Test-coverage replay](../../experiments/jmlr/fixedcap_pd1_test_coverage.py)
- Results places the common-risk comparison beside the displayed-cap comparison. At a 0.25% realized capped-regret ceiling on the 1,398 retained PD1 runs, retrospective selection among source-calibrated policies saved 29.629286% of total steps for matched-count and 28.388242% for fraction-only and expanded-grid patience, printed as **29.63%** and **28.39%**. The later paragraph gives the higher ceiling and the separate all-candidate comparison. [Resource replay](../../experiments/jmlr/fixedcap_resource_replay.py)
- The conclusion scopes the positive savings claim to LCBench and reports PD1 outcomes by policy and population. The manuscript names the policies in the common-risk, source-exclusion, resampling, and controlled-horizon passages. A search for general default recommendations found only the unrelated reference to LC-PFN's default checkpoint.
- The verifier checks the rewritten numerical claims in each section, the decoded PD1 settings and fallbacks, both placements of the identity statement, the unrounded exceedance counts, the per-cap test-accuracy ordering, and the retrospective common-risk values. An in-memory mutation of one archived fallback caused the identity check to fail.

No requested finding was skipped. The global label collapse and table removal were conditional on universal agreement. No page trimming or commit was performed.

## Verification and files

- `.venv-p1/Scripts/python.exe experiments/jmlr/verify_paper_numbers.py` returned **4,093 PASS, 0 FAIL, 0 UNMATCHED**. Ruff and `git diff --check` passed.
- Tectonic compiled `main.tex` to **33 pages**. The final run used a temporary Fontconfig file pointing to the Windows fonts directory after the initial run reported a missing Fontconfig configuration. The final build produced underfull-box warnings, zero errors, and zero undefined references. Extracted PDF text contains zero unresolved reference markers.
- The abstract has **250 whitespace-delimited words** in the TeX source and the extracted PDF. The rendered title and PDF metadata title match. The source declares one anonymous author, the PDF author metadata is empty, and the TMLR review style prints its standard anonymous byline.
- Changed [main.tex](main.tex), [main.pdf](main.pdf), [verify_paper_numbers.py](../../experiments/jmlr/verify_paper_numbers.py), and [this report](main-edit-report24.md).
