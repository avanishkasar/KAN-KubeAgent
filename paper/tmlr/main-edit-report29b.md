# Round 29b manuscript edits

| Item | Change applied |
|---|---|
| Primary comparator | The abstract, Results, conclusion, six displayed PD1 operating points, full 42-cap sweep, test-coverage table and common-risk comparisons use source-only matched-count patience. Across 1,398 retained PD1 runs, each fractional policy led on per-run savings at 37 of 42 caps. Source-only matched-count led on total steps at 36 of 42. The fractional policies exceeded fewer capped-regret caps (5 vs. 19 of 21) and more premature-stop caps (17 vs. 16 of 21). On the 800 test-covered runs, matched-count met all six displayed caps and had a smaller mean accuracy drop at each. |
| Tight realized-risk ceiling | The common-risk table and Results include wide fixed-count patience (11.70% of LCBench epochs saved) and additive EBM (13.85%) at 0.005% realized capped regret. Patience checks every evaluation. EBM checks every second evaluation from evaluation 4, before the final evaluation. The abstract omits this retrospective comparison. |
| Warm-up | The Results and appendix table report the 700-setting control. Its plan was committed in `194f940` before the warm-up results in `257bbf2`. On held-out LCBench it met all 42 caps, saved zero at five of the six displayed caps and saved 12.00% per run at the remaining cap, where fraction-only saved 48.01%. On retained PD1 it exceeded 13 of 21 capped-regret caps and 3 of 21 premature-stop caps. It met all six displayed caps on test-covered PD1. The introduction identifies the calibration comparison and the earliest-stop control as the contribution. |
| Thinning | The savings ordering on LCBench survived joint source and target thinning at strides 2 and 4. The limitations identify the coupled intervention, patience measured in retained checks, and the effect of skipped checkpoints on dense-reference risk. |
| Abstract | The 213-word abstract opens with the transfer question, names the three primary policies, distinguishes mean per-run from total-step savings, and closes with the control results and exploratory assumptions. Cohort inventory and metric definitions are in the protocol and data sections. |
| Limitations | The manuscript states that no untouched release was evaluated under a frozen protocol, that changing a planned horizon requires new training under specified schedules, and that calibration did not combine seconds, epochs, and optimizer steps in a resource-weighted objective. |
| Learned gates | The manuscript retains one LCBench table comparing KAN veto, ridge veto, fixed delay, and gate-check timing. Detailed gate definitions, cross-fitting and veto diagnostics, wider comparisons, and candidate envelopes now appear in the supplement. The symbolic and live analyses were already there. |

The archive-wide menu remains a labeled sensitivity. Previously computed PD1 bootstrap intervals and all-candidate results retain that label because they used the archive-wide counts. The LCBench exclusion analysis holds its original count menu fixed. The primary full-source LCBench selections are identical under the two menus.

## Verification

Tectonic produced a 23-page manuscript and a 13-page supplement, compared with 29 and 5 pages in the preceding PDFs. The final logs contain no TeX errors, undefined references or overfull boxes. Both PDFs rendered on every page. The remaining TeX messages concern underfull boxes and the environment's Fontconfig warning.

The complete number verifier returned **4,354 PASS, 0 FAIL, 0 UNMATCHED**. It now checks the source-only PD1 tables, both savings objectives, test coverage, warm-up results, decision cadences and the compact gate comparison. Four deliberately altered values in an in-memory copy each triggered the expected failure. Ruff and `git diff --check` passed.
