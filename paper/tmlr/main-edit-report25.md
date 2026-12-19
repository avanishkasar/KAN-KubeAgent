# TMLR manuscript edit report, round 25

## Results and appendix

- Kept the LCBench and PD1 fixed-source-cap tables in Results. Kept the tightest realized capped-regret comparison for each cohort in Results prose.
- Merged former Tables 3 and 5 into one appendix table. It retains the two PD1 and three LCBench rows, cohort-specific savings units, 21 source-calibrated operating points, and the retrospective target-selection caveat.
- Moved the higher PD1 common-risk comparison, all-candidate step savings and settings, dataset-cluster intervals, paired comparisons against absolute-count patience, and uncapped regret tails to *Resource savings and clustering sensitivity*. The logged-time example already appears there.
- Moved the 0.25% LCBench source-calibration example, NAS-Bench-201 exclusion, source-workload bootstrap, source-weighting sensitivity, and signed test-accuracy analysis to *Fixed-cap sensitivity analyses*.
- Combined absolute-count feasibility and budget-relative grid coverage into one Results paragraph. It points to the patience-grid controls table. The Results prose still states the full-source LCBench savings tie at the six reported caps.
- Retained former Table 13, the source-calibrated frontier-area differences, and former Table 24, the matched-count and fraction-only LCBench operating points, with their data intact. The LOWO LCBench and LOWO own v2 differences remain in the calibration appendix.
- Removed from former Table 9 the absolute-count and expanded-grid entries that duplicate the controls table. Its four rows of absolute KAN frontier areas and the shared-comparator caveat appear in the artifact supplement.
- Consolidated shared appendix units, fallback, and missing-value conventions. Captions retain their specific weights, denominators, and selection procedures. Figure 1 retains its 6.5-inch width and identifies series in its legend. The risk definitions remain in the abstract and protocol.
- Kept the abstract verbatim and updated only the fixed-cap table cross-references in the conclusion.

## Artifact supplement

- Moved the full symbolic analysis, including the example formula, rule-label definitions, stability analysis, and former Figure 2. The manuscript retains a short symbolic summary.
- Moved the full earlier Fashion-MNIST live-prototype analysis. The manuscript identifies the prototype and names the supplement in the availability paragraph.
- Moved all eight detailed LOWO, LOBO, and pooled frontier tables, including secondary risks and paired intervals. The manuscript retains the aggregate comparison and related caveats.
- Moved the learned-gate, patience, veto, and fixed-delay operating-point table with every original row and source-cap exceedance marker. The manuscript retains the exceedance summary.

## Verifier coverage

The verifier now audits both TeX sources and reports the filename and local line number. It checks the merged table against each cohort's replay independently. These checks previously covered duplicate printings.

| Duplicate printing removed | Values still covered |
|---|---|
| Former Table 9, LOBO own v2 absolute-count and expanded-grid areas | 26.2, 13.7, 33.3, 29.4 in the grid controls |
| Former Table 9, LOBO LCBench absolute-count and expanded-grid areas | 0.0, 0.0, 42.3, 32.4 in the grid controls |
| Former Table 9, LOBO PD1 absolute-count and expanded-grid areas | 9.8, 0.0, 36.8, 26.6 in the grid controls |
| Former Table 9, pooled absolute-count and expanded-grid areas | 14.5, 1.2, 37.5, 28.4 in the grid controls |
| PD1 fixed-cap Results example | 0.25, 33.41, 28.39, 16.59, 40.11, 0.244, 0.742 in the PD1 fixed-cap table |
| LCBench logged-time Results example | 0.75, 60.67, 13.94 in the resource appendix and its timing table |
| Figure 1 caption risk definitions | 10% clipping limit and 2% premature-stop threshold in the abstract and protocol |
| Figure 1 caption feature counts | Four features for the original KAN, seven for the expanded KAN, and four for the KAN veto in the legend and learned-gate appendix |
| Separate grid-coverage sentence | Six full-source LCBench caps in the fixed-cap Results paragraph and introduction |

## Build and checks

- The main PDF has 27 pages, down from 33. The body fills eight pages and continues on page 9 before References begins. References began on page 10 in Round 24.
- The standalone artifact supplement has six pages.
- Both sources compiled with Tectonic using a temporary Fontconfig configuration pointing to the Windows fonts directory. Both logs have zero errors, undefined references, or overfull boxes. Extracted PDF text has zero unresolved reference markers.
- Source checks confirmed the abstract, conclusion claims, and data in the two retained tables, eight relocated panel tables, and relocated operating-point table. The scoped Ruff check and `git diff --check` passed.
- The numerical verifier returned **4,067 PASS, 0 FAIL, 0 UNMATCHED**. The table above lists the 32 removed duplicate checks. The revised audit adds six checks for the explicit tight-ceiling values, the cohort headings in the merged table, and the veto comparator in the supplement.
