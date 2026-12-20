# Round 28a · Source-only matched-count menu

**Verdict.** The reviewer’s claim reproduces. The source-only menu materially changes the PD1 headline counts and reverses the one-cap difference in premature-stop exceedances. Matched-count still leads at most caps on total steps, and both fractional policies still exceed far fewer capped-regret caps. The 800-run test-covered result and the LCBench comparison agree with the original replay.

## Candidate-menu audit

| Path | Construction and use of horizons |
|---|---|
| [phase2c.py:62](../../experiments/jmlr/phase2c.py#L62), [phase2c.py:535](../../experiments/jmlr/phase2c.py#L535) | The matched-count branch crosses the hard-coded `UNION` of 47 counts with five minimum-improvement values. The tuple reproduces the union of `max(1, round(f × T))` over the eight fractional patience values and every distinct archived horizon. The original command loads this constant before building the folds, so it does not read target horizons at runtime to create the menu. The constant already encodes them. |
| [phase2c.py:527](../../experiments/jmlr/phase2c.py#L527), [phase2_public.py:47](../../experiments/jmlr/phase2_public.py#L47), [patience_per_source.py:37](../../experiments/jmlr/patience_per_source.py#L37) | Expanded-grid appends eight fixed fractions to the fixed counts 1–20 and crosses both with the same five minimum-improvement values. Fraction-only uses the eight fractions. The lists contain 140 and 40 settings, respectively, and neither menu is generated from realized source or target horizons. |
| [phase2_public.py:171](../../experiments/jmlr/phase2_public.py#L171), [phase2_public.py:218](../../experiments/jmlr/phase2_public.py#L218) | A horizon is the number of entries in the archived validation-loss trace. Replay converts fractional settings to an integer on each run using that run's complete evaluation count, including on target. This is a schedule assumption at policy application. The fixed-count settings already specify the integer. PD1 optimizer steps are used for savings, while evaluation counts determine patience. |
| [phase2c.py:195](../../experiments/jmlr/phase2c.py#L195), [phase2c.py:214](../../experiments/jmlr/phase2c.py#L214), [phase2c.py:561](../../experiments/jmlr/phase2c.py#L561) | The original selected settings use source replay metrics only. Target outcomes are indexed by those choices. The archive stores the menu in `config.patience_grid`. |
| [run_paired_union.cmd:5](../../experiments/results/jmlr/run_paired_union.cmd#L5), [run_paired_rel.cmd:5](../../experiments/results/jmlr/run_paired_rel.cmd#L5), [run_gridctl.cmd:6](../../experiments/results/jmlr/run_gridctl.cmd#L6) | The full-source launchers select `union`, `both`, and `rel`, respectively. The NAS-Bench-201 exclusion launcher also passes the global `union` constant. [run_paired_nonb_union.cmd:5](../../experiments/results/jmlr/run_paired_nonb_union.cmd#L5) |
| [fixedcap_paired.py:133](../../experiments/jmlr/fixedcap_paired.py#L133), [fixedcap_weighting.py:56](../../experiments/jmlr/fixedcap_weighting.py#L56), [fixedcap_pd1_round22.py:64](../../experiments/jmlr/fixedcap_pd1_round22.py#L64), [fixedcap_pd1_test_coverage.py:84](../../experiments/jmlr/fixedcap_pd1_test_coverage.py#L84) | The paired report reads stored outcomes. The weighting analysis recalibrates the stored menu, and the PD1 reports replay stored menus and choices. Those reports carry the original horizon dependency through their archive inputs. |

The original matched-count comparison is target-schedule-informed. This audit isolates menu construction from the documented retrospective study design. The two fractional menus also retain the replay assumption that the evaluation schedule and horizon are known.

## Replay

The source-only menu uses the same fractions, rounding, and minimum-improvement values. Each leave-one-benchmark-out fold constructs its menu from the unique horizons on its source curves. The replay reuses the phase 2c cohort and source selector, the Phase 2 per-checkpoint outcomes, and the PD1 optimizer-step aggregator. It verifies the three original policies against their archived settings, mean per-run savings, and realized risks. It uses the full source mixture, curve-weighted calibration, and full-budget fallback for every policy.

Run from the repository root with `python -m experiments.jmlr.fixedcap_pd1_source_menu`. The [JSON](../../experiments/results/jmlr/fixedcap_pd1_source_menu.json) records all 42 PD1 caps and the six displayed LCBench caps. The [generated report](../../experiments/results/jmlr/figures/fixedcap_pd1_source_menu.md) includes both menus, all six test-covered accuracy comparisons, and the LCBench savings and risks.

## PD1 sensitivity

PD1's source evaluation counts are 40, 50, and 200. They induce 17 matched counts and 85 count–minimum-improvement settings. The archive-wide menu has 47 counts and 235 settings. Comparing the selected settings or full-budget fallback changes 14 capped-regret and 12 premature-stop selections. At the 0.50% capped-regret cap the selected pair changes from 24 evaluations with 2% minimum improvement to 20 evaluations with 0.5% minimum improvement. Retained-run risk falls from 1.117% to 0.625%, still above the cap. Total-step savings fall from 48.27% to 42.28%, and mean per-run savings fall from 27.33% to 26.25%.

| Policy | Capped-regret exceedances /21 | Premature-stop exceedances /21 | Test-covered exceedances /6 |
|---|---:|---:|---:|
| Matched-count, archive-wide | 20 | 19 | 0 |
| Matched-count, source-only | 19 | 16 | 0 |
| Fraction-only | 5 | 17 | 5 |
| Expanded-grid | 5 | 17 | 5 |

The matched-count total-step lead falls from 39/42 to 36/42 against each fractional policy. The source-only comparison ties at both zero caps and the 0.25% premature-stop cap. Both fractional policies still lead at three premature-stop caps, now 1.00%, 1.75%, and 3.25%. Their realized risk is higher at each of those three. At 2.25%, the source-only matched-count policy now leads on total steps (34.68% versus 33.50%) and has higher risk (6.366% versus 3.934%). The two fractional policies select the same settings or fallbacks throughout PD1.

For the objective used in source calibration, matched-count leads on target mean per-run savings at 7/42 caps with the archive-wide menu and 2/42 with the source-only menu. Each fractional policy leads at 35/42 and 37/42, respectively, with three ties under the source-only comparison. The rankings differ because the total-step metric gives longer runs more weight.

On the 800 test-covered runs, both matched-count menus meet 6/6 displayed caps. Each fractional policy exceeds 5/6 and has a larger mean test-accuracy drop at all six. Under the source-only menu the matched-count drops span 0.000–0.308 percentage points, and the fractional drops span 0.221–0.561 percentage points.

## PD1 savings at the six displayed caps

Each policy cell gives mean per-run savings / total-step savings in percent. The first three policy columns reproduce the archived estimates.

| Risk | Source cap (%) | Archive-wide matched-count | Fraction-only | Expanded-grid | Source-only matched-count |
|---|---:|---:|---:|---:|---:|
| Capped regret | 0.25 | 16.59 / 40.11 | 33.41 / 28.39 | 33.41 / 28.39 | 15.56 / 39.33 |
| Capped regret | 0.50 | 27.33 / 48.27 | 38.66 / 32.58 | 38.66 / 32.58 | 26.25 / 42.28 |
| Capped regret | 0.75 | 43.22 / 59.21 | 42.63 / 37.81 | 42.63 / 37.81 | 43.22 / 59.21 |
| Premature stop | 1.25 | 10.89 / 32.21 | 28.29 / 24.60 | 28.29 / 24.60 | 10.89 / 32.21 |
| Premature stop | 2.50 | 14.44 / 35.37 | 37.09 / 33.50 | 37.09 / 33.50 | 15.56 / 39.33 |
| Premature stop | 3.75 | 20.11 / 42.59 | 38.66 / 32.58 | 38.66 / 32.58 | 19.30 / 39.01 |

## LCBench sensitivity

LCBench's source horizons already generate all 47 matched counts. The settings agree at all 42 caps. At the six displayed caps each policy meets the release-average cap. Matched-count saves 0.00–7.00% of epochs per run with zero realized risk at those caps. Both fractional policies save 16.57–48.01% per run, with realized capped regret of 0.092–0.422% and premature-stop risk of 0.114–1.114% across the respective displayed caps.

The replay used one worker and approximately 1.29 GB peak resident memory as observed on this run.
