# Fixed-count and budget-fraction patience in early-stopping replay (anonymous review copy)

Code, recorded learning curves and archived outputs for the anonymous TMLR submission
*Fixed-Count and Budget-Fraction Patience in Cross-Benchmark Early-Stopping Replay*.
The replay tables use the archived JSON in [`experiments/results/jmlr/`](experiments/results/jmlr/). The manuscript and artifact-supplement sources are in [`paper/tmlr/`](paper/tmlr/).
The earlier live experiment uses `experiments/results/closed_loop*.json`.

## Contents

| Path | What it holds |
|------|---------------|
| [`experiments/data_public/`](experiments/data_public/) | Curve subsets converted from LCBench, NAS-Bench-201 and PD1 (see the paper's data section for sources and licences) |
| [`experiments/data_v2/`](experiments/data_v2/) | The own v2 recorded curves (MNIST, Fashion-MNIST, CIFAR-10 workloads) |
| [`experiments/jmlr/`](experiments/jmlr/) | Replay, calibration, gate fitting, bootstrap and Holm analysis (`phase2c.py`), operating points, figures |
| [`experiments/results/jmlr/*.json`](experiments/results/jmlr/) | Archived replay outputs, including bootstrap intervals and split-level selections for the main replay |
| [`experiments/results/jmlr/run_*.cmd`](experiments/results/jmlr/) | Windows batch launchers with the original output locations |
| [`kan_gate/`](kan_gate/) | Features, hindsight labels, KAN fitting and symbolic extraction |
| `agents/`, `dashboard/`, `training/` | The earlier live prototype (Section "Earlier live experiment"); not needed for the replay results |

Download and extract the [anonymous artifact ZIP](https://anonymous.4open.science/api/repo/hindsight-kan-gate/zip). Run the commands from the directory containing `README.md`.

`artifact-supplement.pdf` is provided as TMLR supplementary material. Its [LaTeX source](paper/tmlr/artifact-supplement.tex) is included in the ZIP. To build it locally, run `cd paper/tmlr`, then `latexmk -pdf artifact-supplement.tex`.

## Setup

Use Python 3.12. Create and activate a virtual environment in Windows PowerShell.

```powershell
py -3.12 -m venv .venv-p1
.\.venv-p1\Scripts\Activate.ps1
$env:OMP_NUM_THREADS = '1'
```

On Linux or macOS, use the following commands.

```sh
python3.12 -m venv .venv-p1
. .venv-p1/bin/activate
export OMP_NUM_THREADS=1
```

If the Python launcher cannot find 3.12 or the environment lacks pip, use `uv venv --seed --python 3.12 .venv-p1` in place of the environment creation command, then activate as above. For an existing environment, use a fresh directory name for the fallback and adjust the activation path. The Windows batch launchers expect `.venv-p1` at the repository root.

Install the replay and figure dependencies with one command.

```sh
python -m pip install -r experiments/jmlr/requirements.txt
```

The tested Windows CPU build was `torch==2.15.0+cpu`. The LC-PFN replay uses the shipped score JSON. Generating new LC-PFN model scores uses a separate Python 3.10 environment. Historical symbolic regression initializes Julia when PySR is first used.

## Reproduce the headline numbers

The module commands below work in PowerShell and POSIX shells. Create an output directory with `python -c "from pathlib import Path; Path('replay-output').mkdir(exist_ok=True)"`. Run the commands in a scratch extraction if you want to preserve the reference outputs. The source-menu and thinning modules regenerate reports and JSON under `experiments/results/jmlr/`.

| Headline result | Command | Where to read the result |
|---|---|---|
| LCBench savings and realized risk at six source caps | `python -m experiments.jmlr.fixedcap_pd1_source_menu` | “LCBench at six displayed caps” in `figures/fixedcap_pd1_source_menu.md`. Read fraction-only, expanded-grid and archive-wide matched-count rows. |
| PD1 cap exceedances by risk on 1,398 retained runs | `python -m experiments.jmlr.fixedcap_pd1_source_menu` | The first table under “PD1 across all 42 source caps” in `figures/fixedcap_pd1_source_menu.md`. |
| PD1 mean per-run and total-step leads across 42 caps | `python -m experiments.jmlr.fixedcap_pd1_source_menu` | The wins, losses and ties table in `figures/fixedcap_pd1_source_menu.md`. Each row gives wins from the named matched-count menu’s perspective. |
| PD1 risk, accuracy drops and optimizer steps on the 800 complete test trajectories | `python -m experiments.jmlr.fixedcap_pd1_source_menu` and `python -m experiments.jmlr.verify_paper_numbers` | The source-menu report gives covered exceedances, risks and accuracy drops in its PD1 tables. The verifier checks the covered cohort’s share of recorded steps and the total-step comparisons. |
| LCBench 0.005% realized capped-regret ceiling | `python -m experiments.jmlr.fixedcap_common_risk --output replay-output/fixedcap_common_risk.md` | The LCBench 0.005% row uses the archived source-selected policies and full-budget fallback. |
| Source-only matched-count menu | `python -m experiments.jmlr.fixedcap_pd1_source_menu` | Menu sizes, changed selections and source-only results in `figures/fixedcap_pd1_source_menu.md`. The exact counts and the per-cap selections are also in `fixedcap_pd1_source_menu.json`. |
| LCBench and PD1 within-trace thinning | `python -m experiments.jmlr.thinning_replay --cache-dir replay-output/thinning-cache` | `figures/thinning_replay.md` reports offset-averaged gaps and exceedances under the dense and observable references. Use the same cache directory to resume. Add `--verify-only` to check stride 1 against the archived primary results. |

Run the source-menu command once for all five rows that use it. Report paths beginning with `figures/` in the table are relative to `experiments/results/jmlr/`.

To check the manuscript and supplement numbers against the shipped inputs, run `python -m experiments.jmlr.verify_paper_numbers`.

### Paired fixed-cap reports from the shipped archives

These commands regenerate the reports directly from the shipped JSON, which already contains the fixed-cap records.

```sh
python -m experiments.jmlr.fixedcap_paired experiments/results/jmlr/phase2c_paired_union.json experiments/results/jmlr/phase2c_paired_both.json --output replay-output/fixedcap_paired.md
python -m experiments.jmlr.fixedcap_paired experiments/results/jmlr/phase2c_paired_nonb_union.json experiments/results/jmlr/phase2c_paired_nonb_both.json --output replay-output/fixedcap_paired_nonb.md
python -m experiments.jmlr.fixedcap_paired experiments/results/jmlr/phase2c_paired_abs.json experiments/results/jmlr/phase2c_paired_both.json --output replay-output/fixedcap_paired_abs.md
python -m experiments.jmlr.fixedcap_testacc --output replay-output/fixedcap_testacc.md
```

### Fresh paired replays

The Windows launchers in `experiments/results/jmlr/` write JSON and logs to `replay-output/`. The first command below corresponds to `run_paired_rel.cmd` and uses the expanded grid (`--patience-grid both`). The portable commands write the same JSON paths and print progress to the terminal. Use a fresh output directory for changed settings. The shipped archives predate the current resume configuration fields.

```sh
python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid both --record-fixed-caps --panels lobo/lcbench,lobo/pd1,pooled,lobo/own_v2 --output replay-output/phase2c_paired_both.json
python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid union --record-fixed-caps --panels lobo/lcbench,lobo/pd1,pooled,lobo/own_v2 --output replay-output/phase2c_paired_union.json
python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid abs --record-fixed-caps --panels lobo/lcbench,lobo/pd1,pooled,lobo/own_v2 --output replay-output/phase2c_paired_abs.json
python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid both --record-fixed-caps --panels lobo/lcbench --exclude nb201/cifar10-valid --output replay-output/phase2c_paired_nonb_both.json
python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid union --record-fixed-caps --panels lobo/lcbench --exclude nb201/cifar10-valid --output replay-output/phase2c_paired_nonb_union.json
```

For paired reports from these replays, pass the fresh JSON paths to `fixedcap_paired`.

```sh
python -m experiments.jmlr.fixedcap_paired replay-output/phase2c_paired_union.json replay-output/phase2c_paired_both.json --output replay-output/fresh_fixedcap_paired.md
python -m experiments.jmlr.fixedcap_paired replay-output/phase2c_paired_nonb_union.json replay-output/phase2c_paired_nonb_both.json --output replay-output/fresh_fixedcap_paired_nonb.md
python -m experiments.jmlr.fixedcap_paired replay-output/phase2c_paired_abs.json replay-output/phase2c_paired_both.json --output replay-output/fresh_fixedcap_paired_abs.md
```

### LCBench frontier

Run `python -m experiments.jmlr.figures_v2` to regenerate the frontier PDF, PNG and comparison table under `experiments/results/jmlr/figures/`. It reads `phase2c_cf3_points.json`, `phase2c_union.json`, `phase2c_cf3_relpat.json`, `phase2c_veto.json` and `phase2c_extra.json` from `experiments/results/jmlr/`. The manuscript embeds `paper/tmlr/figures/fig_frontier_v2.pdf`.

## Reproducing the tables

Run the commands from the repository root. Set `OMP_NUM_THREADS=1` in the replay shell to match the batch launchers. Create a fresh output directory for replays, for example `mkdir replay-output`. The JSON commands below use the archived filenames in that directory. Keep the reference JSON under `experiments/results/jmlr/` for comparison. Subset runs must use a fresh `--output` path, even when they share settings with a full run.

| Paper result | Output filename | Replay command |
|---|---|---|
| Headline comparison, expanded patience grid | `phase2c_cf3_relpat.json` | `python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid both --panels lobo/lcbench,pooled,lobo/own_v2,lobo/pd1,lobo/nb201,lowo/pd1,lowo/own_v2,lowo/lcbench --output replay-output/phase2c_cf3_relpat.json` |
| Ordinary absolute-count patience grid | `phase2c_cf3_points.json` | `python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid abs --panels lobo/lcbench,lowo/lcbench,lobo/own_v2,pooled,lobo/pd1,lowo/pd1,lobo/nb201,lowo/own_v2 --output replay-output/phase2c_cf3_points.json` |
| Grid control, wide absolute-count patience | `phase2c_widepat.json` | `python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --no-ebm --patience-grid wide --output replay-output/phase2c_widepat.json` |
| Grid control, fraction-only patience | `phase2c_relonly.json` | `python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --no-ebm --patience-grid rel --output replay-output/phase2c_relonly.json` |
| Grid control, untuned 10% patience | `phase2c_fixed10.json` | `python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid fixed10 --panels lobo/lcbench,pooled,lobo/own_v2,lobo/pd1,lobo/nb201,lowo/pd1,lowo/own_v2,lowo/lcbench --output replay-output/phase2c_fixed10.json` |
| Grid control, matched absolute counts | `phase2c_union.json` | `python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --patience-grid union --panels lobo/lcbench,pooled,lobo/own_v2,lobo/pd1,lobo/nb201,lowo/pd1,lowo/own_v2,lowo/lcbench --output replay-output/phase2c_union.json` |
| Paired fixed-cap intervals, expanded vs matched counts | `figures/fixedcap_paired.md` (from `phase2c_paired_both.json`, `phase2c_paired_union.json`) | run `experiments/results/jmlr/run_paired_rel.cmd` and `run_paired_union.cmd`, then `python -m experiments.jmlr.fixedcap_paired experiments/results/jmlr/phase2c_paired_union.json experiments/results/jmlr/phase2c_paired_both.json --output replay-output/fixedcap_paired.md` |
| NB201-excluded sensitivity, LOBO LCBench | `figures/fixedcap_paired_nonb.md` (from `phase2c_paired_nonb_both.json`, `phase2c_paired_nonb_union.json`) | run `experiments/results/jmlr/run_paired_nonb_both.cmd` and `run_paired_nonb_union.cmd`, then `python -m experiments.jmlr.fixedcap_paired experiments/results/jmlr/phase2c_paired_nonb_union.json experiments/results/jmlr/phase2c_paired_nonb_both.json --output replay-output/fixedcap_paired_nonb.md` |
| Expanded-grid vs absolute-count paired fixed caps (fixed-cap results text) | `figures/fixedcap_paired_abs.md` (from `phase2c_paired_abs.json`, `phase2c_paired_both.json`) | run `experiments/results/jmlr/run_paired_abs.cmd`, then `python -m experiments.jmlr.fixedcap_paired experiments/results/jmlr/phase2c_paired_abs.json experiments/results/jmlr/phase2c_paired_both.json --output replay-output/fixedcap_paired_abs.md` |
| Held-out test-accuracy cost of fixed-cap policies | `figures/fixedcap_testacc.md` (from the five paired archives) | `python -m experiments.jmlr.fixedcap_testacc` |
| Source weighting sensitivity at fixed caps on LCBench | `experiments/results/jmlr/fixedcap_weighting.json` and `experiments/results/jmlr/figures/fixedcap_weighting.md` | `python -m experiments.jmlr.fixedcap_weighting` |
| Prechelt rules | `phase2c_prechelt.json` | `python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --no-ebm --patience-grid both --prechelt --output replay-output/phase2c_prechelt.json` |
| LC-PFN vs expanded-grid patience | `phase2c_lcpfn_rel.json` | `python -m experiments.jmlr.phase2c_lcpfn --workers 2 --n-bootstrap 5000 --patience-grid both --output replay-output/phase2c_lcpfn_rel.json` |
| Fixed-fraction stop control | `phase2c_budgetstop.json` | `python -m experiments.jmlr.phase2c_budgetstop --workers 2 --n-bootstrap 5000 --output replay-output/phase2c_budgetstop.json` |
| Patience executed only at gate checks | `phase2c_cadence.json` | `python -m experiments.jmlr.phase2c_cadence --workers 2 --n-bootstrap 5000 --output replay-output/phase2c_cadence.json` |
| Veto controls | `phase2c_veto.json` | `python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --no-ebm --patience-grid both --veto --panels lobo/lcbench,pooled,lobo/pd1,lobo/own_v2,lowo/pd1,lowo/own_v2,lobo/nb201,lowo/lcbench --output replay-output/phase2c_veto.json` |
| Veto and fixed-delay controls | `phase2c_delay.json` | `python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --no-ebm --patience-grid both --veto --delay-control --output replay-output/phase2c_delay.json` |
| Seven-feature gates (Windows command) | `phase2c_extra.json` | `cmd /d /c "set KAN_EXTRA_FEATURES=1&& python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --no-ebm --patience-grid both --veto --panels lobo/lcbench,pooled,lobo/pd1,lobo/own_v2,lowo/pd1,lowo/own_v2,lobo/nb201,lowo/lcbench --output replay-output/phase2c_extra.json"` |
| WMT exclusion | `phase2c_nowmt_rel.json` | `python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3 --no-ebm --patience-grid both --veto --exclude pd1/translate_wmt__xformer_translate__64 --panels lobo/pd1,lowo/pd1,pooled,lobo/lcbench,lobo/own_v2,lobo/nb201 --output replay-output/phase2c_nowmt_rel.json` |
| Five folds, archived LOBO LCBench and Pooled panels | `phase2c_cf5_relpat.json` | `python -m experiments.jmlr.phase2c --workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 5 --no-ebm --patience-grid both --veto --panels lobo/lcbench,pooled --output replay-output/phase2c_cf5_relpat.json` |

The seven-feature command sets `KAN_EXTRA_FEATURES=1` in a child shell. In a POSIX shell, use `KAN_EXTRA_FEATURES=1 python -m experiments.jmlr.phase2c` with the same arguments. The historical `run_extra.cmd` leaves this variable set in its calling `cmd.exe` session.

The main replay runner, `phase2c`, resumes from an existing JSON by skipping completed panels. Resume requires identical configuration fields (patience grid, folds, seeds, feature setting, bootstrap count, exclusions and EBM setting). Use a fresh output path for older archives with missing fields.

In the main replay JSON, `panels/<panel>/fold_cpu_seconds` sums CPU seconds across all outer splits in the panel. Each split's CPU time is at `panels/<panel>/folds/<split>/cpu_seconds`. The runner prints elapsed wall-clock time to the console.

LC-PFN, fixed-fraction stop and cadence start with empty panel state on every invocation and rewrite their output after each completed panel. Their JSON records panel comparisons and omits split-level selections and timing.

### Reports from archived results

The operating-point generator takes no arguments and rewrites both reports in its fixed `experiments/results/jmlr/figures/` directory. The selection-stability command below writes to the fresh replay directory.

| Report | Output path | Command |
|---|---|---|
| Fixed-cap rows for all patience grids | `experiments/results/jmlr/figures/operating_points_grids.md` | `python -m experiments.jmlr.operating_points` |
| Patience setting selected per split | `replay-output/selection_stability.md` | `python -m experiments.jmlr.selection_stability --archive experiments/results/jmlr/phase2c_cf3_relpat.json --output replay-output/selection_stability.md` |
| Operating points | `experiments/results/jmlr/figures/operating_points.md` | `python -m experiments.jmlr.operating_points` |

Run `python -m experiments.jmlr.figures_v2` to regenerate `main_table_v2.md`, `fig_frontier_v2.pdf` and `fig_frontier_v2.png` under `experiments/results/jmlr/figures/`. It reads the ordinary absolute-count, headline, veto and seven-feature JSON archives from `experiments/results/jmlr/`. The ordinary absolute-count and veto inputs came from [run_night.cmd](experiments/results/jmlr/run_night.cmd) and [run_veto.cmd](experiments/results/jmlr/run_veto.cmd), respectively.

Run `python -m experiments.paper_assets --out replay-output/live-assets` to aggregate the earlier live results from `experiments/results/closed_loop*.json`. The command writes `table_closed_lowo.tex`, `table_closed_guard.tex` and `table_plateau.tex` under `replay-output/live-assets/generated/`, alongside assets built from the archived offline results, curves and deployed gate checkpoint.

The manuscript number verifier checks every number in the anonymized manuscript source (`paper/tmlr/main.tex`, included) against the archived results: `python -m experiments.jmlr.verify_paper_numbers`.
