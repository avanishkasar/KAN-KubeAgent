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

## Setup

The reported replay runs used Python 3.12 on CPU. From the repository root, create a virtual environment with Python 3.12 and activate it. In Windows PowerShell:

```powershell
py -3.12 -m venv .venv-p1
.venv-p1/Scripts/Activate.ps1
```

Install the replay dependencies in the active environment.

```sh
python -m pip install -r experiments/jmlr/requirements.txt
python -m pip install psutil threadpoolctl
```

The second line installs direct replay imports missing from the pinned file.
The Windows launchers that call `.venv-p1/Scripts/python.exe` expect the environment at `.venv-p1` in the repository root. Launchers that call `python` use the active interpreter.

LC-PFN replay reads the shipped [`experiments/results/jmlr/lcpfn_scores.json`](experiments/results/jmlr/lcpfn_scores.json). To regenerate the scores with `python -m experiments.jmlr.lcpfn_scores`, use a separate Python 3.10 environment with NumPy, Torch 1.11 and the `lcpfn` package. The older symbolic-fit launcher `run_pending.cmd` also requires PySR.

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
