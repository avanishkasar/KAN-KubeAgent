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
