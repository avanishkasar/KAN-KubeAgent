# Early stopping across training budgets with budget-relative patience (anonymous review copy)

Code, recorded learning curves and archived outputs for the anonymous TMLR submission
*Early Stopping Across Training Budgets with Budget-Relative Patience*.
Every table in the paper is computed from the JSON files in `experiments/results/jmlr/`.

## Contents

| Path | What it holds |
|------|---------------|
| `experiments/data_public/` | Curve subsets converted from LCBench, NAS-Bench-201 and PD1 (see the paper's data section for sources and licences) |
| `experiments/data_v2/` | The own v2 recorded curves (MNIST, Fashion-MNIST, CIFAR-10 workloads) |
| `experiments/jmlr/` | Replay, calibration, gate fitting, bootstrap and Holm analysis (`phase2c.py`), operating points, figures |
| `experiments/results/jmlr/*.json` | Archived outputs of every run reported in the paper, including per-fold selections and bootstrap intervals |
| `experiments/results/jmlr/run_*.cmd` | The exact command line of each run (Windows batch; the `python -m ...` line runs on any OS) |
| `kan_gate/` | Features, hindsight labels, KAN fitting and symbolic extraction |
| `agents/`, `dashboard/`, `training/` | The earlier live prototype (Section "Earlier live experiment"); not needed for the replay results |

## Setup

Python 3.12, CPU only. From the repository root:

```
pip install -r experiments/jmlr/requirements.txt
```

## Reproducing the tables

All runs use `--workers 3 --seeds 5 --n-bootstrap 5000` and cross-fitting `--crossfit 3` unless stated.

| Paper result | Output file | Command (append `--workers 3 --seeds 5 --n-bootstrap 5000 --crossfit 3`) |
|---|---|---|
| Headline comparison, expanded patience grid | `phase2c_cf3_relpat.json` | `python -m experiments.jmlr.phase2c --patience-grid both --output experiments/results/jmlr/phase2c_cf3_relpat.json` |
| Grid controls: wide absolute | `phase2c_widepat.json` | `... --no-ebm --patience-grid wide` |
| Grid controls: fraction only | `phase2c_relonly.json` | `... --no-ebm --patience-grid rel` |
| Grid controls: untuned 10% patience | `phase2c_fixed10.json` | `... --patience-grid fixed10` |
| Prechelt rules | `phase2c_prechelt.json` | `... --no-ebm --patience-grid both --prechelt` |
| LC-PFN vs expanded-grid patience | `phase2c_lcpfn_rel.json` | `python -m experiments.jmlr.phase2c_lcpfn --patience-grid both --output experiments/results/jmlr/phase2c_lcpfn_rel.json` (scores from `lcpfn_scores.json`) |
| Fixed-fraction stop control | `phase2c_budgetstop.json` | `python -m experiments.jmlr.phase2c_budgetstop` |
| Patience executed only at gate checks | `phase2c_cadence.json` | `python -m experiments.jmlr.phase2c_cadence` |
| Fixed-cap rows for all patience grids | `figures/operating_points_grids.md` | `python -m experiments.jmlr.operating_points` |
| Patience setting selected per split | `figures/selection_stability.md` | `python -m experiments.jmlr.selection_stability` |
| Veto and fixed-delay controls | `phase2c_delay.json` | `... --no-ebm --patience-grid both --veto --delay-control` |
| Seven-feature gates | `phase2c_extra.json` | `KAN_EXTRA_FEATURES=1 ... --no-ebm --patience-grid both --veto` |
| WMT exclusion | `phase2c_nowmt_rel.json` | `... --no-ebm --patience-grid both --veto --exclude pd1/translate_wmt__xformer_translate__64` |
| Five folds | `phase2c_cf5_relpat.json` | `... --no-ebm --crossfit 5 --patience-grid both --veto` (panels lobo/lcbench, pooled, lobo/pd1) |
| Operating points | `figures/operating_points.md` | `python -m experiments.jmlr.operating_points` |

The exact command for every archived file, including panel lists, is in the matching `run_*.cmd`.
Each run is resumable: completed panels in the output JSON are skipped on restart.
Per-fold CPU seconds are stored in each JSON under `panels/<panel>/fold_cpu_seconds`;
the full headline run takes a few hours on a 3-worker laptop CPU.
