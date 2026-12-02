# Hindsight-supervised symbolic KAN gates for early stopping (anonymous review copy)

This repository contains the code, recorded learning curves, experiment outputs and trained gates for the anonymous TMLR submission *Hindsight-Supervised Symbolic Kolmogorov-Arnold Gates for Auditable Early Stopping of Neural Network Training*. Every number, table and figure in the paper is regenerated from the files here.

## Contents

| Path | What it holds |
|------|---------------|
| `experiments/data/` | The 144 recorded, uncontrolled learning curves (4 workloads x 6 learning rates x 2 batch sizes x 3 seeds, 40 epochs) |
| `experiments/` | Curve collection, offline evaluation (within-workload and leave-one-workload-out), ablations, further checks, closed-loop experiments, and `paper_assets.py`, which writes the paper's result macros, tables and figures |
| `experiments/results/` | Archived outputs of every experiment reported in the paper |
| `kan_gate/` | Feature computation, hindsight labelling, KAN training with symbolic fixing, and the deployed gate checkpoint |
| `agents/`, `dashboard/`, `training/` | The controller that applies the gate to live training runs, and the training workloads |

## Reproducing the paper

Install Python 3.10 or newer and the dependencies:

```
pip install -r training/requirements.txt -r kan_gate/requirements.txt \
            -r agents/requirements.txt -r dashboard/backend/requirements.txt
```

Regenerate every result macro, table and figure from the archived outputs (run this first, on a fresh checkout):

```
python -m experiments.paper_assets --out paper_assets
```

The full command list, including re-collecting curves and re-running the offline and closed-loop experiments, is in the paper's appendix ("Reproduction commands"). All reported experiments ran on a CPU; a GPU is optional. Without an `ANTHROPIC_API_KEY` the supervisor uses its rule-based fallback, which is the configuration reported in the paper; the gate's decisions do not depend on it.

Run the tests with `python -m pytest agents/tests kan_gate/tests`.

## Interactive dashboard (optional)

`./start.sh` (Linux/macOS) or `.\start.ps1` (Windows) creates a virtual environment, installs dependencies and starts a local dashboard at http://localhost:8000 for running live training under the gate and inspecting its formula.
