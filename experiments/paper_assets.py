"""Generate paper tables, result macros and figures from archived experiments.

Run from the repository root with the release checkpoint and result files:

    python -m experiments.paper_assets --out DIR
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import sympy
import torch
from sympy.printing.latex import LatexPrinter
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from experiments import benchmark as B  # noqa: E402
from experiments.collect_curves import WORKLOADS, curves_path  # noqa: E402
from kan_gate.features import FEATURE_NAMES  # noqa: E402
from kan_gate.gate import ADJUST_LR_MAX, CONTINUE_MAX, DEFAULT_CKPT_PATH, KANGate  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RES = REPO_ROOT / "experiments" / "results"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, GRID, GRAY = "#0b0b0b", "#52514e", "#e1e0d9", "#898781"
LR_RAMP = ["#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]  # light -> dark

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "axes.titlesize": 9, "axes.titlecolor": INK,
})

OURS = "KAN gate (hindsight labels)"
POLICIES = [  # macro key, name in results, label in tables
    ("kan", OURS, "KAN gate, hindsight labels (ours)"),
    ("lin", "Linear (hindsight labels)", "Linear, hindsight labels"),
    ("mlp", "MLP (hindsight labels)", "MLP, hindsight labels"),
    ("tree", "Tree depth-3 (hindsight labels)", "Tree (depth 3), hindsight labels"),
    ("kanrule", "KAN gate (rule labels)", "KAN gate, rule labels"),
    ("rule", "Reference rule", "Hand-written reference rule"),
    ("patthree", "Patience-3", "Patience 3"),
    ("patfive", "Patience-5", "Patience 5"),
    ("pateight", "Patience-8", "Patience 8"),
    ("median", "Median stopping rule", "Median stopping rule"),
    ("oracle", "Hindsight oracle", "Hindsight oracle (not realisable)"),
    ("noes", "No early stopping", "No early stopping"),
]
KEY_OF = {name: key for key, name, _ in POLICIES}
LABEL_OF = {name: label for _, name, label in POLICIES}
WL_KEY = {"fmnist_cnn": "fmnist", "mnist_cnn": "mnist", "cifar10_cnn": "cifar",
          "fmnist_mlp_sgd": "mlpsgd"}
WL_SHORT = {"fmnist_cnn": "Fashion-MNIST CNN", "mnist_cnn": "MNIST CNN",
            "cifar10_cnn": "CIFAR-10 CNN", "fmnist_mlp_sgd": "Fashion-MNIST MLP (SGD)"}
FEATURE_SYMBOL = {n: f"x_{i + 1}" for i, n in enumerate(FEATURE_NAMES)}
# names used in the article (Eqs. 1-5); the software names differ for x_3 and x_4
PAPER_NAME = {"loss_plateau_score": "plateau score", "gradient_trend": "gradient trend",
              "lr_decay_benefit": "oscillation", "gpu_hours_remaining_vs_budget": "budget remaining",
              "epochs_since_improvement": "epochs since improvement"}

macros: list[str] = []


def m(name: str, value) -> None:
    macros.append(f"\\expandafter\\def\\csname {name}\\endcsname{{{value}}}")


def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def sci(x):
    """LaTeX number for math mode: plain decimals down to 0.01, else a x 10^-k."""
    if x >= 0.01:
        return f"{x:.2f}"
    mant, exp = f"{x:.1e}".split("e")
    return f"{mant}\\times10^{{{int(exp)}}}"


def pv(p): return "$<$0.001" if p < 0.001 else f"{p:.3f}"
def pm(p): return "<0.001" if p < 0.001 else f"={p:.3f}"  # for "$p\\T{..}{p}$" in running text


def save(fig: plt.Figure, name: str, figures: Path) -> None:
    fig.savefig(figures / f"{name}.pdf")
    fig.savefig(figures / f"{name}.png", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- offline results

def offline(g: dict) -> None:
    cfg = g["config"]
    m("nRuns", cfg["n_runs"])
    m("nWorkloads", len(cfg["workloads"]))
    m("budget", cfg["budget_epochs"])
    m("nBoot", f"{cfg['n_boot']:,}".replace(",", "{,}"))
    m("nDecisionPoints", f"{sum(w['decision_points'] for w in g['workloads'].values()):,}".replace(",", "{,}"))
    m("nEpochsRecorded", f"{cfg['n_runs'] * cfg['budget_epochs']:,}".replace(",", "{,}"))

    for proto in ("within", "lowo"):
        for name, s in g["summary"][proto].items():
            k = KEY_OF[name]
            pre = f"R@{proto}@{k}@"
            m(pre + "saved", f1(s["compute_saved_pct"]))
            m(pre + "savedlo", f1(s["compute_saved_ci"][0]))
            m(pre + "savedhi", f1(s["compute_saved_ci"][1]))
            m(pre + "regret", f2(s["mean_regret_pct"]))
            m(pre + "regretlo", f2(s["mean_regret_ci"][0]))
            m(pre + "regrethi", f2(s["mean_regret_ci"][1]))
            m(pre + "prem", f1(s["premature_rate_pct"]))
            m(pre + "p90", f2(s["p90_regret_pct"]))
            m(pre + "max", f1(s["max_regret_pct"]))
            m(pre + "acc", f2(s["mean_acc_drop_pp"]))
        for w, pol in g["per_workload"][proto].items():
            for name, s in pol.items():
                pre = f"W@{proto}@{WL_KEY[w]}@{KEY_OF[name]}@"
                m(pre + "saved", f1(s["compute_saved_pct"]))
                m(pre + "regret", f2(s["mean_regret_pct"]))
                m(pre + "prem", f1(s["premature_rate_pct"]))
        for metric, comp in g["tests"][proto].items():
            mk = "regret" if metric == "regret" else "stop"
            for other, t in comp.items():
                pre = f"T@{proto}@{KEY_OF[other]}@{mk}@"
                m(pre + "p", pm(t["p_holm"]))
                m(pre + "diff", f2(t["median_diff"]) if mk == "regret" else f1(t["median_diff"]))

    for w, s in g["workloads"].items():
        pre = f"D@{WL_KEY[w]}@"
        m(pre + "acc", f1(100 * s["best_val_acc_median"]))
        m(pre + "accmax", f1(100 * s["best_val_acc_max"]))
        m(pre + "bestep", f1(s["best_epoch_median"]))
        m(pre + "late", f1(100 * s["frac_best_in_last_5"]))
        m(pre + "sec", f2(s["epoch_seconds_mean"]))

    pr = g["per_run"]["lowo"][OURS]
    s2 = [statistics.mean(v["stop_epoch"]) for k, v in pr.items() if k.endswith("_s2")]
    m("offlineSeedTwoSaved", f1(100 * (1 - sum(s2) / (cfg["budget_epochs"] * len(s2)))))

    it = g["interpretability"]
    m("nGates", it["n_gates"])
    m("faithMax", sci(it["faithfulness_max_abs"]))
    m("faithMed", sci(it["faithfulness_median"]))
    m("termsMed", f"{it['formula_terms_median']:g}")
    m("termsMax", f"{it['formula_terms_max']:g}")
    m("edgesMed", f"{it['active_edges_median']:g}")
    m("maeSpline", f2(it["val_mae_spline_mean"]))
    m("maeSymbolic", f2(it["val_mae_symbolic_mean"]))
    m("fitSeconds", f1(it["train_seconds_mean"]))
    lat = json.loads((RES / "results.json").read_text())["latency_us"]
    m("latKan", f1(lat["KAN (hindsight labels, ours)"] / 1000))
    m("latLin", f2(lat["Linear (hindsight labels)"] / 1000))

    for a in g["ablation"]:
        key = "none" if a["removed_feature"] is None else f"x{FEATURE_NAMES.index(a['removed_feature']) + 1}"
        m(f"A@{key}@saved", f1(a["compute_saved_pct"]))
        m(f"A@{key}@regret", f2(a["mean_regret_pct"]))
        m(f"A@{key}@prem", f1(a["premature_rate_pct"]))
    for t in g["tau_sweep"]:
        key = f"{round(100 * t['tau'])}"
        m(f"S@{key}@saved", f1(t["compute_saved_pct"]))
        m(f"S@{key}@regret", f2(t["mean_regret_pct"]))
        m(f"S@{key}@prem", f1(t["premature_rate_pct"]))


def table_workloads(g: dict, gen: Path) -> None:
    rows = []
    for w, s in g["workloads"].items():
        args, lrs = WORKLOADS[w]
        ds = {"fmnist_cnn": "Fashion-MNIST~\\cite{xiao2017fashion}", "mnist_cnn": "MNIST~\\cite{lecun1998mnist}",
              "cifar10_cnn": "CIFAR-10~\\cite{krizhevsky2009cifar}",
              "fmnist_mlp_sgd": "Fashion-MNIST~\\cite{xiao2017fashion}"}[w]
        model = {"fmnist_cnn": "CNN, 2 conv", "mnist_cnn": "CNN, 2 conv", "cifar10_cnn": "CNN, 3 conv",
                 "fmnist_mlp_sgd": "MLP 256--128"}[w]
        opt = "SGD, mom.\\ 0.9" if "sgd" in args else "Adam"
        lr = f"$10^{{{int(np.log10(min(lrs)))}}}$--${max(lrs):g}$".replace("$0.3$", "$0.3$")
        rows.append(f"{ds} & {model} & {opt} & {lr} & {100 * s['best_val_acc_median']:.1f} & "
                    f"{s['best_epoch_median']:.1f} & {100 * s['frac_best_in_last_5']:.1f} & "
                    f"{s['epoch_seconds_mean']:.2f} \\\\")
    (gen / "table_workloads.tex").write_text("\n".join(rows) + "\n")


def table_main(g: dict, gen: Path) -> None:
    rows = []
    for key, name, label in POLICIES:
        cells = []
        for proto in ("within", "lowo"):
            s = g["summary"][proto][name]
            cells.append(f"{f1(s['compute_saved_pct'])} [{f1(s['compute_saved_ci'][0])}, {f1(s['compute_saved_ci'][1])}]")
            cells.append(f"{f2(s['mean_regret_pct'])} [{f2(s['mean_regret_ci'][0])}, {f2(s['mean_regret_ci'][1])}]")
            cells.append(f1(s["premature_rate_pct"]))
        line = f"{label} & " + " & ".join(cells) + " \\\\"
        if key == "kan":
            line = "\\rowcolor{kblue!8} " + line
        rows.append(line)
        if key in ("kanrule", "median"):
            rows.append("\\addlinespace[2pt]")
    (gen / "table_main.tex").write_text("\n".join(rows) + "\n")


def table_per_workload(g: dict, gen: Path) -> None:
    rows = []
    for key in ("kan", "lin", "mlp", "patfive", "pateight", "oracle"):
        name = next(n for k, n, _ in POLICIES if k == key)
        cells = []
        for w in g["workloads"]:
            s = g["per_workload"]["lowo"][w][name]
            cells.append(f"{f1(s['compute_saved_pct'])} / {f2(s['mean_regret_pct'])}")
        line = f"{LABEL_OF[name]} & " + " & ".join(cells) + " \\\\"
        if key == "kan":
            line = "\\rowcolor{kblue!8} " + line
        rows.append(line)
    (gen / "table_per_workload.tex").write_text("\n".join(rows) + "\n")


def table_tests(g: dict, gen: Path) -> None:
    rows = []
    for key, name, label in POLICIES:
        if key in ("kan", "oracle", "noes"):
            continue
        cells = []
        for proto in ("within", "lowo"):
            t = g["tests"][proto]
            cells += [f1(t["stop_epoch"][name]["median_diff"]), pv(t["stop_epoch"][name]["p_holm"]),
                      f2(t["regret"][name]["median_diff"]), pv(t["regret"][name]["p_holm"])]
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    (gen / "table_tests.tex").write_text("\n".join(rows) + "\n")


def table_ablation(g: dict, gen: Path) -> None:
    rows = []
    for a in g["ablation"]:
        f = a["removed_feature"]
        label = "None (all five features)" if f is None else \
            f"${FEATURE_SYMBOL[f]}$ ({PAPER_NAME[f]})"
        rows.append(f"{label} & {f1(a['compute_saved_pct'])} & {f2(a['mean_regret_pct'])} & "
                    f"{f1(a['premature_rate_pct'])} \\\\")
    rows.append("\\midrule")
    for t in g["tau_sweep"]:
        rows.append(f"Tolerance $\\tau={100 * t['tau']:g}\\%$ & {f1(t['compute_saved_pct'])} & "
                    f"{f2(t['mean_regret_pct'])} & {f1(t['premature_rate_pct'])} \\\\")
    (gen / "table_ablation.tex").write_text("\n".join(rows) + "\n")


# ----------------------------------------------------------------------------- closed loop

CLOSED = [  # key, file, label
    ("fmnistnoguard", "closed_loop.json", "Fashion-MNIST, guard off"),
    ("fmnistguard", "closed_loop_fmnist_cnn_within_guard.json", "Fashion-MNIST, guard on"),
    ("lowofmnist", "closed_loop_fmnist_cnn_lowo_guard.json", "Fashion-MNIST CNN"),
    ("lowomnist", "closed_loop_mnist_cnn_lowo_guard.json", "MNIST CNN"),
    ("lowocifar", "closed_loop_cifar10_cnn_lowo_guard.json", "CIFAR-10 CNN"),
    ("lowomlpsgd", "closed_loop_fmnist_mlp_sgd_lowo_guard.json", "Fashion-MNIST MLP (SGD)"),
    ("cifarnoguard", "closed_loop_cifar10_cnn_lowo_noguard.json", "CIFAR-10, guard off"),
]


def closed_summary(summ: list[dict], adjustments: list[int]) -> dict:
    used = sum(s["epochs_run"] for s in summ)
    budget = sum(s["epochs_budget"] for s in summ)
    rel = [s["rel_change_pct"] for s in summ]
    a = [s["best_val_controlled"] for s in summ]
    b = [s["best_val_uncontrolled"] for s in summ]
    p = 1.0 if all(abs(x - y) < 1e-12 for x, y in zip(a, b)) else float(
        wilcoxon(a, b, zero_method="zsplit").pvalue)
    return {
        "n": len(summ), "used": used, "budget": budget, "saved": 100 * (1 - used / budget),
        "rel_median": statistics.median(rel), "rel_mean": statistics.mean(rel),
        "rel_max": max(rel), "rel_min": min(rel),
        "worse2": sum(r > 2.0 for r in rel), "better2": sum(r < -2.0 for r in rel),
        "p": p, "adj_total": sum(adjustments), "adj_max": max(adjustments),
        "deferred": sum(s.get("n_adjust_deferred", 0) for s in summ),
        "stopped": sum(s["epochs_run"] < s["epochs_budget"] for s in summ),
        "acc_mean_pp": statistics.mean(100 * (s["acc_controlled"] - s["acc_uncontrolled"]) for s in summ),
        "prefix_ok": all(s["identical_prefix_epochs"] >= 1 for s in summ),
    }


def closed_loop(gen: Path) -> dict:
    out = {}
    pooled_summ, pooled_adjustments = [], []
    for key, fname, label in CLOSED:
        path = RES / fname
        if not path.exists():
            raise SystemExit(f"missing {path}: run experiments/closed_loop.py first")
        d = json.loads(path.read_text())
        patches = {run["run_id"]: len(run["lr_patch_events"]) for run in d["runs"]}
        adjustments = [patches[row["run_id"]] for row in d["summary"]]
        cs = closed_summary(d["summary"], adjustments)
        cs.update({"label": label, "data": d})
        out[key] = cs
        if key.startswith("lowo"):
            pooled_summ += d["summary"]
            pooled_adjustments += adjustments
    out["lowoall"] = {**closed_summary(pooled_summ, pooled_adjustments), "label": "All four workloads"}

    rows_lowo, rows_guard = [], []
    for key, cs in out.items():
        pre = f"C@{key}@"
        m(pre + "used", f"{cs['used']:,}".replace(",", "{,}"))
        m(pre + "budget", f"{cs['budget']:,}".replace(",", "{,}"))
        m(pre + "n", cs["n"])
        m(pre + "saved", f1(cs["saved"]))
        m(pre + "relmed", f2(cs["rel_median"]))
        m(pre + "relmean", f2(cs["rel_mean"]))
        m(pre + "relmax", f1(cs["rel_max"]))
        m(pre + "relmin", f1(cs["rel_min"]))
        m(pre + "worse", cs["worse2"])
        m(pre + "better", cs["better2"])
        m(pre + "p", pm(cs["p"]))
        m(pre + "adj", cs["adj_total"])
        m(pre + "adjmax", cs["adj_max"])
        m(pre + "deferred", cs["deferred"])
        m(pre + "stopped", cs["stopped"])
        m(pre + "acc", f2(cs["acc_mean_pp"]))
        thou = lambda v: f"{v:,}".replace(",", "{,}")  # noqa: E731
        row = (f"{cs['label']} & {cs['n']} & {thou(cs['used'])}/{thou(cs['budget'])} & {f1(cs['saved'])} & "
               f"${f2(cs['rel_median'])}$ & ${f1(cs['rel_min'])}$ / ${f1(cs['rel_max'])}$ & "
               f"{cs['worse2']} & {pv(cs['p'])} & {cs['adj_total']} ({cs['adj_max']}) \\\\")
        if key.startswith("lowo"):
            if key == "lowoall":
                row = "\\midrule\n" + row
            rows_lowo.append(row)
        else:
            rows_guard.append(row)
    order = ["fmnistnoguard", "fmnistguard", "cifarnoguard"]
    rows_guard = [r for k in order for r in rows_guard if r.startswith(out[k]["label"] + " &")]
    rows_guard.insert(2, "\\addlinespace[2pt]")
    rows_guard.append("CIFAR-10, guard on & " + rows_lowo[2].split(" & ", 1)[1])
    (gen / "table_closed_lowo.tex").write_text("\n".join(rows_lowo) + "\n")
    (gen / "table_closed_guard.tex").write_text("\n".join(rows_guard) + "\n")
    return out



# ----------------------------------------------------------------------------- tuned patience under transfer

PAT_TARGETS = [0.1, 0.2, 0.3, 0.5]   # mean-regret targets (%) used to pick a patience


def patience_transfer(g: dict, gen: Path) -> None:
    """A patience rule tuned the way the gate is trained: for each held-out
    workload, pick the patience (1 to 20 epochs) that saves the most compute
    on the other three workloads while keeping their mean regret within a
    target, then apply it to the held-out workload."""
    runs = {w: [json.loads(line) for line in curves_path(w).read_text().splitlines() if line.strip()]
            for w in WORKLOADS}
    T = len(next(iter(runs.values()))[0]["val_loss"])

    def outcomes(rs, p):
        return [B.outcome(r, B.stop_patience(r, p)) for r in rs]

    def stats(o):
        return (100 * float(np.mean([1 - x["stop_epoch"] / T for x in o])),
                100 * float(np.mean([x["regret"] for x in o])),
                100 * float(np.mean([x["premature"] for x in o])))

    rows = []
    for ti, target in enumerate(PAT_TARGETS):
        chosen, pooled, worst = {}, [], 0.0
        for held in WORKLOADS:
            train = [r for w in WORKLOADS if w != held for r in runs[w]]
            ok = [p for p in range(1, 21) if stats(outcomes(train, p))[1] <= target]
            chosen[held] = min(ok) if ok else 20
            o = outcomes(runs[held], chosen[held])
            pooled += o
            worst = max(worst, stats(o)[1])
        saved, regret, prem = stats(pooled)
        key = "PT@" + str(ti)
        m(key + "@target", f2(target))
        m(key + "@saved", f1(saved))
        m(key + "@regret", f2(regret))
        m(key + "@prem", f1(prem))
        m(key + "@worst", f2(worst))
        m(key + "@sgd", chosen["fmnist_mlp_sgd"])
        m(key + "@cnn", chosen["fmnist_cnn"])
        pats = ", ".join(str(chosen[w]) for w in WORKLOADS)
        rows.append(f"{f2(target)} & {pats} & {f1(saved)} & {f2(regret)} & {f1(prem)} & {f2(worst)} \\\\")
    kan = g["per_workload"]["lowo"]
    worst_kan = max(v[OURS]["mean_regret_pct"] for v in kan.values())
    m("PT@kanworst", f2(worst_kan))
    (gen / "table_patience_transfer.tex").write_text("\n".join(rows) + "\n")


# ----------------------------------------------------------------------------- standard practice in closed loop

PLATEAU_FILE = "closed_loop_{w}_plateau_lr3_stop8.json"
KANSTOP_FILE = "closed_loop_{w}_kanstop_plateau_lr3.json"
LOWO_FILE = {"fmnist_cnn": "closed_loop_fmnist_cnn_lowo_guard.json",
             "mnist_cnn": "closed_loop_mnist_cnn_lowo_guard.json",
             "cifar10_cnn": "closed_loop_cifar10_cnn_lowo_guard.json",
             "fmnist_mlp_sgd": "closed_loop_fmnist_mlp_sgd_lowo_guard.json"}


def _paired_p(a, b):
    return 1.0 if all(abs(x - y) < 1e-12 for x, y in zip(a, b)) else float(
        wilcoxon(a, b, zero_method="zsplit").pvalue)


def plateau_compare(gen: Path) -> dict:
    """Three controllers on the same 48 live configurations (seed 2 of each
    workload), each paired run by run with the uncontrolled recording:
    the KAN controller (unseen-workload gate, guard on), standard practice
    (reduce-on-plateau + patience-8 early stopping), and the KAN gate as
    stop rule with the reduce-on-plateau learning-rate schedule."""
    policies = [("kan", LOWO_FILE.get), ("plat", lambda w: PLATEAU_FILE.format(w=w)),
                ("ks", lambda w: KANSTOP_FILE.format(w=w))]
    pooled = {k: [] for k, _ in policies}
    lines = []
    thou = lambda v: f"{v:,}".replace(",", "{,}")  # noqa: E731
    per = []
    pooled_adjustments = {k: [] for k, _ in policies}
    for w in WORKLOADS:
        cells = []
        ids = None
        for k, fname in policies:
            path = RES / fname(w)
            if not path.exists():
                raise SystemExit(f"missing {path}: run experiments/closed_loop_baseline.py first")
            data = json.loads(path.read_text())
            summ = {s["run_id"]: s for s in data["summary"]}
            ids = ids or sorted(summ)
            assert sorted(summ) == ids, (w, k)
            rows = [summ[i] for i in ids]
            pooled[k] += rows
            if k == "kan":
                applied = {run["run_id"]: len(run["lr_patch_events"]) for run in data["runs"]}
                adjustments = [applied[i] for i in ids]
            else:
                # These archived baseline logs contain commands only.
                adjustments = [row["n_adjust_lr"] for row in rows]
            pooled_adjustments[k] += adjustments
            cs = closed_summary(rows, adjustments)
            cells.append(cs)
            m(f"PL@{k}@{WL_KEY[w]}@relmax", f1(cs["rel_max"]))
            m(f"PL@{k}@{WL_KEY[w]}@saved", f1(cs["saved"]))
        per.append((WL_SHORT[w], cells))
    per.append(("All four workloads", [closed_summary(pooled[k], pooled_adjustments[k]) for k, _ in policies]))
    for label, cells in per:
        row = label + " & " + " & ".join(
            f"{thou(cs['used'])} & ${f2(cs['rel_median'])}$ & {cs['better2']}/{cs['worse2']}" for cs in cells) + " \\\\"
        lines.append(("\\midrule\n" if label.startswith("All") else "") + row)
    (gen / "table_plateau.tex").write_text("\n".join(lines) + "\n")
    for (k, _), cs in zip(policies, per[-1][1]):
        pre = f"PL@{k}@"
        m(pre + "used", thou(cs["used"]))
        m(pre + "saved", f1(cs["saved"]))
        m(pre + "n", cs["n"])
        m(pre + "relmed", f2(cs["rel_median"]))
        m(pre + "relmean", f2(cs["rel_mean"]))
        m(pre + "better", cs["better2"])
        m(pre + "worse", cs["worse2"])
        m(pre + "p", pm(cs["p"]))
        m(pre + "adj", cs["adj_total"])
        m(pre + "stopped", cs["stopped"])
        m(pre + "acc", f2(cs["acc_mean_pp"]))
        m(pre + "relmax", f1(cs["rel_max"]))
    for a, b in [("kan", "plat"), ("ks", "plat"), ("ks", "kan")]:
        la = [s["best_val_controlled"] for s in pooled[a]]
        lb = [s["best_val_controlled"] for s in pooled[b]]
        ea = [s["epochs_run"] for s in pooled[a]]
        eb = [s["epochs_run"] for s in pooled[b]]
        m(f"PL@{a}{b}@ploss", pm(_paired_p(la, lb)))
        m(f"PL@{a}{b}@pep", pm(_paired_p(ea, eb)))
        m(f"PL@{a}{b}@abetter", sum(x < y for x, y in zip(la, lb)))
        m(f"PL@{a}{b}@bbetter", sum(x > y for x, y in zip(la, lb)))
        m(f"PL@{a}{b}@same", sum(abs(x - y) < 1e-9 for x, y in zip(la, lb)))
    same = sum(abs(a["best_val_controlled"] - b["best_val_controlled"]) < 1e-9
               for a, b in zip(pooled["ks"], pooled["plat"]))
    return {"same": same, "n": len(pooled["ks"])}


# ----------------------------------------------------------------------------- additional checks

def review_checks(gen: Path) -> None:
    """Decision cadence, a learning-curve extrapolation baseline, the
    decision-level cost of symbolic fixing and feature-constant sensitivity
    (experiments/review_checks.py)."""
    path = RES / "review_checks.json"
    if not path.exists():
        raise SystemExit(f"missing {path}: run python -m experiments.review_checks first")
    d = json.loads(path.read_text())
    pol, tests = d["policies"], d["tests_vs_kan"]
    labels = [("kan", "KAN gate, decisions every 2 epochs (main study)"),
              ("kan_every_epoch", "KAN gate, decisions every epoch from epoch 4"),
              ("kan_spline", "Spline KAN before symbolic fixing"),
              ("patience8", "Patience 8, checked every epoch"),
              ("patience8_every2", "Patience 8, checked every 2 epochs"),
              ("extrapolation", "Power-law extrapolation, stop at $<\\tau/4$ predicted gain")]
    rows = []
    for key, label in labels:
        v = pol[key]
        m(f"RC@{key}@saved", f1(v["saved"]))
        m(f"RC@{key}@regret", f2(v["regret"]))
        m(f"RC@{key}@prem", f1(v["premature"]))
        rows.append(f"{label} & {f1(v['saved'])} & {f2(v['regret'])} & {f1(v['premature'])} \\\\")
    rows.append("\\midrule")
    for key, (w, n) in [("w3_n30", (3, 30)), ("w5_n30", (5, 30)), ("w8_n30", (8, 30)),
                        ("w5_n20", (5, 20)), ("w5_n40", (5, 40))]:
        v = d["sensitivity"][key]
        m(f"RC@{key}@saved", f1(v["saved"]))
        m(f"RC@{key}@regret", f2(v["regret"]))
        rows.append(f"KAN gate, window $w={w}$, $x_5$ normaliser {n} & {f1(v['saved'])} & "
                    f"{f2(v['regret'])} & {f1(v['premature'])} \\\\")
    (gen / "table_review_checks.tex").write_text("\n".join(rows) + "\n")
    m("RC@agree", f1(100 * d["band_agreement_spline_vs_symbolic"]))
    for k, v in tests.items():
        m("RC@p@" + k.replace("_", "").replace("@", "@"), pm(v))

# ----------------------------------------------------------------------------- deployed gate

class TwoDecimalLatexPrinter(LatexPrinter):
    def _print_Float(self, expr: sympy.Float) -> str:
        return f"{float(expr):.2f}"


def deployed_gate(gen: Path) -> tuple[KANGate, torch.Tensor]:
    gate = KANGate.load(DEFAULT_CKPT_PATH)
    rhs = gate.formula().split("=", 1)[1].strip()
    expr = sympy.expand(sympy.sympify(rhs))
    rounded = expr.xreplace({n: sympy.Float(f"{float(n):.2f}", 16)
                             for n in expr.atoms(sympy.Float)})
    runs = [run for workload in WORKLOADS for run in B.load_runs(curves_path(workload))]
    points = torch.from_numpy(np.concatenate([run["X"] for run in runs])).float()
    inputs = points.numpy().astype(np.float64).T
    symbols = [sympy.Symbol(name) for name in FEATURE_NAMES]
    full_raw = np.broadcast_to(sympy.lambdify(symbols, expr, "numpy")(*inputs), (len(points),))
    shown_raw = np.broadcast_to(sympy.lambdify(symbols, rounded, "numpy")(*inputs), (len(points),))
    with torch.no_grad():
        network_raw = gate.model(points).numpy()[:, 0]

    thresholds = [CONTINUE_MAX, ADJUST_LR_MAX]
    full_score, shown_score = np.clip(full_raw, 0, 100), np.clip(shown_raw, 0, 100)
    full_bands, shown_bands = np.digitize(full_score, thresholds), np.digitize(shown_score, thresholds)
    network_bands = np.digitize(np.clip(network_raw, 0, 100), thresholds)
    m("depFaith", sci(float(np.max(np.abs(network_raw - full_raw)))))
    m("depRound", f"{np.max(np.abs(full_score - shown_score)):.4f}")
    m("depRoundChanges", np.count_nonzero(full_bands != shown_bands))
    m("depNetworkBandChanges", np.count_nonzero(network_bands != full_bands))
    m("depTerms", len(sympy.Add.make_args(expr)))
    m("depRows", f"{len(points):,}".replace(",", "{,}"))

    renamed = rounded.xreplace({symbol: sympy.Symbol(FEATURE_SYMBOL[symbol.name])
                                for symbol in symbols})
    printer = TwoDecimalLatexPrinter()
    latex = printer.doprint(renamed)
    (gen / "formula_deployed.tex").write_text(latex + "\n", encoding="utf-8")
    (gen / "formula_deployed_full.txt").write_text(gate.formula() + "\n", encoding="utf-8")
    return gate, points


# ----------------------------------------------------------------------------- figures

def fig_curves(g: dict, figures: Path) -> None:
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.9))
    handles = []
    for ax, w in zip(axes.flat, g["workloads"]):
        ids = sorted((i for i, c in g["curves"].items()
                      if c["workload"] == w and c["batch_size"] == 64 and c["seed"] == 2),
                     key=lambda i: g["curves"][i]["lr"])
        for rank, (color, i) in enumerate(zip(LR_RAMP, ids, strict=True), 1):
            c = g["curves"][i]
            xs = range(1, len(c["val_loss"]) + 1)
            ln, = ax.plot(xs, c["val_loss"], color=color, lw=1.4, label=f"LR rank {rank}")
            if ax is axes.flat[0]:
                handles.append(ln)
            stop = int(np.round(np.mean(g["per_run"]["lowo"][OURS][i]["stop_epoch"])))
            if stop < len(c["val_loss"]):
                ax.plot([stop], [c["val_loss"][stop - 1]], marker="o", ms=5, mfc=color, mec="white",
                        mew=1.2, zorder=5)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(WL_SHORT[w], loc="left")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation loss")
    stop = Line2D([], [], marker="o", ms=5, mfc=GRAY, mec="white", ls="none",
                  label="Mean stop epoch")
    fig.legend(handles=handles + [stop], loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    save(fig, "curves", figures)


def fig_frontier(g: dict, figures: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.5), sharey=True)
    lines = [(OURS, BLUE, "KAN gate (ours)"), ("Linear (hindsight labels)", ORANGE, "Linear"),
             ("MLP (hindsight labels)", AQUA, "MLP")]
    titles = {"within": "Within-workload (3-fold CV)", "lowo": "Leave-one-workload-out"}
    for ax, proto in zip(axes, ("within", "lowo")):
        pat = g["frontiers"]["patience"]
        ax.plot([p["regret"] for p in pat], [p["saved"] for p in pat], color=YELLOW, lw=1.6, ls="--",
                marker="s", ms=3, label="Patience, 1 to 20 epochs")
        for p in pat:
            if p["patience"] in (3, 5, 8) and p["regret"] <= 3.0:
                offset = (-14, 16) if p["patience"] == 8 else (3, 5)
                ax.annotate(f"p={p['patience']}", (p["regret"], p["saved"]), textcoords="offset points",
                            xytext=offset, color=INK2, zorder=10,
                            arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6} if p["patience"] == 8 else None)
        for name, color, label in lines:
            pts = g["frontiers"][proto][name]
            ax.plot([p["regret"] for p in pts], [p["saved"] for p in pts], color=color, lw=1.8,
                    marker="o", ms=3.5, label=label)
            d = next(p for p in pts if p["threshold"] == 75)
            ax.plot([d["regret"]], [d["saved"]], marker="o", ms=8, mfc=color, mec="white", mew=1.5, zorder=6)
        o = g["summary"][proto]["Hindsight oracle"]
        ax.plot([o["mean_regret_pct"]], [o["compute_saved_pct"]], marker="*", ms=11, color=INK,
                ls="none", label="Hindsight oracle")
        r = g["summary"][proto]["KAN gate (rule labels)"]
        ax.plot([r["mean_regret_pct"]], [r["compute_saved_pct"]], marker="D", ms=5, color=VIOLET,
                ls="none", label="KAN gate, rule labels")
        ax.set_xlim(-0.05, 3.0)
        ax.set_title(titles[proto], loc="left")
        ax.set_xlabel("Mean validation-loss regret (%)")
    axes[0].set_ylabel("Epoch savings (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    save(fig, "frontier", figures)


def fig_edges(gate: KANGate, points: torch.Tensor, figures: Path) -> None:
    from kan_gate.introspect import network

    net = network(gate, reference=points)
    edges = [e for e in net["edges"] if e["active"]]
    edges.sort(key=lambda e: (e["layer"], e["j"], e["i"]))
    n = len(edges)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.5, 1.28 * rows + 0.2), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, e in zip(axes.flat, edges):
        color = BLUE if e["layer"] == 0 else ORANGE
        ax.plot(e["curve"]["x"], e["curve"]["y"], color=color, lw=1.8)
        src = f"${FEATURE_SYMBOL[FEATURE_NAMES[e['i']]]}$" if e["layer"] == 0 else f"$h_{e['i'] + 1}$"
        dst = f"$h_{e['j'] + 1}$" if e["layer"] == 0 else "$f$"
        ax.set_title(f"{src} $\\rightarrow$ {dst}", loc="left")
        ax.locator_params(axis="both", nbins=4)
    fig.tight_layout()
    save(fig, "edges", figures)
    m("depActiveEdges", n)


def fig_closed(cl: dict, figures: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.25), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    keys = ["lowofmnist", "lowomnist", "lowocifar", "lowomlpsgd"]
    colors = [BLUE, ORANGE, AQUA, VIOLET]
    labels = ["Fashion-MNIST CNN", "MNIST CNN", "CIFAR-10 CNN", "Fashion-MNIST MLP"]
    coordinates = {
        key: [(row["epochs_run"], row["rel_change_pct"]) for row in cl[key]["data"]["summary"]]
        for key in keys
    }
    counts = Counter(point for points in coordinates.values() for point in points)
    for key, color, label in zip(keys, colors, labels, strict=True):
        singletons = [point for point in coordinates[key] if counts[point] == 1]
        x, y = zip(*singletons) if singletons else ([], [])
        ax.scatter(x, y, s=22, color=color, edgecolor="white", linewidth=0.8, label=label, zorder=3)
    for (x, y), count in counts.items():
        if count > 1:
            ax.scatter(x, y, s=22, color=GRAY, edgecolor="white", linewidth=0.8, zorder=3)
    # Inset: the 40-epoch runs within +-1.1%, one column per workload, so that
    # nearby and coincident runs can be told apart.
    ins = ax.inset_axes([0.27, 0.52, 0.42, 0.42])
    for col, (key, color) in enumerate(zip(keys, colors, strict=True)):
        near = [y for x, y in coordinates[key] if x == 40 and abs(y) <= 1.1]
        for y, count in Counter(near).items():
            ins.scatter(col, y, s=18, color=color, edgecolor="white", linewidth=0.6, zorder=3)
            if count > 1:
                ins.annotate(f"×{count}", (col, y), xytext=(7, 0), textcoords="offset points",
                             ha="left", va="center", color=INK, fontsize=7)
    ins.axhline(0, color=GRAY, lw=0.6)
    ins.set_xlim(-0.6, 3.9)
    ins.set_ylim(-1.1, 1.1)
    ins.set_xticks([])
    ins.tick_params(labelsize=7)
    ins.set_title("runs at 40 epochs, |change| ≤ 1.1%", fontsize=7, loc="left")
    ins.grid(axis="x", visible=False)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("epochs used of 40")
    ax.set_ylabel("change in best val. loss vs.\nuncontrolled run (%)")
    ax.set_title("Unseen-workload gates, with guard", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2,
              columnspacing=0.9, handletextpad=0.3)
    ax = axes[1]
    pairs = [("fmnistnoguard", "fmnistguard", "Fashion-MNIST"),
             ("cifarnoguard", "lowocifar", "CIFAR-10")]
    xs = np.arange(len(pairs))
    for off, idx, color, label in ((-0.19, 0, GRAY, "no guard"), (0.19, 1, BLUE, "guard")):
        totals = [cl[p[idx]]["adj_total"] for p in pairs]
        ax.bar(xs + off, totals, width=0.36, color=color, label=label)
        for x, t in zip(xs + off, totals):
            ax.annotate(f"{t}", (x, t), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", color=INK)
    ax.set_xticks(xs, [p[2] for p in pairs])
    ax.set_ylabel("learning-rate halvings in 12 runs")
    ax.set_ylim(0, max(cl[p[0]]["adj_total"] for p in pairs) * 1.3)
    ax.set_title("Effect of the learning-rate guard", loc="left")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "closed_loop", figures)


def graphical_abstract(g: dict, cl: dict, out: Path) -> None:
    """Elsevier graphical abstract: one panel, readable at small size."""
    fig = plt.figure(figsize=(6.6, 2.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)

    def box(x, y, w, h, title, body, edge=INK2, face="white"):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                                       linewidth=1.2, edgecolor=edge, facecolor=face))
        ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top", fontsize=8.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, y + h - 8.4, body, ha="center", va="top", fontsize=7, color=INK2, linespacing=1.35)

    box(1.5, 13, 21, 22, "Real training runs", f"{g['config']['n_runs']} uncontrolled runs\n4 workloads\nval. loss + grad. norm")
    box(27.5, 13, 21, 22, "Hindsight labels", "label each decision by\nthe improvement that\nwas still to come",
        edge=BLUE, face="#eef4fc")
    box(53.5, 13, 21, 22, "Symbolic KAN gate", "KAN [5,3,1], edges fixed\nto x, x², x³, sin\nformula = decision",
        edge=BLUE, face="#eef4fc")
    box(79.5, 13, 19, 22, "Binding stop rule", "thresholds on the\npredicted score;\ndecisions logged")
    for x0, x1 in ((23.3, 27.0), (49.3, 53.0), (75.3, 79.0)):
        ax.annotate("", xy=(x1, 24), xytext=(x0, 24), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
    lo = g["summary"]["lowo"][OURS]
    ax.text(50, 6.5,
            f"Unseen workloads: {lo['compute_saved_pct']:.1f}% of epochs saved at {lo['mean_regret_pct']:.2f}% mean regret\n"
            f"Live stop-only KAN: same minimum loss as patience on {cl['same']} of {cl['n']} configurations",
            ha="center", va="center", fontsize=7.6, color=INK, linespacing=1.5)
    fig.savefig(out / "graphical_abstract.pdf")
    fig.savefig(out / "graphical_abstract.png", dpi=300)
    plt.close(fig)


def main(default_out: Path | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=default_out is None, default=default_out,
                        help="Write generated LaTeX assets and figures under this directory.")
    args = parser.parse_args()
    out: Path = args.out
    gen = out / "generated"
    figures = out / "figures"
    gen.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    g = json.loads((RES / "generalization.json").read_text())
    offline(g)
    table_workloads(g, gen)
    table_main(g, gen)
    table_per_workload(g, gen)
    table_tests(g, gen)
    table_ablation(g, gen)
    cl = closed_loop(gen)
    patience_transfer(g, gen)
    pl = plateau_compare(gen)
    review_checks(gen)
    gate, points = deployed_gate(gen)
    fig_curves(g, figures)
    fig_frontier(g, figures)
    fig_edges(gate, points, figures)
    fig_closed(cl, figures)
    if default_out is not None:
        graphical_abstract(g, pl, out)
    header = ["% Generated by experiments/paper_assets.py - do not edit by hand.",
              "\\makeatletter"]
    (gen / "numbers.tex").write_text("\n".join(header + macros + ["\\makeatother"]) + "\n")
    print(f"wrote {len(macros)} macros, tables and figures to {out}")


if __name__ == "__main__":
    main()
