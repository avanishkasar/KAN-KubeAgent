"""Paper figures and the main table from saved results (no refitting).

    python -m experiments.jmlr.figures
    python -m experiments.jmlr.figures --paper

The --paper option writes the TMLR frontier and formula PDFs to paper/tmlr/figures.

Writes to results/jmlr/figures/:
  fig_frontier.pdf   target saving and target risk vs the source risk cap, (B, full),
                     cross-fitted (phase2c_cf3_points.json)
  fig_formula.pdf    partial-dependence curves of the symbolic KAN rules on real decision
                     points, median and 10-90% band, hindsight vs rule labels
  main_table.md      Holm-all-risks counts, in-sample vs cross-fitted, all panels
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from experiments.jmlr import formula_stability as F
from experiments.jmlr import phase1_replay as P

DIR = P.OUT / "figures"
PAPER_DIR = Path(__file__).resolve().parents[2] / "paper" / "tmlr" / "figures"
PAT, KAN, RULE = "Patience x min_delta", "KAN (hindsight)", "KAN (rule labels)"
STYLE = {PAT: ("#4a4a4a", "-", "Tuned patience"), KAN: ("#1f6fb4", "-", "Hindsight KAN"),
         RULE: ("#d07a1f", "--", "Rule-label KAN")}
RISK_LABEL = {"capped_val_regret_pct": "capped val. regret (%)", "premature_rate_pct": "premature stops (%)"}


def panels(name):
    return json.loads((P.OUT / name).read_text(encoding="utf-8"))["panels"]


def frontier() -> None:
    res = panels("phase2c_cf3_points.json")
    cases = [("lobo/lcbench", "Held-out benchmark: LCBench"), ("lowo/lcbench", "Within LCBench (held-out dataset)")]
    risks = ["capped_val_regret_pct", "premature_rate_pct"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.2), sharex="col")
    for c, (panel, title) in enumerate(cases):
        for r, risk in enumerate(risks):
            col = 2 * c + r
            rep = res[panel]["comparison"][risk]
            cap_max = rep["cap_range"][1]  # same units as the stored risk (premature already in %)
            for m, (color, ls, label) in STYLE.items():
                pts = rep["policies"][f"{m} | {risk} | full"]["points"]
                caps = np.linspace(0, cap_max, len(pts["saved"]))
                axes[0, col].plot(caps, pts["saved"], color=color, ls=ls, label=label)
                axes[1, col].plot(caps, pts["risk"], color=color, ls=ls)
            axes[1, col].plot(caps, caps, color="#999999", lw=0.8, ls=":", label="risk = cap")
            axes[0, col].set_title(f"{title}\n{RISK_LABEL[risk]}", fontsize=9)
            axes[1, col].set_xlabel("source risk cap")
            for ax in axes[:, col]:
                ax.grid(alpha=0.25)
                ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("recorded budget saved (%)")
    axes[1, 0].set_ylabel("target risk")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(DIR / "fig_frontier.pdf")
    fig.savefig(DIR / "fig_frontier.png", dpi=150)


def formula(output_dir: Path = DIR) -> None:
    src = json.loads(F.SRC.read_text(encoding="utf-8"))
    rows = [r for r in F.collect(src) if r["formula"] and r["mode"] == "x5_div_budget"]
    grid, lo, hi = F.real_reference()["x5_div_budget"]
    xs = {j: np.linspace(lo[j], hi[j], 25) for j in range(len(F.FEATURES))}
    curves = {lab: {j: [] for j in xs} for lab in ("hindsight", "rule")}
    for r in rows:
        fn = F.compile_formula(r["formula"])[0]
        for j, values in xs.items():
            g = grid.copy()
            curve = []
            for v in values:
                g[:, j] = v
                curve.append(F.evaluate(fn, g).mean())
            curves[r["label"]][j].append(np.array(curve) - curve[0])
    names = [
        "Loss plateau score",
        "Oscillation",
        "Remaining budget",
        "Time since\nimprovement / budget",
    ]
    # TMLR prints the figure at the full 6.5-inch text width.
    font_size = 9
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.4), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=5 / 72)
    for j, ax in enumerate(axes):
        for lab, color, text in (("hindsight", "#1f6fb4", "Hindsight labels"), ("rule", "#d07a1f", "Rule labels")):
            c = np.array(curves[lab][j])
            q10, q50, q90 = np.percentile(c, [10, 50, 90], axis=0)
            ax.fill_between(xs[j], q10, q90, color=color, alpha=0.18, lw=0)
            ax.plot(xs[j], q50, color=color, label=f"{text} (n={len(c)})")
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xlabel(names[j], fontsize=font_size)
        ax.tick_params(labelsize=font_size)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Change in mean\nstop score (points)", fontsize=font_size)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=font_size)
    fig.savefig(output_dir / "fig_formula.pdf")
    if output_dir == DIR:
        fig.savefig(output_dir / "fig_formula.png", dpi=150)
    plt.close(fig)


def counts(rep, fb="full"):
    key = "p_holm_all_risks" if fb == "full" else "p_holm_within_family"
    better = worse = 0
    for x in rep.values():
        for n, v in x.get("policies", {}).items():
            m = v.get("minus_patience")
            if m and n.endswith("| " + fb) and m[key] < 0.05:
                better += m["difference"] > 0
                worse += m["difference"] < 0
    return f"{better} / {worse}"


def table() -> None:
    ins, cf = panels("phase2c.json"), panels("phase2c_cf3_points.json")
    order = ["lowo/own_v2", "lowo/lcbench", "lowo/pd1", "lobo/own_v2", "lobo/lcbench", "lobo/pd1", "lobo/nb201", "pooled"]
    lines = ["| Panel | In-sample (B, full) | Cross-fitted (B, full) | Cross-fitted (B, least-risk) | KAN capped regret, cross-fitted |",
             "|---|---|---|---|---|"]
    for p in order:
        k = cf[p]["comparison"]["capped_val_regret_pct"]["policies"][f"{KAN} | capped_val_regret_pct | full"]["minus_patience"]
        star = "*" if k["p_holm_all_risks"] < 0.05 else ""
        lines.append(f"| {p} | {counts(ins[p]['comparison'])} | {counts(cf[p]['comparison'])} | "
                     f"{counts(cf[p]['comparison'], 'least_risk')} | {k['difference']:+.1f}{star} |")
    lines.append("\nCounts: significant learned-minus-patience frontier-area differences, learned better / patience better "
                 "(Holm across all four risks for full; within family for least-risk). * Holm p < 0.05.")
    (DIR / "main_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="store_true", help="write the two TMLR figure PDFs")
    if parser.parse_args().paper:
        from experiments.jmlr import figures_v2

        figures_v2.main(PAPER_DIR)
        formula(PAPER_DIR)
        print(f"wrote {PAPER_DIR}")
        return
    DIR.mkdir(exist_ok=True)
    table()
    frontier()
    formula()
    print(f"wrote {DIR}")


if __name__ == "__main__":
    main()
