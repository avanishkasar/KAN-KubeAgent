"""Generate the expanded patience comparison table and LCBench frontier.

    python -m experiments.jmlr.figures_v2
"""
from __future__ import annotations

from pathlib import Path
from typing import TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np

from experiments.jmlr.figures import DIR, KAN, PAT, RISK_LABEL, counts, panels

EPOCH = "phase2c_cf3_points.json"
MATCHED = "phase2c_union.json"
EXPANDED = "phase2c_cf3_relpat.json"
VETO = "phase2c_veto.json"
EXTRA = "phase2c_extra.json"
KAN_VETO = "Patience + KAN veto"
LCBENCH = "lobo/lcbench"
PANEL_ORDER = (
    "lowo/own_v2", "lowo/lcbench", "lowo/pd1", "lobo/own_v2",
    LCBENCH, "lobo/pd1", "lobo/nb201", "pooled",
)
RISKS = ("capped_val_regret_pct", "premature_rate_pct")
TABLE_POLICIES = (
    (EPOCH, KAN, "KAN epoch grid"),
    (EXPANDED, KAN, "KAN expanded grid"),
    (EXTRA, KAN, "7-feature KAN"),
    (VETO, KAN_VETO, KAN_VETO),
)
FRONTIER_POLICIES = (
    (EPOCH, PAT, "Absolute-count patience", "#4a4a4a", "--"),
    (MATCHED, PAT, "Matched-count patience", "#7a5195", ":"),
    (VETO, PAT, "Expanded-grid patience", "#4a4a4a", "-"),
    (EXPANDED, KAN, "KAN 4-feature", "#1f6fb4", "-"),
    (EXTRA, KAN, "KAN 7-feature", "#d07a1f", "--"),
    (VETO, KAN_VETO, KAN_VETO, "#258268", "-."),
)


class PatienceComparison(TypedDict):
    difference: float
    p_holm_all_risks: float


class Policy(TypedDict, total=False):
    minus_patience: PatienceComparison
    points: dict[str, list[float]]


class RiskReport(TypedDict):
    cap_range: list[float]
    policies: dict[str, Policy]


class Panel(TypedDict):
    comparison: dict[str, RiskReport]


def table(results: dict[str, dict[str, Panel]]) -> None:
    headers = ["Panel"]
    for _, _, label in TABLE_POLICIES:
        headers.extend((f"{label} (CR)", f"{label} (PS)"))
    headers.extend(("Holm expanded", "Holm 7-feature"))
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for panel in PANEL_ORDER:
        row = [panel]
        for source, method, _ in TABLE_POLICIES:
            comparison = results[source][panel]["comparison"]
            for risk in RISKS:
                delta = comparison[risk]["policies"][f"{method} | {risk} | full"]["minus_patience"]
                star = "*" if delta["p_holm_all_risks"] < 0.05 else ""
                row.append(f"{delta['difference']:+.1f}{star}")
        row.extend(counts(results[source][panel]["comparison"]) for source in (EXPANDED, EXTRA))
        lines.append("| " + " | ".join(row) + " |")
    lines.append(
        "\nCR is capped validation regret and PS is premature-stop rate. Each entry is the "
        "full-policy frontier-area difference against patience in the same input run. The epoch "
        "and expanded grids use 4-feature hindsight KAN. The 7-feature results also use hindsight "
        "KAN, and the veto uses 4 features. * marks Holm-adjusted p < 0.05 across "
        "all four risks. Holm columns count significant policy-risk comparisons as "
        "policy better / patience better for the expanded-grid and 7-feature runs."
    )
    output = "\n".join(lines)
    (DIR / "main_table_v2.md").write_text(output + "\n", encoding="utf-8")
    print(output)


def frontier(results: dict[str, dict[str, Panel]], output_dir: Path = DIR) -> None:
    font_size = 9.5
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0), sharex="col")
    for column, risk in enumerate(RISKS):
        saved_ax, risk_ax = axes[:, column]
        cap_max = 0.0
        for source, method, label, color, linestyle in FRONTIER_POLICIES:
            report = results[source][LCBENCH]["comparison"][risk]
            points = report["policies"][f"{method} | {risk} | full"]["points"]
            upper_cap = report["cap_range"][1]
            cap_max = max(cap_max, upper_cap)
            caps = np.linspace(0, upper_cap, len(points["saved"]))
            saved_ax.plot(caps, points["saved"], color=color, ls=linestyle, label=label)
            risk_ax.plot(caps, points["risk"], color=color, ls=linestyle)
        risk_ax.plot([0, cap_max], [0, cap_max], color="#999999", lw=0.8, ls=":", label="risk = cap")
        saved_ax.set_title(RISK_LABEL[risk], fontsize=font_size)
        risk_ax.set_xlabel("Source risk cap (%)", fontsize=font_size)
        for ax in (saved_ax, risk_ax):
            ax.tick_params(labelsize=font_size)
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Mean epochs saved\nper run (%)", fontsize=font_size)
    axes[1, 0].set_ylabel("Target risk (%)", fontsize=font_size)
    axes[1, 0].legend(frameon=False, fontsize=font_size)
    fig.suptitle("Held-out benchmark: LCBench", fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=font_size)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(output_dir / "fig_frontier_v2.pdf")
    if output_dir == DIR:
        fig.savefig(output_dir / "fig_frontier_v2.png", dpi=150)
    plt.close(fig)


def main(output_dir: Path = DIR) -> None:
    results = {source: cast(dict[str, Panel], panels(source)) for source in (EPOCH, MATCHED, EXPANDED, VETO, EXTRA)}
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir == DIR:
        table(results)
    frontier(results, output_dir)


if __name__ == "__main__":
    main()
