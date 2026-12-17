"""Compare archived source-calibrated patience policies at common realized risks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from experiments.jmlr.fixedcap_weighting import ARCHIVES, PANEL
from experiments.jmlr.operating_points import RESULTS_DIR, RISKS
from experiments.jmlr.phase2a_analysis import savings_at_cap
from experiments.jmlr.phase2c import PAT

OUTPUT = RESULTS_DIR / "figures" / "fixedcap_common_risk.md"
CEILINGS_PCT = (0.005, 0.01, 0.10)
CAPPED_REGRET = RISKS[0][0]


class Comparison(NamedTuple):
    ceiling_pct: float
    matched_saved_pct: float
    expanded_saved_pct: float


def best_savings(saved: NDArray[np.float64], risk: NDArray[np.float64], ceiling: float) -> float:
    return float(savings_at_cap(saved[None, :], risk[None, :], ceiling)[0])


def compare(results: Path = RESULTS_DIR) -> list[Comparison]:
    sweeps: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    for grid, filename in ARCHIVES.items():
        archive = json.loads((results / filename).read_text(encoding="utf-8"))
        if archive["config"]["excluded_workloads"]:
            raise ValueError(f"{filename}: expected full-source calibration")
        policies = archive["panels"][PANEL]["comparison"][CAPPED_REGRET]["policies"]
        points = policies[f"{PAT} | {CAPPED_REGRET} | full"]["points"]
        saved = np.asarray(points["saved"], dtype=float)
        risk = np.asarray(points["risk"], dtype=float)
        if saved.ndim != 1 or not saved.size or saved.shape != risk.shape or not (
            np.isfinite(saved).all() and np.isfinite(risk).all()
        ):
            raise ValueError(f"{filename}: invalid savings or risk sweep")
        sweeps[grid] = (saved, risk)
    return [Comparison(ceiling, best_savings(*sweeps["matched"], ceiling),
                       best_savings(*sweeps["expanded"], ceiling)) for ceiling in CEILINGS_PCT]


def markdown(rows: list[Comparison]) -> str:
    lines = [
        "# Descriptive LOBO LCBench comparison at common realized risks",
        "",
        f"Compare the full source-cap sweeps in `{ARCHIVES['matched']}` and `{ARCHIVES['expanded']}`. "
        "Each cell takes the highest savings among policies calibrated for capped regret whose realized "
        "target risk meets the ceiling, with zero savings if none qualifies. The selection among archived "
        "policies uses observed LCBench outcomes and is retrospective.",
        "",
        "| Realized capped-regret ceiling (%) | Matched-count saved (%) | Expanded-grid saved (%) |",
        "|---:|---:|---:|",
    ]
    lines.extend(f"| {ceiling:.3f} | {matched:.2f} | {expanded:.2f} |"
                 for ceiling, matched, expanded in rows)
    return "\n".join(lines) + "\n"


def self_check() -> None:
    saved = np.array([10.0, 2.0, 50.0, 3.0])
    risk = np.array([0.01, 0.005, 0.2, 0.008])
    assert best_savings(saved, risk, 0.01) == 10.0
    assert best_savings(saved, risk, 0.005) == 2.0
    assert best_savings(saved, risk, 0.009) == 3.0
    assert best_savings(saved, risk, 0.0) == 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--self-check", action="store_true", help="run only the synthetic checks")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("Common realized-risk self-check passed")
        return
    try:
        args.output.write_text(markdown(compare()), encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Common realized-risk comparison failed: {exc}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
