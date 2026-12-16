"""Audit the TMLR control tables and replay claims against the saved results."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from functools import cache
from itertools import zip_longest
from math import isfinite
from pathlib import Path
from statistics import mean
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper/tmlr/main.tex"
RESULTS = ROOT / "experiments/results/jmlr"
OPERATING = "figures/operating_points.md"
GRID_OPERATING = "figures/operating_points_grids.md"
PAIRED_REPORT = "figures/fixedcap_paired.md"
PAIRED_MATCHED, PAIRED_EXPANDED = "phase2c_paired_union.json", "phase2c_paired_both.json"
PAIRED_NONB_REPORT = "figures/fixedcap_paired_nonb.md"
PAIRED_NONB_MATCHED, PAIRED_NONB_EXPANDED = "phase2c_paired_nonb_union.json", "phase2c_paired_nonb_both.json"
WIDE, FRACTION, PRECHELT, DELAY, NOWMT = (
    f"phase2c_{name}.json" for name in ("widepat", "relonly", "prechelt", "delay", "nowmt_rel")
)
EPOCH = "phase2c_cf3_points.json"
ABSOLUTE = "phase2c.json"
MATCHED = "phase2c_union.json"
FIXED10 = "phase2c_fixed10.json"
LCPFN = "phase2c_lcpfn.json"
LCPFN_REL = "phase2c_lcpfn_rel.json"
BUDGETSTOP = "phase2c_budgetstop.json"
CADENCE = "phase2c_cadence.json"
EXPANDED = "phase2c_cf3_relpat.json"
FIVE_FOLD = "phase2c_cf5_relpat.json"
EXTRA = "phase2c_extra.json"
VETO = "phase2c_veto.json"
COHORT = "phase2_nb201_pd1.json"
RISK_CONFIG = "phase2a_fix.json"
CAPPED, PREMATURE, MEAN = "capped_val_regret_pct", "premature_rate_pct", "val_regret_pct"
RISKS = (CAPPED, PREMATURE)
TEST_DROP = "test_accuracy_drop_pp"
RISK_LABELS = {"Capped regret": CAPPED, "Premature-stop rate": PREMATURE,
               "Mean validation regret": MEAN, "Signed test-accuracy drop": TEST_DROP}
PANELS = {
    "LOWO own v2": "lowo/own_v2", "LOWO LCBench": "lowo/lcbench", "LOWO PD1": "lowo/pd1",
    "LOBO own v2": "lobo/own_v2", "LOBO LCBench": "lobo/lcbench", "LOBO PD1": "lobo/pd1",
    "LOBO NAS-Bench-201": "lobo/nb201", "Pooled": "pooled",
}
PAT, KAN, GL_UP = "Patience x min_delta", "KAN (hindsight)", "Prechelt GL/UP"
FIXED, KAN_VETO, RIDGE_VETO = "Patience + fixed delay", "Patience + KAN veto", "Patience + ridge veto"
OPERATING_POLICIES = ((EXPANDED, PAT), (EXPANDED, KAN), (DELAY, KAN_VETO), (DELAY, RIDGE_VETO), (DELAY, FIXED))
ALPHA = 0.05  # Same cutoff as the star convention in figures_v2.py.
WORDS = {word: str(i) for i, word in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
)}
NUMBER = re.compile(r"(?<!\w)(?:[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|"
                    + "|".join(WORDS) + r")(?!\w)", re.IGNORECASE)
IDENTIFIERS = re.compile(r"\b(?:PD1|own v2|NAS-Bench-201|CIFAR-10-valid|leave-one-benchmark-out)\b|"
                         r"\\(?:cite\w*|ref|label)\{[^}]*\}", re.IGNORECASE)


class Evidence(NamedTuple):
    value: Any
    source: str


@cache
def archive(file: str) -> dict[str, Any]:
    return json.loads((RESULTS / file).read_text(encoding="utf-8"))


def key(file: str, *path: str | int) -> Evidence:
    pointer = "/".join(str(part).replace("~", "~0").replace("/", "~1") for part in path)
    try:
        value: Any = archive(file)
        for part in path:
            value = value[part]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        value = None
    return Evidence(value, f"{file}#/{pointer}")


def derive(value: Any, *sources: Evidence, operation: str) -> Evidence:
    return Evidence(value, f"{operation}({', '.join(dict.fromkeys(s.source for s in sources))})")


def policy(file: str, panel: str, risk: str, method: str, *path: str | int) -> Evidence:
    return key(file, "panels", panel, "comparison", risk, "policies", f"{method} | {risk} | full", *path)


def difference(file: str, panel: str, risk: str, method: str = KAN) -> Evidence:
    return policy(file, panel, risk, method, "minus_patience", "difference")


def holm(file: str, panel: str, risk: str, method: str) -> Evidence:
    # These headline comparisons use full fallback and the across-risk family.
    # p_holm_within_family applies to claims explicitly made within one family.
    result = policy(file, panel, risk, method, "minus_patience", "p_holm_all_risks")
    if result.value is None:
        legacy = policy(file, panel, risk, method, "minus_patience", "p_holm_all")
        return legacy if legacy.value is not None else result
    return result


def significant(evidence: Evidence) -> bool | None:
    return None if evidence.value is None else evidence.value < ALPHA


class Audit:
    def __init__(self, text: str) -> None:
        self.text = text
        self.results: list[tuple[int, str, str]] = []
        self.checked: set[int] = set()

    def record(self, offset: int, status: str, message: str) -> None:
        self.results.append((self.text.count("\n", 0, offset) + 1, status, message))

    def number(self, offset: int, printed: str, expected: Evidence, label: str,
               *corroborating: Evidence) -> None:
        self.checked.add(offset)
        number = WORDS.get(printed.lower(), printed.replace(",", ""))
        status, details = "PASS", []
        for source in (expected, *corroborating):
            try:
                value = float(source.value)
                observed = float(number)
                if not isfinite(value):
                    raise ValueError("nonfinite archive value")
            except (TypeError, ValueError):
                if status != "FAIL":
                    status = "UNMATCHED"
                details.append(source.source)
                continue
            rounded = f"{value:.{len(number.partition('.')[2])}f}"
            wrong_sign = (number.startswith("+") and value < 0) or (number.startswith("-") and value > 0)
            if float(rounded) != observed or wrong_sign:
                status = "FAIL"
            details.append(f"{source.source} = {source.value} (rounds to {rounded})")
        self.record(offset, status, f"{label} {printed} -> {'; '.join(details)}")

    def assertion(self, offset: int, label: str, claimed: bool, actual: bool | None, source: str) -> None:
        status = "UNMATCHED" if actual is None else "PASS" if claimed == actual else "FAIL"
        self.record(offset, status, f"{label} paper={claimed}, archive={actual} -> {source}")

    def numbers(self, offset: int, text: str, expected: list[Evidence], label: str) -> None:
        for match, source in zip_longest(prose_numbers(text), expected):
            if match is None:
                self.record(offset, "UNMATCHED", f"{label} missing paper value -> {source.source}")
            else:
                self.number(offset + match.start(), match[0], source or Evidence(None, "no mapped key"), label)

    def sentence(self, start: str, *expected: Evidence) -> int:
        prefix = r"\s+".join(map(re.escape, start.split())).replace(re.escape("{n}"), NUMBER.pattern)
        match = re.search(prefix + r".*?\.(?=\s|$)", self.text, re.DOTALL)
        if match is None:
            self.record(0, "UNMATCHED", f"missing sentence beginning {start!r}")
            return 0
        if expected:
            self.numbers(match.start(), match[0], list(expected), start)
        return match.start()

    def remaining(self, offset: int, text: str) -> None:
        for match in prose_numbers(text):
            if offset + match.start() not in self.checked:
                self.number(offset + match.start(), match[0], Evidence(None, "no mapped key"), "prose")

    def report(self) -> int:
        counts = Counter(status for _, status, _ in self.results)
        for line, status, message in sorted(self.results, key=lambda result: result[0]):
            print(f"{status} {PAPER.relative_to(ROOT).as_posix()}:{line} {message}")
        print("Summary: " + ", ".join(f"{counts[status]} {status}" for status in ("PASS", "FAIL", "UNMATCHED")))
        return int(bool(counts["FAIL"] or counts["UNMATCHED"]))


def check_table_cell(audit: Audit, offset: int, cell: str, fields: list[tuple[Evidence, Evidence | None]],
                     label: str) -> None:
    if cell.strip() in {"--", "---"}:
        sources = [source for source, _ in fields]
        audit.assertion(offset, f"{label} dash", True,
                        all(s.value is None or not isfinite(s.value) for s in sources),
                        ", ".join(s.source for s in sources))
        return
    for match, field in zip_longest(NUMBER.finditer(cell), fields):
        expected, p_value = field or (Evidence(None, "no mapped key"), None)
        if match is None:
            audit.record(offset, "UNMATCHED", f"{label} missing paper value -> {expected.source}")
            continue
        position = offset + match.start()
        audit.number(position, match[0], expected, label)
        if p_value is not None:
            star = re.match(r"\s*(?:\^\{\*\}|\^\*|\*|\$?\\sig\b)", cell[match.end():])
            audit.assertion(position, f"{label} {match[0]} Holm star", bool(star), significant(p_value),
                            f"{p_value.source} = {p_value.value}")


def control_fields(table: str, panel: str, column: int, risk: str) -> list[tuple[Evidence, Evidence | None]]:
    if table == "delay-control":
        method = (FIXED, KAN_VETO, RIDGE_VETO)[column]
        delta = difference(DELAY, panel, risk, method)
        fields = [(delta, holm(DELAY, panel, risk, method))]
        if delta.value is None or not isfinite(delta.value):
            return fields  # Source usage is displayed only for evaluable target contrasts.
        usage = key(DELAY, "panels", panel, "selection_usage", risk, method)
        percent = derive(None if usage.value is None else 100 * mean(usage.value), usage, operation="100 × mean")
        return [*fields, (percent, None)]
    if table == "controls":
        file = (ABSOLUTE, WIDE, MATCHED, FRACTION, EXPANDED, WIDE, FRACTION)[column]
        if column >= 5:
            return [(difference(file, panel, risk), holm(file, panel, risk, KAN))]
        return [(policy(file, panel, risk, PAT, "area"), None)]
    if column == 1:
        return [(difference(PRECHELT, panel, r, GL_UP), holm(PRECHELT, panel, r, GL_UP)) for r in RISKS]
    return [(policy(PRECHELT, panel, r, GL_UP, "area"), None) for r in RISKS]


def check_tables(audit: Audit, operating: list[str]) -> None:
    tables: Counter[str] = Counter()
    for match in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", audit.text, re.DOTALL):
        table = re.search(r"\\label\{tab:(controls|prechelt|delay-control|operating)\}", match[0])
        if table is None:
            continue
        name = table[1]
        tables[name] += 1
        caption = re.search(r"^\\caption\{(.+)\}$", match[0], re.MULTILINE)
        if caption is not None:
            values = caption_values(name, operating)
            audit.numbers(match.start() + caption.start(1), caption[1], values, f"tab:{name} caption")
            if name != "operating":
                audit.assertion(match.start() + caption.start(1), f"tab:{name} p-value criterion",
                                bool(re.search(r"p\s*<", caption[1])), True, HOLM_CONVENTION)
        risk_label = ""
        row_counts: Counter[tuple[str, str]] = Counter()
        for row in re.finditer(r"^([^\n]+?)\s*\\\\\s*$", match[0], re.MULTILINE):
            for label in RISK_LABELS:
                if rf"\textit{{{label}}}" in row[1]:
                    risk_label = label
            cells = list(re.finditer(r"[^&]+", row[1]))
            panel_label = cells[0][0].strip()
            if panel_label not in PANELS:
                if " & " in row[1] and re.match(r"\s*(?:[\d$+-]|\\\()", cells[1][0]):
                    audit.record(match.start() + row.start(), "UNMATCHED", f"tab:{name} unknown panel {panel_label!r}")
                continue
            panel = PANELS[panel_label]
            if name == "operating":
                index = row_counts[panel_label, risk_label]
                row_counts[panel_label, risk_label] += 1
                check_operating_row(audit, match.start() + row.start(1), row[1], panel_label, risk_label, index, operating)
            else:
                row_counts[panel_label, risk_label] += 1
                if name != "prechelt" and risk_label not in RISK_LABELS:
                    audit.record(match.start() + row.start(), "UNMATCHED", f"tab:{name} missing risk heading")
                    continue
                columns = {"controls": 7, "delay-control": 3, "prechelt": 2}[name]
                if len(cells) != columns + 1:
                    audit.record(match.start() + row.start(), "UNMATCHED", f"tab:{name} {panel_label} expected {columns} data cells")
                for column, cell in enumerate(cells[1:columns + 1]):
                    check_table_cell(audit, match.start() + row.start(1) + cell.start(), cell[0],
                                     control_fields(name, panel, column, RISK_LABELS.get(risk_label, "")),
                                     f"tab:{name} {panel_label} {risk_label}")
        if name in {"controls", "delay-control"}:
            for panel_label in PANELS:
                for risk_label in RISK_LABELS:
                    audit.assertion(match.start(), f"tab:{name} {panel_label} {risk_label} row",
                                    True, row_counts[panel_label, risk_label] == 1, "expected exactly one row")
        if name == "operating":
            for panel_label in ("LOBO LCBench", "LOBO PD1", "LOBO own v2", "Pooled"):
                for risk_label in ("Capped regret", "Premature-stop rate"):
                    audit.assertion(match.start(), f"tab:operating {panel_label} {risk_label} row count",
                                    True, row_counts[panel_label, risk_label] == len(operating_fractions(operating)),
                                    "one row per reported cap")
    for name in ("controls", "delay-control", "prechelt", "operating"):
        audit.assertion(0, f"tab:{name} present once", True, tables[name] == 1, "manuscript table labels")


def operating_rows(lines: list[str], panel: str, risk: str) -> dict[str, list[tuple[int, list[str]]]]:
    report_risk = "Capped validation regret" if risk == "Capped regret" else risk
    prefix = f"| {panel} | {report_risk} |"
    rows: dict[str, list[tuple[int, list[str]]]] = {}
    for i, line in enumerate(lines, 1):
        if line.startswith(prefix):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if len(cells) == 7:
                rows.setdefault(cells[3], []).append((i, cells))
    return rows


def operating_fractions(lines: list[str]) -> list[Evidence]:
    for i, line in enumerate(lines, 1):
        if line.startswith("Full-budget fallback."):
            return [Evidence(m[1], f"{OPERATING}:{i}#cap_fractions[{j}]")
                    for j, m in enumerate(re.finditer(r"(\d+)%", line))]
    return []


def operating_point(panel: str, risk: str, fraction: Evidence, file: str = EXPANDED) -> tuple[int, Evidence]:
    cap_range = key(file, "panels", panel, "comparison", risk, "cap_range")
    saved = policy(file, panel, risk, PAT, "points", "saved")
    if cap_range.value is None or not saved.value or len(saved.value) < 2:
        return 0, derive(None, cap_range, saved, operation="source cap")
    lower, upper = cap_range.value
    caps = [lower + (upper - lower) * (i / (len(saved.value) - 1)) for i in range(len(saved.value))]
    point = min(range(len(caps)), key=lambda i: abs(caps[i] - float(fraction.value) * upper / 100))
    return point, derive(caps[point], cap_range, fraction, operation=f"source cap[{point}]")


def check_operating_row(audit: Audit, offset: int, row: str, panel_label: str,
                        risk_label: str, index: int, lines: list[str]) -> None:
    rows = operating_rows(lines, panel_label, risk_label)
    fractions = operating_fractions(lines)
    label = f"tab:operating {panel_label} {risk_label} row {index + 1}"
    if index >= len(fractions) or any(
        len(rows.get(method, [])) != len(fractions) for _, method in OPERATING_POLICIES
    ):
        audit.record(offset, "UNMATCHED", f"{label} -> {OPERATING}#table")
        return
    risk = RISK_LABELS[risk_label]
    panel = PANELS[panel_label]
    point, cap = operating_point(panel, risk, fractions[index])
    cells = list(re.finditer(r"[^&]+", row))
    if len(cells) != len(OPERATING_POLICIES) + 2:
        audit.record(offset, "UNMATCHED", f"{label} malformed paper row")
        return
    md_rows = [rows[method][index] for _, method in OPERATING_POLICIES]
    md_caps = [Evidence(md[2], f"{OPERATING}:{line}#column[3]") for line, md in md_rows]
    audit.number(offset + cells[1].start(), cells[1][0].strip(), cap, label, *md_caps)
    for (file, method), cell, (md_line, md) in zip(OPERATING_POLICIES, cells[2:], md_rows, strict=True):
        position = offset + cell.start()
        values = re.fullmatch(r"\s*(\d+\.\d+) / (\d+\.\d+)(\\textsuperscript\{\\\(\\dagger\\\)\})?\s*", cell[0])
        if values is None:
            audit.record(position, "UNMATCHED", f"{label} malformed {method} cell")
            continue
        sources = [policy(file, panel, risk, method, "points", field, point) for field in ("saved", "risk")]
        for k, source in enumerate(sources):
            audit.number(position + values.start(k + 1), values[k + 1], source, f"{label} {method}",
                         Evidence(md[4 + k], f"{OPERATING}:{md_line}#column[{5 + k}]"))
        target = sources[1]
        exceeds = None if target.value is None or cap.value is None else target.value > cap.value
        md_flag = md[6]
        matches = None if exceeds is None else md_flag == ("Yes" if exceeds else "No") and bool(values[3]) == exceeds
        audit.assertion(position, f"{label} {method} cap exceedance", True, matches,
                        f"{target.source} > {cap.source} = {exceeds}; Markdown reports {md_flag}")


def folds(file: str) -> Evidence:
    source = key(file, "config", "source_scores")
    match = re.search(r"over (\d+) groups", source.value or "")
    return Evidence(int(match[1]) if match else None, source.source)


HOLM_CONVENTION = "experiments/jmlr/figures_v2.py#table Holm cutoff"


def caption_values(table: str, operating: list[str]) -> list[Evidence]:
    cutoff = Evidence(ALPHA, HOLM_CONVENTION)
    if table == "operating":
        return operating_fractions(operating)
    if table == "delay-control":
        return [cutoff]
    if table == "prechelt":
        return [folds(PRECHELT), cutoff]
    features = key(WIDE, "config", "features")
    return [folds(WIDE), derive(len(features.value), features, operation="len"), cutoff]


def prose_numbers(text: str) -> list[re.Match[str]]:
    text = IDENTIFIERS.sub(lambda m: " " * len(m[0]), text)
    text = re.sub(r"(?<=\d)--(?=\d)", "  ", text)
    # Commas in a LaTeX math list are separators, including before three-digit elements.
    text = re.sub(r"\\\(.*?\\\)", lambda m: m[0].replace(",", " ") if m[0].count(",") > 1 else m[0], text)
    return list(NUMBER.finditer(text))


LC, PD, OWN, POOL = "lobo/lcbench", "lobo/pd1", "lobo/own_v2", "pooled"


def check_fixed_cap_grids(audit: Audit, operating: list[str], grid_report: list[str]) -> None:
    tables = [table for table in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", audit.text, re.DOTALL)
              if r"\label{tab:matched-operating}" in table[0]]
    audit.assertion(0, "Matched-count operating-point table present once", True,
                    len(tables) == 1, "manuscript table labels")
    if len(tables) != 1:
        return
    table = tables[0]
    fractions = operating_fractions(operating)
    policies = ((MATCHED, f"{PAT} (matched-count)"), (FRACTION, f"{PAT} (fraction-only)"))
    rows = list(re.finditer(r"^([^&\n]+) & (.+?)\s*\\\\$", table[0], re.MULTILINE))
    data_rows = [row for row in rows if row[1] != "Risk"]
    expected_risks = [label for label, risk in RISK_LABELS.items() if risk in RISKS]
    audit.assertion(table.start(), "Matched-count table has all risk/cap rows", True,
                    [row[1] for row in data_rows] == [label for label in expected_risks for _ in fractions],
                    f"{OPERATING} and primary risk labels")
    saved_points: dict[str, list[Evidence]] = {file: [] for file, _ in policies}
    for risk_label in expected_risks:
        risk = RISK_LABELS[risk_label]
        report_rows = operating_rows(grid_report, "LOBO LCBench", risk_label)
        paper_rows = [row for row in data_rows if row[1] == risk_label]
        if len(paper_rows) != len(fractions) or any(
            len(report_rows.get(method, [])) != len(fractions) for _, method in policies
        ):
            audit.record(table.start(), "UNMATCHED", f"{risk_label} fixed-cap paper or report rows missing")
            continue
        for index, (row, fraction) in enumerate(zip(paper_rows, fractions, strict=True)):
            archive_points = [operating_point(LC, risk, fraction, file) for file, _ in policies]
            caps = [cap for _, cap in archive_points]
            md_rows = [report_rows[method][index] for _, method in policies]
            numeric_cells = list(re.finditer(r"[^&]+", row[2]))
            offset = table.start() + row.start(2)
            label = f"tab:matched-operating {risk_label} row {index + 1}"
            if len(numeric_cells) != 1 + len(policies):
                audit.record(offset, "UNMATCHED", f"{label} malformed row")
                continue
            cap_cell = numeric_cells[0]
            audit.number(offset + cap_cell.start(), cap_cell[0].strip(), caps[0], label, *caps[1:],
                         *(Evidence(md[2], f"{GRID_OPERATING}:{line}#cap") for line, md in md_rows))
            point_savings = []
            for (file, method), (point, cap), (line, md), cell in zip(
                policies, archive_points, md_rows, numeric_cells[1:], strict=True
            ):
                saved, target = (policy(file, LC, risk, PAT, "points", field, point)
                                 for field in ("saved", "risk"))
                saved_points[file].append(saved)
                point_savings.append(saved)
                numbers = list(NUMBER.finditer(cell[0]))
                if re.fullmatch(r"\s*\d+\.\d+/\d+\.\d+\s*", cell[0]) is None:
                    audit.record(offset + cell.start(), "UNMATCHED", f"{label} malformed {method} cell")
                    continue
                for n, archive_value, column in zip(numbers, (saved, target), (4, 5), strict=True):
                    audit.number(offset + cell.start() + n.start(), n[0], archive_value, f"{label} {method}",
                                 Evidence(md[column], f"{GRID_OPERATING}:{line}#column[{column + 1}]"))
                below = None if None in (target.value, cap.value) else target.value < cap.value
                audit.assertion(offset, f"{label} {method} realized risk below cap", True,
                                below if md[6] == "No" else False, f"{target.source} and {cap.source}")
            matched, fraction_only = point_savings
            higher = None if None in (matched.value, fraction_only.value) else fraction_only.value > matched.value
            audit.assertion(offset, f"{label} fraction-only saves more", True, higher,
                            f"{matched.source} and {fraction_only.source}")
    matched_savings = saved_points[MATCHED]
    complete = len(matched_savings) == len(RISKS) * len(fractions) and all(
        value.value is not None for value in matched_savings
    )
    maximum = max(s.value for s in matched_savings) if complete and matched_savings else None
    max_savings = derive(maximum, *matched_savings, operation="maximum fixed-cap savings")
    audit.sentence("Matched-count patience saves at most", max_savings)
    audit.sentence("Matched-count patience saved at most", max_savings)


class PairedCap(NamedTuple):
    cap: Evidence
    difference: Evidence
    lower: Evidence
    upper: Evidence
    matched_p90: Evidence
    matched_max: Evidence
    expanded_p90: Evidence
    expanded_max: Evidence


def paired_risk_evidence(
    panel: str, risk: str, index: int, cap: Evidence,
    files: tuple[str, str] = (PAIRED_MATCHED, PAIRED_EXPANDED),
) -> list[Evidence]:
    from experiments.jmlr.fixedcap_paired import paired_risk_stats
    from experiments.jmlr.operating_points import FIXED_CAP_KEY

    left, right = (key(file, "panels", panel, FIXED_CAP_KEY, risk, index) for file in files)
    setting = key(RISK_CONFIG, "config", "val_regret_clip_pct" if risk == CAPPED
                  else "premature_regret_threshold_pct")
    sources = (left, right, setting)
    try:
        if (setting.value is None or
                any(f"{point.value['source_cap_pct']:.2f}" != f"{cap.value:.2f}" for point in (left, right))):
            raise ValueError("Missing risk definition or mismatched source caps")
        risks = paired_risk_stats(left.value["workloads"], right.value["workloads"],
                                  clip_pct=setting.value if risk == CAPPED else None,
                                  threshold_pct=setting.value if risk == PREMATURE else None)
    except (KeyError, TypeError, ValueError):
        risks = (None,) * 4
    return [derive(value, *sources, operation=label) for value, label in zip(
        risks, ("matched realized risk", "expanded realized risk", "paired risk lower", "paired risk upper"),
        strict=True,
    )]


def read_paired_report(
    audit: Audit, report_name: str, matched: str, expanded: str,
) -> tuple[str, dict[tuple[str, str], list[PairedCap]]] | None:
    from experiments.jmlr.fixedcap_paired import markdown

    sources = f"{report_name} regenerated from {matched} and {expanded}"
    try:
        report = (RESULTS / report_name).read_text(encoding="utf-8")
        regenerated = markdown(archive(matched), archive(expanded), matched, expanded)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        audit.record(0, "UNMATCHED", f"{sources}: {exc}")
        return None
    audit.assertion(0, "Paired fixed-cap report matches both replay archives", True, report == regenerated, sources)
    for replay, original in ((matched, MATCHED), (expanded, EXPANDED)):
        grid, reference = (key(file, "config", "patience_grid") for file in (replay, original))
        audit.assertion(0, "Paired replay uses the reported patience grid", True,
                        bool(grid.value) and grid.value == reference.value, f"{grid.source}, {reference.source}")

    risks = {"Capped validation regret": "Capped regret", "Premature-stop rate": "Premature-stop rate"}
    points: dict[tuple[str, str], list[PairedCap]] = {}
    for line_number, line in enumerate(regenerated.splitlines(), 1):
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells[0] not in PANELS.values():
            continue
        panel, risk, cap, _, _, delta, ci, *tails = cells
        lower, upper = ci.strip("[]").split(", ")
        fields = (cap, delta, lower, upper, *tails)
        evidence = (Evidence(float(value), f"{report_name}:{line_number}#{field}")
                    for value, field in zip(fields, PairedCap._fields, strict=True))
        points.setdefault((panel, risks[risk]), []).append(PairedCap(*evidence))
    return regenerated, points


def check_lcbench_release_caps(audit: Audit, phrase: str, files: tuple[str, ...]) -> None:
    from experiments.jmlr.operating_points import CAP_FRACTIONS, FIXED_CAP_KEY

    points = [key(files[0], "panels", LC, FIXED_CAP_KEY, risk) for risk in RISKS]
    count = sum(len(archive_points.value or []) for archive_points in points)
    position = audit.sentence(phrase, derive(count, *points, operation="count reported source caps"))
    for file in files:
        for risk, archive_points in zip(RISKS, points, strict=True):
            for fraction, record in zip_longest(CAP_FRACTIONS, archive_points.value or []):
                if fraction is None or record is None:
                    audit.record(position, "UNMATCHED", f"Missing reported cap in {archive_points.source}")
                    continue
                index, cap = operating_point(LC, risk, Evidence(100 * fraction, archive_points.source), file)
                realized = policy(file, LC, risk, PAT, "points", "risk", index)
                audit.assertion(position, "Reported LCBench release-average risk is below cap", True,
                                cap.value == record["source_cap_pct"] and realized.value < cap.value
                                if None not in (cap.value, realized.value) else None,
                                f"{realized.source} = {realized.value}, {cap.source} = {cap.value}")


def check_lcbench_calibration(audit: Audit, cap: Evidence) -> None:
    settings = []
    for file in (PAIRED_EXPANDED, PAIRED_MATCHED):
        upper = key(file, "panels", LC, "comparison", CAPPED, "cap_range", 1)
        fraction = derive(100 * cap.value / upper.value, cap, upper, operation="cap as percent of range")
        index, _ = operating_point(LC, CAPPED, fraction, file)
        choices = key(file, "panels", LC, "folds", "lcbench", "choices", PAT, CAPPED, "full")
        grid = key(file, "config", "patience_grid")
        candidate = choices.value[0][index]
        setting = grid.value[candidate] if len(choices.value) == 1 and 0 <= candidate < len(grid.value) else None
        settings.append(derive(setting, grid, choices, operation="selected patience setting"))

    expanded, matched = settings
    cohort = key(COHORT, "benchmarks", "lcbench")
    horizons = {horizon for workload in cohort.value.values() for horizon in workload["evaluations"]}
    counts = {max(1, round(expanded.value[0] * horizon)) for horizon in horizons}
    effective_count = derive(counts.pop() if len(counts) == 1 else None, cohort, expanded, operation="rounded target count")
    audit.sentence("Source calibration selects",
                   derive(100 * expanded.value[0], expanded, operation="selected fraction in percent"), effective_count)
    position = audit.sentence("The matched-count grid offers the same count",
                              derive(matched.value[0], matched, operation="selected absolute count"))
    matched_grid = key(PAIRED_MATCHED, "config", "patience_grid")
    audit.assertion(position, "Matched-count grid offers the same target setting", True,
                    [effective_count.value, expanded.value[1]] in matched_grid.value, matched_grid.source)


def check_nb_exclusion_workload_risk(audit: Audit, cap: Evidence) -> None:
    from experiments.jmlr.operating_points import FIXED_CAP_KEY

    clip = key(RISK_CONFIG, "config", "val_regret_clip_pct")
    stats = []
    for file in (PAIRED_NONB_EXPANDED, PAIRED_NONB_MATCHED):
        points = key(file, "panels", LC, FIXED_CAP_KEY, CAPPED)
        point = next(row for row in points.value if row["source_cap_pct"] == cap.value)
        workloads = point["workloads"].values()
        regrets = [[value for value in workload["val_regret_pct"].values() if value is not None and isfinite(value)]
                   for workload in workloads]
        clipped = [[min(value, clip.value) for value in group] for group in regrets]
        curve_count = sum(map(len, regrets))
        saved = sum(len(group) * workload["mean_saved_pct"] for group, workload in zip(regrets, workloads, strict=True))
        stats.append((
            derive(saved / curve_count, points, operation="curve-weighted mean savings"),
            derive(sum(map(sum, clipped)) / curve_count, points, clip, operation="release-average capped regret"),
            derive(sum(mean(group) > cap.value for group in clipped), points, clip, cap, operation="workloads above cap"),
            derive(len(workloads), points, operation="count workloads"),
            derive(max(map(max, regrets)), points, operation="maximum uncapped regret"),
        ))

    expanded, matched = stats
    audit.sentence(r"At the {n}\% capped-regret source cap, expanded-grid patience saves", cap, *expanded[:2])
    audit.sentence("Its mean capped regret exceeds", *expanded[2:])
    audit.sentence("Matched-count patience saves {n}", *matched[:4])
    audit.sentence("Its largest per-curve uncapped regret", matched[4])


def check_paired_fixed_caps(audit: Audit, grid_report: list[str]) -> None:
    result = read_paired_report(audit, PAIRED_REPORT, PAIRED_MATCHED, PAIRED_EXPANDED)
    if result is None:
        return
    regenerated, points = result
    sources = f"{PAIRED_REPORT} regenerated from {PAIRED_MATCHED} and {PAIRED_EXPANDED}"

    confidence_level = re.search(r"Pointwise (\d+)%", regenerated)
    level = Evidence(int(confidence_level[1]) if confidence_level else None, f"{PAIRED_REPORT}#confidence level")
    tail_percentile = re.search(r"\| Left P(\d+) \(%\)", regenerated)
    percentile = Evidence(int(tail_percentile[1]) if tail_percentile else None, f"{PAIRED_REPORT}#tail percentile")
    tables = [table for table in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", audit.text, re.DOTALL)
              if r"\label{tab:fixedcap-paired}" in table[0]]
    audit.assertion(0, "Paired fixed-cap table present once", True, len(tables) == 1, "manuscript table labels")
    if len(tables) != 1:
        return
    table = tables[0]
    for pattern, fields, label in (
        (r"^\\caption\{(.+)\}$", [level, percentile], "caption"),
        (r"^(Panel & .+?)\s*\\\\$", [percentile, percentile], "column headings"),
    ):
        match = re.search(pattern, table[0], re.MULTILINE)
        if match is None:
            audit.record(table.start(), "UNMATCHED", f"Paired fixed-cap table missing {label}")
        else:
            numeric_text = re.sub(r"\bP(?=\d+\b)", " ", match[1])
            audit.numbers(table.start() + match.start(1), numeric_text, fields, f"tab:fixedcap-paired {label}")

    risk = ""
    row_counts: Counter[tuple[str, str]] = Counter()
    for row in re.finditer(r"^([^\n]+?)\s*\\\\$", table[0], re.MULTILINE):
        if heading := re.search(r"\\textit\{([^}]+)\}", row[1]):
            risk = heading[1]
            continue
        if " & " not in row[1] or row[1].startswith(("Panel &", "&")):
            continue
        panel, *cells = row[1].split(" & ")
        group = (PANELS.get(panel, ""), risk)
        index = row_counts[group]
        row_counts[group] += 1
        expected_rows = points.get(group, [])
        offset = table.start() + row.start(1) + len(panel) + len(" & ")
        label = f"tab:fixedcap-paired {panel} {risk} row {index + 1}"
        if index >= len(expected_rows) or len(cells) != 9:
            audit.record(offset, "UNMATCHED", f"{label} missing archive row or malformed table row")
            continue
        expected = expected_rows[index]
        realized = paired_risk_evidence(group[0], RISK_LABELS[risk], index, expected.cap)
        columns = [[expected.cap], [expected.difference], [expected.lower, expected.upper],
                   realized[:2], realized[2:], *([field] for field in expected[4:])]
        for cell, fields in zip(cells, columns, strict=True):
            audit.numbers(offset, cell, fields, label)
            offset += len(cell) + len(" & ")
        for method, observed in zip(("matched-count", "expanded"), realized[:2], strict=True):
            report_rows = operating_rows(grid_report, panel, risk).get(f"{PAT} ({method})", [])
            matching = [(line, values) for line, values in report_rows if float(values[2]) == expected.cap.value]
            if len(matching) == 1 and observed.value is not None:
                line, values = matching[0]
                audit.assertion(offset, f"{label} {method} risk agrees with operating points", True,
                                f"{observed.value:.3f}" == values[5], f"{observed.source}, {GRID_OPERATING}:{line}")
            else:
                audit.record(offset, "UNMATCHED", f"{label} missing {method} risk in both sources")
    audit.assertion(table.start(), "Paired fixed-cap table has every archived row", True,
                    row_counts == Counter({group: len(rows) for group, rows in points.items()}), sources)

    lcb = [row for (panel, _risk), rows in points.items() if panel == LC for row in rows]
    pd1_capped = points.get((PD, "Capped regret"), [])
    all_rows = [row for rows in points.values() for row in rows]
    if not lcb or not pd1_capped:
        audit.record(table.start(), "UNMATCHED", f"Missing LOBO LCBench or LOBO PD1 capped-regret rows in {sources}")
        return
    null = Evidence(0, "null savings difference")
    differences = [row.difference for row in lcb]
    audit.sentence("Across the reported LOBO LCBench caps",
                   min(differences, key=lambda e: e.value), max(differences, key=lambda e: e.value))
    position = audit.sentence(r"All {n} pointwise paired", Evidence(len(lcb), sources), level, null)
    audit.assertion(position, "Every LOBO LCBench interval is above zero", True,
                    all(row.lower.value > 0 for row in lcb), sources)
    position = audit.sentence("The LOBO PD1 capped-regret savings intervals include", null,
                              Evidence(sum(row.lower.value <= 0 <= row.upper.value for row in pd1_capped), sources))
    audit.assertion(position, "Every LOBO PD1 capped-regret interval includes zero", True,
                    all(row.lower.value <= 0 <= row.upper.value for row in pd1_capped), sources)
    pd1 = [row for (panel, _risk), rows in points.items() if panel == PD for row in rows]
    audit.sentence("Across the full-source paired comparisons, the expanded-grid P90",
                   max((row.expanded_p90 for row in all_rows), key=lambda e: e.value),
                   max((row.expanded_max for row in lcb), key=lambda e: e.value),
                   max((row.expanded_max for row in pd1), key=lambda e: e.value))
    lcb_first = lcb[0]
    realized = paired_risk_evidence(LC, CAPPED, 0, lcb_first.cap)
    lcb_grid = operating_rows(grid_report, "LOBO LCBench", "Capped regret")
    savings = []
    for method in ("expanded", "matched-count"):
        matches = [(line, row[4]) for line, row in lcb_grid.get(f"{PAT} ({method})", [])
                   if float(row[2]) == lcb_first.cap.value]
        line, saved = matches[0] if len(matches) == 1 else (0, None)
        savings.append(Evidence(saved, f"{GRID_OPERATING}:{line}#{method} savings"))
    audit.sentence(r"At the {n}\% LOBO LCBench capped-regret source cap",
                   lcb_first.cap, savings[0], realized[1], savings[1], realized[0])
    check_lcbench_calibration(audit, lcb_first.cap)
    check_lcbench_release_caps(audit, "Release-average risk stayed below", (PAIRED_EXPANDED, PAIRED_MATCHED, FRACTION))
    pd1_caps = points.get((PD, "Premature-stop rate"), [])
    pd1_risks = [paired_risk_evidence(PD, PREMATURE, i, row.cap)[1] for i, row in enumerate(pd1_caps)]
    position = audit.sentence("On LOBO PD1, expanded-grid patience exceeds every displayed premature-stop cap")
    audit.assertion(position, "Every displayed LOBO PD1 premature-stop cap is exceeded", True,
                    all(risk.value > row.cap.value for risk, row in zip(pd1_risks, pd1_caps, strict=True))
                    if pd1_caps and all(risk.value is not None for risk in pd1_risks) else None,
                    ", ".join(s.source for s in pd1_risks))
    check_paired_nb_exclusion(audit, {risk: rows for (panel, risk), rows in points.items() if panel == LC})


def check_paired_nb_exclusion(audit: Audit, full_source: dict[str, list[PairedCap]]) -> None:
    from experiments.jmlr.operating_points import CAP_FRACTIONS, FIXED_CAP_KEY

    result = read_paired_report(audit, PAIRED_NONB_REPORT, PAIRED_NONB_MATCHED, PAIRED_NONB_EXPANDED)
    if result is None:
        return
    regenerated, points = result
    sources = f"{PAIRED_NONB_MATCHED}, {PAIRED_NONB_EXPANDED}, and {PAIRED_NONB_REPORT}"
    sensitivity = {risk: rows for (panel, risk), rows in points.items() if panel == LC}
    expected_caps = {risk: [row.cap.value for row in rows] for risk, rows in full_source.items()}
    actual_caps = {risk: [row.cap.value for row in rows] for risk, rows in sensitivity.items()}
    audit.assertion(0, "Source exclusion reports every full-source LOBO LCBench cap", True,
                    actual_caps == expected_caps and len(sensitivity) == len(points), sources)

    nb_workload = "nb201/cifar10-valid"
    nb_budget = key(COHORT, "benchmarks", "nb201", nb_workload, "evaluations", 0)
    target_count = key(PAIRED_NONB_EXPANDED, "panels", LC, "target_curves")
    position = audit.sentence("Recalibrating both grids without the", nb_budget, target_count)
    for replay, original in ((PAIRED_NONB_MATCHED, PAIRED_MATCHED), (PAIRED_NONB_EXPANDED, PAIRED_EXPANDED)):
        excluded = key(replay, "config", "excluded_workloads")
        full_excluded = key(original, "config", "excluded_workloads")
        audit.assertion(position, "NAS-Bench-201 is the sole source exclusion", True,
                        excluded.value == [nb_workload] and full_excluded.value == [],
                        f"{excluded.source}, {full_excluded.source}")
        for risk in RISKS:
            before, after = (key(file, "panels", LC, FIXED_CAP_KEY, risk) for file in (original, replay))
            for left, right in zip_longest(before.value or [], after.value or []):
                before_workloads = left["workloads"] if left else {}
                after_workloads = right["workloads"] if right else {}
                audit.assertion(position, "Source exclusion preserves the target curves", True,
                                before_workloads.keys() == after_workloads.keys()
                                and all(group["val_regret_pct"].keys() == after_workloads[name]["val_regret_pct"].keys()
                                        for name, group in before_workloads.items())
                                and sum(len(group["val_regret_pct"]) for group in after_workloads.values())
                                == target_count.value, f"{before.source}, {after.source}, {target_count.source}")

    position = audit.sentence("The expanded grid still selects budget-fraction settings", Evidence(0, "null savings difference"))
    fraction_grid = key(FRACTION, "config", "patience_grid")
    chosen_grid = key(PAIRED_NONB_EXPANDED, "config", "patience_grid")
    folds = key(PAIRED_NONB_EXPANDED, "panels", LC, "folds")
    for risk in RISKS:
        for fraction in CAP_FRACTIONS:
            index, cap = operating_point(LC, risk, Evidence(100 * fraction, "reported source-cap fractions"),
                                         PAIRED_NONB_EXPANDED)
            choices = key(PAIRED_NONB_EXPANDED, "panels", LC, "folds", "lcbench", "choices", PAT, risk, "full")
            selected = [seed[index] for seed in choices.value] if choices.value else []
            audit.assertion(position, f"Source exclusion selects a budget fraction at {risk} cap {cap.value}", True,
                            bool(selected) and set(folds.value or {}) == {"lcbench"}
                            and all(0 <= i < len(chosen_grid.value) and chosen_grid.value[i] in fraction_grid.value
                                    for i in selected), f"{choices.source}, {chosen_grid.source}, {fraction_grid.source}")
    audit.assertion(position, "Every source-exclusion interval is above zero", True,
                    bool(sensitivity) and all(row.lower.value > 0 and row.difference.value > 0
                                              for rows in sensitivity.values() for row in rows), sources)
    position = audit.sentence("The savings advantage is smaller at each capped-regret cap after the exclusion")
    capped = sensitivity.get("Capped regret", [])
    full_capped = full_source.get("Capped regret", [])
    audit.assertion(position, "Source exclusion reduces the savings difference at every capped-regret cap", True,
                    bool(capped) and len(capped) == len(full_capped)
                    and all(row.difference.value < full.difference.value for row, full in zip(capped, full_capped)),
                    f"{PAIRED_REPORT}, {sources}")
    if capped:
        check_nb_exclusion_workload_risk(audit, max(capped, key=lambda row: row.cap.value).cap)
    check_lcbench_release_caps(audit, "Both grids' release-average risks stay below",
                               (PAIRED_NONB_EXPANDED, PAIRED_NONB_MATCHED))

    label = "tab:fixedcap-nb-exclusion"
    tables = [table for table in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", audit.text, re.DOTALL)
              if rf"\label{{{label}}}" in table[0]]
    audit.assertion(0, "Source-exclusion table present once", True, len(tables) == 1, "manuscript table labels")
    if len(tables) != 1:
        return
    table = tables[0]
    confidence = re.search(r"Pointwise (\d+)%", regenerated)
    level = Evidence(int(confidence[1]) if confidence else None, f"{PAIRED_NONB_REPORT}#confidence level")
    caption = re.search(r"^\\caption\{(.+)\}$", table[0], re.MULTILINE)
    if caption is None:
        audit.record(table.start(), "UNMATCHED", f"{label} missing caption")
    else:
        audit.numbers(table.start() + caption.start(1), caption[1], [level], f"{label} caption")
    risk_claim = audit.sentence("The savings advantage persisted after recalibration")
    replay_files = (PAIRED_NONB_MATCHED, PAIRED_NONB_EXPANDED)
    counts: Counter[str] = Counter()
    for row in re.finditer(r"^([^\n&]+) & (.+?)\s*\\\\$", table[0], re.MULTILINE):
        risk_label = row[1]
        if risk_label == "Risk":
            continue
        index = counts[risk_label]
        counts[risk_label] += 1
        rows = sensitivity.get(risk_label, [])
        offset = table.start() + row.start(2)
        cells = row[2].split(" & ")
        row_label = f"{label} {risk_label} row {index + 1}"
        if index >= len(rows) or index >= len(CAP_FRACTIONS) or len(cells) != 6:
            audit.record(offset, "UNMATCHED", f"{row_label} missing archive row or malformed table row")
            continue
        expected = rows[index]
        risk = RISK_LABELS[risk_label]
        fraction = Evidence(100 * CAP_FRACTIONS[index], "experiments/jmlr/operating_points.py#CAP_FRACTIONS")
        saved = []
        for file in replay_files:
            point, cap = operating_point(LC, risk, fraction, file)
            audit.assertion(offset, f"{row_label} archive cap matches", True,
                            cap.value == expected.cap.value if cap.value is not None else None,
                            f"{cap.source}, {expected.cap.source}")
            saved.append(policy(file, LC, risk, PAT, "points", "saved", point))
        matched_risk, expanded_risk, *_ = paired_risk_evidence(LC, risk, index, expected.cap, replay_files)
        if risk == CAPPED:
            audit.assertion(risk_claim, f"Expanded grid has higher capped regret at {expected.cap.value}%", True,
                            expanded_risk.value > matched_risk.value
                            if None not in (expanded_risk.value, matched_risk.value) else None,
                            f"{matched_risk.source}, {expanded_risk.source}")
        columns = ([expected.cap], saved, [matched_risk, expanded_risk],
                   [expected.matched_max, expected.expanded_max], [expected.difference],
                   [expected.lower, expected.upper])
        for cell, fields in zip(cells, columns, strict=True):
            audit.numbers(offset, cell, fields, row_label)
            offset += len(cell) + len(" & ")
    audit.assertion(table.start(), "Source-exclusion table has every archived row", True,
                    counts == Counter({risk: len(rows) for risk, rows in sensitivity.items()}), sources)
    audit.remaining(table.start(), table[0])


def check_matched_count(audit: Audit, fraction_grid: Evidence) -> None:
    grid = key(MATCHED, "config", "patience_grid")
    settings = grid.value or []
    count = derive(len({k for k, _ in settings}), grid, operation="count distinct absolute counts")
    definition = audit.sentence("The matched-count grid uses", count)
    audit.assertion(definition, "matched-count and fraction-only delta sets agree", True,
                    {d for _, d in settings} == {d for _, d in fraction_grid.value},
                    f"{grid.source}, {fraction_grid.source}")

    files = (MATCHED, FRACTION, EXPANDED, ABSOLUTE)
    areas = {
        (panel, risk): [policy(file, panel, risk, PAT, "area") for file in files]
        for panel in PANELS.values() for risk in RISKS
    }
    example = audit.sentence("On LOBO LCBench, matched-count patience yields",
                             *(areas[LC, risk][index] for index in (0, 1, 3) for risk in RISKS))
    recovery = audit.sentence("It recovers less than half the fraction-only gain")
    nb201 = audit.sentence("On LOBO NAS-Bench-201, all patience grids tie")
    lowo = audit.sentence("It slightly exceeds expanded-grid patience")

    for (panel, risk), evidence in areas.items():
        source = ", ".join(f"{area.source} = {area.value}" for area in evidence)
        if any(area.value is None or not isfinite(area.value) for area in evidence):
            audit.record(example, "UNMATCHED", f"missing primary area for {panel} ({risk}) -> {source}")
            continue
        matched, fraction, expanded, absolute = (area.value for area in evidence)
        label = f"{panel} ({risk})"
        if (panel.startswith("lobo/") and panel != "lobo/nb201") or panel == POOL:
            audit.assertion(example, f"{label} matched-count area below fraction-only and expanded", True,
                            matched < min(fraction, expanded), source)
        if panel == LC:
            audit.assertion(example, f"{label} fraction-only and expanded areas agree", True,
                            fraction == expanded, source)
        if panel in (OWN, PD, "lowo/pd1", POOL):
            audit.assertion(recovery, f"{label} recovers less than half the fraction-only gain", True,
                            matched - absolute < (fraction - absolute) / 2, source)
        if panel == "lobo/nb201":
            ties = matched == absolute if risk == CAPPED else matched == fraction == expanded == absolute
            audit.assertion(nb201, f"{label} matched-count area ties stated grids", True, ties, source)
        if panel in ("lowo/lcbench", "lowo/own_v2"):
            comparison = matched == expanded if (panel, risk) == ("lowo/own_v2", PREMATURE) else matched > expanded
            audit.assertion(lowo, f"{label} matched-count comparison with expanded", True, comparison, source)


def check_prose(audit: Audit, operating: list[str]) -> None:
    write = audit.sentence
    cohorts = key(COHORT, "benchmarks")
    workloads = [w for benchmark in cohorts.value.values() for w in benchmark.values()]
    definitions = [key(RISK_CONFIG, "config", k) for k in ("val_regret_clip_pct", "premature_regret_threshold_pct")]
    features = key(EXPANDED, "config", "features")
    feature_count = derive(len(features.value), features, operation="len")
    before_wmt = [difference(DELAY, LC, r, KAN_VETO) for r in RISKS]
    after_wmt = [difference(NOWMT, LC, r, KAN_VETO) for r in RISKS]
    wmt_p = [holm(NOWMT, LC, r, KAN_VETO) for r in RISKS]
    own_veto = [difference(DELAY, OWN, r, KAN_VETO) for r in (MEAN, PREMATURE)]

    write("we replay stopping on", derive(sum(w["curves"] for w in workloads), cohorts, operation="sum workload curves"),
          derive(len(workloads), cohorts, operation="count workloads"))
    write("Capped regret averages validation regret capped at", *definitions)
    write("The per-curve clipping limit is", definitions[0])
    figure_source = ROOT / "experiments/jmlr/figures_v2.py"
    cutoff = re.search(r'delta\["p_holm_all_risks"\]\s*<\s*(\d+\.\d+)',
                       figure_source.read_text(encoding="utf-8"))
    percentile_source = ROOT / "experiments/jmlr/phase2_public.py"
    percentiles = re.search(r"np\.percentile\(finite, \[([\d.]+), ([\d.]+)\]\)",
                            percentile_source.read_text(encoding="utf-8"))
    interval = float(percentiles[2]) - float(percentiles[1]) if percentiles else None
    comparison_caption = re.search(r"^\\newcommand\{\\comparisoncaption\}\{(.+)\}$", audit.text, re.MULTILINE)
    if comparison_caption is None:
        audit.record(0, "UNMATCHED", "missing comparison caption macro")
    else:
        audit.numbers(comparison_caption.start(1), comparison_caption[1],
                      [Evidence(interval, "experiments/jmlr/phase2_public.py bootstrap percentiles"),
                       Evidence(cutoff[1] if cutoff else None, HOLM_CONVENTION)],
                      "comparison caption")
    extra_features = key(EXTRA, "config", "features")
    extra_count = derive(len(extra_features.value), extra_features, operation="len")
    write("On secondary mean regret, the", extra_count, difference(EXTRA, LC, MEAN),
          policy(EXTRA, LC, MEAN, PAT, "area"))
    write("On PD1, the {n}-feature KAN has", extra_count)
    cluster_counts = [derive(len(cohorts.value[cohort]), key(COHORT, "benchmarks", cohort), operation="count workloads")
                      for cohort in ("own_v2", "nb201")]
    write("Intervals for the locally recorded own v2 cohort", *cluster_counts)
    write("On LOBO own v2, the KAN veto changes", *own_veto, cluster_counts[0])
    write("Percentile-based contrasts in the original", feature_count)
    write(r"Table~\ref{tab:main} summarizes", feature_count)

    nb_budget = key(COHORT, "benchmarks", "nb201", "nb201/cifar10-valid", "evaluations", 0)
    grid = key(WIDE, "config", "patience_grid")
    expanded = key(EXPANDED, "config", "patience_grid")
    counts = sorted({k for k, _ in grid.value})
    epoch_max = derive(max(k for k, _ in expanded.value), expanded, operation="max epoch count")
    # The descriptive envelope stores per-setting risks in the epoch-grid order.
    epoch_settings = [(k, delta) for k, delta in grid.value if k <= epoch_max.value]
    envelope = [key(EPOCH, "panels", "lobo/nb201", "comparison", r, "policies",
                    f"{PAT} | envelope", "points", "risk") for r in RISKS]
    capped, premature = (series.value for series in envelope)
    premature_at_max = [v for (k, _), v in zip(epoch_settings, premature, strict=True) if k == epoch_max.value]
    write("On NAS-Bench-201, whose budget is", nb_budget, epoch_max,
          derive(min(premature_at_max), envelope[1], grid, operation="min premature-stop rate at max epoch count"))
    write("The lowest capped regret across that grid", derive(min(capped), envelope[0], operation="min"),
          key(EPOCH, "panels", "lobo/nb201", "comparison", CAPPED, "cap_range", 1))
    savings = [policy(EPOCH, LC, r, PAT, "points", "saved") for r in RISKS]
    write("At every corresponding cap, the fallback", derive(max(max(s.value) for s in savings), *savings, operation="max"))
    kan_tolerance = key(RISK_CONFIG, "config", "tau")
    kan_tolerance_pct = derive(100 * kan_tolerance.value, kan_tolerance, operation="fraction to percent")
    write("On held-out LCBench, frontier areas for capped regret",
          *(policy(EXPANDED, LC, r, m, "area") for m in (PAT, KAN) for r in RISKS),
          feature_count, kan_tolerance_pct)
    totals = [Evidence(m[j], f"{OPERATING}:{i}#exceeds_count[{j - 1}]")
              for i, line in enumerate(operating, 1)
              if line.startswith((f"- {PAT} ", f"- {KAN} "))
              if (m := re.search(r"exceeds the source cap in (\d+) of (\d+) cells", line)) for j in (1, 2)]
    displayed_panels = {line.split("|")[1].strip() for line in operating
                        if line.startswith("| ") and "---" not in line and "Panel" not in line}
    shown = derive(len(displayed_panels), Evidence(None, OPERATING), operation="count displayed panels")
    write("At the reported source caps", shown, *totals[:2])
    write("It exceeded the cap in", *totals[2:], feature_count, kan_tolerance_pct)
    all_counts = []
    for method in (PAT, KAN):
        hits, cells = 0, 0
        for p in PANELS.values():
            for r in RISKS:
                lo, hi = key(EXPANDED, "panels", p, "comparison", r, "cap_range").value
                caps = [lo + (hi - lo) * i / 20 for i in range(21)]
                risk = policy(EXPANDED, p, r, method, "points", "risk").value
                for f in (0.25, 0.5, 0.75):
                    i = min(range(21), key=lambda j: abs(caps[j] - f * hi))
                    hits += risk[i] > caps[i]
                    cells += 1
        all_counts += [derive(hits, key(EXPANDED, "panels"), operation=f"{method} exceedances over all panels"),
                       derive(cells, key(EXPANDED, "panels"), operation="cells over all panels")]
    write("Across all eight panels at the same caps", derive(len(PANELS), key(EXPANDED, "panels"), operation="count panels"), *all_counts)
    veto_savings = {risk: Counter() for risk in RISKS}
    point_sources = []
    for risk in RISKS:
        for fraction in operating_fractions(operating):
            point, cap = operating_point(LC, risk, fraction)
            baseline = policy(DELAY, LC, risk, PAT, "points", "saved", point)
            for method in (KAN_VETO, RIDGE_VETO):
                saved = policy(DELAY, LC, risk, method, "points", "saved", point)
                target = policy(DELAY, LC, risk, method, "points", "risk", point)
                point_sources.extend((cap, baseline, saved, target))
                if all(source.value is not None for source in (cap, baseline, saved, target)):
                    veto_savings[risk][method] += saved.value > baseline.value and (
                        risk == CAPPED or target.value < cap.value
                    )
    premature_gains = veto_savings[PREMATURE]
    complete = bool(point_sources) and all(source.value is not None for source in point_sources)
    common_count = (
        premature_gains[KAN_VETO]
        if complete and premature_gains[KAN_VETO] == premature_gains[RIDGE_VETO]
        else None
    )
    count = derive(common_count, *point_sources, operation="LCBench veto savings gains at fixed source caps")
    offset = write("Both vetoes save more than expanded-grid patience", count)
    audit.assertion(offset, "No LCBench veto savings gain at fixed capped-regret caps", True,
                    not any(veto_savings[CAPPED].values()) if complete else None, DELAY)
    frontier_caption = re.search(r"^\\caption\{(Source-cap operating points for LOBO LCBench with full-budget fallback\..*)\}$", audit.text, re.MULTILINE)
    if frontier_caption:
        audit.numbers(frontier_caption.start(1), frontier_caption[1], [*definitions, feature_count], "frontier caption")

    write("We replay {n} exploratory control grids", Evidence(len((WIDE, FRACTION)), f"count({WIDE}, {FRACTION})"), folds(WIDE))
    epochs = [counts[0], epoch_max.value, *(k for k in counts if k > epoch_max.value)]
    write("The wide absolute-count grid extends counts", *(derive(k, grid, operation="ordered distinct counts") for k in epochs))
    fractions = key(FRACTION, "config", "patience_grid")
    check_matched_count(audit, fractions)
    write("The fraction-only grid uses", derive(len({k for k, _ in fractions.value}), fractions, operation="count distinct fractions"))
    write("Both controls pair each setting", *(derive(round(100 * d, 6), grid, fractions, operation="ordered distinct deltas as percent")
                                             for d in sorted({d for _, d in grid.value})))
    write("On LOBO LCBench, widening the absolute-count grid", *(policy(f, LC, r, PAT, "area") for f in (EPOCH, WIDE) for r in RISKS))
    area_pairs = [[(policy(FRACTION, p, r, PAT, "area"), policy(EXPANDED, p, r, PAT, "area"))
                   for r in RISKS] for p in PANELS.values()]
    exact_matches = sum(all(a.value is not None and a.value == b.value for a, b in panel) for panel in area_pairs)
    displayed_matches = sum(all(a.value is not None and b.value is not None and f"{a.value:.1f}" == f"{b.value:.1f}"
                                for a, b in panel) for panel in area_pairs)
    matching_areas = derive(displayed_matches, *(s for panel in area_pairs for pair in panel for s in pair),
                            operation="count panels with equal displayed areas")
    overlap = derive(len(archive(FRACTION)["panels"].keys() & archive(EXPANDED)["panels"].keys()),
                     key(FRACTION, "panels"), key(EXPANDED, "panels"), operation="count overlapping panels")
    write("The fraction-only grid reaches", *(policy(FRACTION, LC, r, PAT, "area") for r in RISKS))
    position = write("Fraction-only and expanded-grid patience had the same displayed areas on both primary risks in",
                     matching_areas, overlap)
    audit.assertion(position, "equal areas before and after rounding", True, exact_matches == displayed_matches,
                    f"{FRACTION}, {EXPANDED}: {exact_matches} exact and {displayed_matches} displayed matches")
    write("In {n} of {n} overlapping panels", matching_areas, overlap)
    for start, panel, risks in (("On LOWO own v2, fraction-only", "lowo/own_v2", RISKS),
                               ("On LOWO LCBench its areas", "lowo/lcbench", RISKS),
                               ):
        write(start, *(policy(f, panel, r, PAT, "area") for f in (FRACTION, EXPANDED) for r in risks))
    write("On LOBO PD1, adding", *(policy(f, PD, TEST_DROP, PAT, "area") for f in (EXPANDED, FRACTION)))
    pd1_conversion = key(COHORT, "conversion", "pd1", "datasets")
    pd1_coverage = [w["complete_test_accuracy_curves"] for w in pd1_conversion.value.values()]
    covered_pd1_curves = derive(sum(pd1_coverage), pd1_conversion, operation="sum curves with complete test accuracy")
    write("This descriptive grid comparison uses", covered_pd1_curves)
    write("The divergent trials account for",
          derive(sum(w["excluded_incomplete_status"] for w in pd1_conversion.value.values()), pd1_conversion,
                 operation="sum divergent trials"),
          derive(sum(w["source_trials"] for w in pd1_conversion.value.values()), pd1_conversion,
                 operation="sum source trials"),
          derive(len(pd1_coverage), pd1_conversion, operation="count retained workloads"))
    converter = "experiments/jmlr/pd1_convert.py"
    min_configs = re.search(r"^MIN_POINTS, MIN_CONFIGS, MAX_CONFIGS = \d+, (\d+), \d+$",
                            (ROOT / converter).read_text(encoding="utf-8"), re.MULTILINE)
    write("We retain workloads with at least", Evidence(min_configs[1] if min_configs else None,
                                                       f"{converter}#MIN_CONFIGS"))
    fixed_max = [derive(max(policy(FIXED10, p, r, PAT, "area").value for p in PANELS.values()),
                        *(policy(FIXED10, p, r, PAT, "area") for p in PANELS.values()), operation="max area over panels")
                 for r in RISKS]
    fixed_grid = key(FIXED10, "config", "patience_grid")
    write("In these replays, the untuned", derive(100 * fixed_grid.value[0][0], fixed_grid, operation="fraction as percent"),
          derive(fixed_grid.value[0][1], fixed_grid, operation="min delta"))
    write("A third control fixes patience at", derive(100 * fixed_grid.value[0][0], fixed_grid, operation="fraction as percent"),
          derive(fixed_grid.value[0][1], fixed_grid, operation="min delta"))
    write("Its frontier areas for capped regret and the premature-stop rate are",
          *(policy(FIXED10, LC, r, PAT, "area") for r in RISKS), *fixed_max,
          *(policy(EXPANDED, "lowo/lcbench", r, PAT, "area") for r in RISKS))
    standalone_deltas = [
        difference(file, panel, risk, method)
        for file in (EXPANDED, EXTRA)
        for panel, report in archive(file)["panels"].items()
        for risk in RISKS
        for name in report.get("comparison", {}).get(risk, {}).get("policies", {})
        if name.endswith(" | full")
        and (method := name.split(" | ")[0]) != PAT and "veto" not in method and "delay" not in method
    ]
    observed = [delta.value for delta in standalone_deltas if delta.value is not None]
    for phrase in ("Standalone scores generally had lower", "Standalone hindsight scores generally have lower",
                   "Standalone hindsight scores generally had lower"):
        audit.assertion(write(phrase), "Most standalone frontier contrasts favor expanded-grid patience", True,
                        sum(delta < 0 for delta in observed) > len(observed) / 2 if observed else None,
                        f"{EXPANDED}, {EXTRA}")
    lcpfn = "LC-PFN (probability of improvement)"
    lcpfn_gains = [(LC, CAPPED), (LC, PREMATURE), ("lobo/nb201", CAPPED)]
    write("In the same comparison it gains", *(difference(LCPFN, pn, r, lcpfn) for pn, r in lcpfn_gains))
    rel_panels = list(archive(LCPFN_REL)["panels"])
    both_worse = sum(all(difference(LCPFN_REL, pn, r, lcpfn).value < 0 for r in RISKS) for pn in rel_panels)
    write("Against expanded-grid patience, this LC-PFN adaptation has lower frontier areas",
          derive(both_worse, key(LCPFN_REL, "panels"), operation="panels with both primary areas lower"),
          derive(len(rel_panels), key(LCPFN_REL, "panels"), operation="count panels"))
    write(r"It gains \(", difference(LCPFN_REL, LC, MEAN, lcpfn), policy(LCPFN_REL, LC, MEAN, PAT, "area"))
    fx = "Fixed-fraction stop"
    fractions = key(BUDGETSTOP, "config", "fractions")
    write("It stops at evaluation", *(derive(q, fractions, operation="stop fraction") for q in fractions.value))
    fx_panels = list(archive(BUDGETSTOP)["panels"])
    fx_worse = sum(all(difference(BUDGETSTOP, pn, r, fx).value < 0 for r in RISKS)
                   for pn in fx_panels)
    write("Fixed-fraction stopping trails expanded-grid patience",
          derive(fx_worse, key(BUDGETSTOP, "panels"), operation="panels with both primary areas lower"),
          derive(len(fx_panels), key(BUDGETSTOP, "panels"), operation="count panels"))
    write("On LOBO LCBench its frontier areas for capped regret and the premature-stop rate are",
          *(policy(BUDGETSTOP, LC, r, m, "area") for m in (fx, PAT) for r in RISKS))
    gc = "Patience at gate checks"
    write("On LOBO LCBench this timing change alone raises", difference(CADENCE, LC, PREMATURE, gc),
          derive(-difference(CADENCE, LC, CAPPED, gc).value, difference(CADENCE, LC, CAPPED, gc), operation="negate"))
    write("The calibrated KAN veto policy gained", difference(DELAY, LC, PREMATURE, KAN_VETO))
    others = [difference(CADENCE, pn, r, gc) for pn in archive(CADENCE)["panels"] if pn != LC for r in RISKS]
    write("Elsewhere, gate-check timing changes the frontier area of expanded-grid patience by at most",
          derive(max(abs(e.value) for e in others), *others, operation="max abs difference outside LOBO LCBench"))
    grid_md = GRID_OPERATING
    grid_lines = (RESULTS / grid_md).read_text(encoding="utf-8").splitlines()
    grid_rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
                 for line in grid_lines if line.startswith("| LOBO LCBench |")]
    def grid_saved(label: str) -> list[float]:
        return [float(r[4]) for r in grid_rows if r[3] == label]
    frac = grid_saved("Patience x min_delta (fraction-only)") + grid_saved("Patience x min_delta (expanded)")
    caps_ok = all(r[6] == "No" for r in grid_rows if r[3] in ("Patience x min_delta (fraction-only)", "Patience x min_delta (expanded)"))
    audit.assertion(audit.sentence("At each of the six reported source caps"), "fraction grids below cap at LOBO LCBench caps", True, caps_ok, grid_md)
    src = Evidence(None, grid_md)
    cap_count = derive(len(grid_saved("Fixed-fraction stop")), src, operation="count caps")
    min_saved = derive(min(frac), src, operation="min saved")
    max_saved = derive(max(frac), src, operation="max saved")
    write("At each of the six reported source caps", cap_count, min_saved, max_saved)
    write("On held-out Learning Curve Benchmark", min_saved, max_saved)
    write("At those caps, absolute-count patience saves nothing",
          derive(max(grid_saved("Patience x min_delta (wide absolute-count)")), src, operation="max saved"),
          derive(max(grid_saved("Fixed-fraction stop")), src, operation="max saved"))
    audit.assertion(audit.sentence("At those caps, absolute-count patience saves nothing"), "absolute-count saves nothing", True,
                    max(grid_saved("Patience x min_delta (absolute-count)")) == 0.0, grid_md)
    write("The {n}-feature KAN remains ahead", feature_count)

    candidates = key(PRECHELT, "config", "prechelt", "candidates")
    write("We compare expanded-grid patience", folds(PRECHELT))
    write("Source calibration jointly considers",
          *(derive(sum(c["rule"] == r for c in candidates.value), candidates, operation=f"count {r}")
            for r in ("GL", "UP")))
    prechelt_areas = [difference(PRECHELT, p, CAPPED, GL_UP) for p in PANELS.values()]
    write("The adapted GL/UP baseline trails", derive(sum(a.value < 0 for a in prechelt_areas), *prechelt_areas, operation="count deficits"))

    def grid_values(rule: str, field: str) -> list[float]:
        return sorted({c[field] for c in candidates.value if c["rule"] == rule})

    write("The generalization-loss (GL) rule", *(derive(v, candidates, operation="GL threshold")
                                                for v in grid_values("GL", "alpha")))
    strips = grid_values("UP", "k")
    write("UP stops after", *(derive(v, candidates, operation="UP consecutive increases")
                              for v in grid_values("UP", "s")))
    write("We test strip lengths of",
          *(derive(k, candidates, operation="absolute UP strip length") for k in strips if k >= 1),
          *(derive(100 * k, candidates, operation="UP strip percent") for k in strips if k < 1))
    strip_rule = key(PRECHELT, "config", "prechelt", "strip_length")
    minimum = re.search(r"max\((\d+), round\(", strip_rule.value or "")
    write("For fractional lengths, UP rounds",
          derive(minimum[1] if minimum else None, strip_rule, operation="fractional strip minimum"))

    delays = key(DELAY, "config", "delay_control", "budget_fractions")
    write("When patience proposes a stop, the control waits", *(key(DELAY, "config", "delay_control", "budget_fractions", i)
                                                               for i in range(len(delays.value))))
    fixed_deltas = [difference(DELAY, p, r, FIXED) for p in PANELS.values() for r in RISKS]
    write("For capped regret and the premature-stop rate, fixed delay stays within",
          derive(max(abs(d.value) for d in fixed_deltas), *fixed_deltas, operation="max absolute difference"))
    write("On LOBO LCBench, fixed delay gains", difference(DELAY, LC, MEAN, FIXED), difference(DELAY, LC, MEAN, KAN_VETO))
    veto_zero = difference(DELAY, LC, MEAN, RIDGE_VETO)
    audit.assertion(write("and both vetoes gain"), "both vetoes gain zero on mean regret", True,
                    veto_zero.value == difference(DELAY, LC, MEAN, KAN_VETO).value == 0, veto_zero.source)
    write("The ridge veto's capped-regret gain on that panel", difference(VETO, LC, CAPPED, RIDGE_VETO), folds(VETO),
          difference(FIVE_FOLD, LC, CAPPED, RIDGE_VETO), folds(FIVE_FOLD))
    write("On LOBO LCBench, for capped regret and the premature-stop rate, respectively, the KAN veto gains",
          *before_wmt, *(difference(DELAY, LC, r, RIDGE_VETO) for r in RISKS))
    write("On LOBO own v2, both vetoes", *(derive(-d.value, d, operation="size of reduction")
                                           for d in (own_veto[1], difference(DELAY, OWN, PREMATURE, RIDGE_VETO))))

    extra_veto_risks = ((LC, CAPPED), (LC, PREMATURE), (OWN, PREMATURE))
    extra_veto_claim = "The {n}-feature KAN veto has frontier-area differences"
    write(extra_veto_claim, extra_count, *(difference(EXTRA, p, r, KAN_VETO) for p, r in extra_veto_risks[:2]))
    write("On LOBO own v2, the {n}-feature KAN veto changes", extra_count,
          difference(EXTRA, OWN, PREMATURE, KAN_VETO))

    write("With \\(K=", folds(FIVE_FOLD), *(difference(f, LC, r) for f in (FIVE_FOLD, EXPANDED) for r in RISKS), folds(EXPANDED))
    write("KAN veto differences remain positive", *(difference(FIVE_FOLD, LC, r, KAN_VETO) for r in RISKS), folds(FIVE_FOLD))
    pooled = [difference(FIVE_FOLD, POOL, r) for r in RISKS]
    pooled_equal = pooled[0].value if len({f"{p.value:.1f}" for p in pooled}) == 1 else None
    write("The pooled KAN differences remain negative", derive(pooled_equal, *pooled, operation="shared rounded difference"),
          *(difference(FIVE_FOLD, POOL, r, KAN_VETO) for r in RISKS))
    write(r"The \(K=", folds(FIVE_FOLD))
    completed = key(FIVE_FOLD, "panels")
    write("The expanded-grid sensitivity covers", derive(sum(p["status"] == "complete" for p in completed.value.values()),
                                                         completed, operation="count complete panels"))

    pd1 = key(COHORT, "benchmarks", "pd1")
    first, every = (key(COHORT, "config", k) for k in ("first_check", "check_every"))
    decision_points = {name: w["curves"] * sum(len(range(first.value, n, every.value)) for n in w["evaluations"])
                       for name, w in pd1.value.items()}
    wmt = key(NOWMT, "config", "excluded_workloads", 0)
    lcb_source_points = sum(w["curves"] * sum(len(range(first.value, n, every.value)) for n in w["evaluations"])
                            for cohort, runs in cohorts.value.items() if cohort != "lcbench" for w in runs.values())
    write("WMT supplies about", derive(100 * decision_points[wmt.value] / lcb_source_points, cohorts, wmt, first, every,
                                       operation="WMT share of scheduled LOBO LCBench source checks (%)"))
    write("WMT accounts for about", derive(100 * decision_points[wmt.value] / sum(decision_points.values()), pd1, wmt, first, every,
                                         operation="WMT share of scheduled PD1 checks (%)"))
    for start, p in (("Removing WMT in the earlier", PD), ("The same exclusion moved", LC)):
        write(start, *(difference(f, p, CAPPED) for f in ("phase2c.json", "phase2c_nowmt.json")))
    risk_keys = key(NOWMT, "panels", LC, "comparison")
    write("We repeated the WMT exclusion", folds(NOWMT), derive(len(risk_keys.value), risk_keys, operation="count risks"))
    write("The LOBO PD1 target count falls", *(key(f, "panels", PD, "target_curves") for f in (EXPANDED, NOWMT)))
    write("On LOBO LCBench, only the sources change", key(NOWMT, "panels", LC, "target_curves"))
    wmt_panels = (PD, "lowo/pd1", POOL, LC)
    write("The capped-regret differences were", *(difference(NOWMT, p, CAPPED) for p in wmt_panels))
    write("The differences for the premature-stop rate were", *(difference(NOWMT, p, PREMATURE) for p in wmt_panels))
    write("On LOBO LCBench, the KAN veto gains decreased from", *before_wmt, *after_wmt, *wmt_p)


def main() -> int:
    audit = Audit(PAPER.read_text(encoding="utf-8"))
    operating = (RESULTS / OPERATING).read_text(encoding="utf-8").splitlines()
    grid_report = (RESULTS / GRID_OPERATING).read_text(encoding="utf-8").splitlines()
    check_tables(audit, operating)
    check_fixed_cap_grids(audit, operating, grid_report)
    check_paired_fixed_caps(audit, grid_report)
    check_prose(audit, operating)
    # Check for additional numbers in the audited prose, including after line wrapping.
    sections = (
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}",
        r"\\subsection\{Patience savings and realized risk at fixed source caps\}(.*?)(?=\\subsection)",
        r"\\subsection\{Absolute-count patience can leave no feasible source setting\}(.*?)\\begin\{figure\}",
        r"\\subsection\{Budget-relative units and grid coverage\}(.*?)(?=\\subsection)",
        r"\\subsection\{Standalone comparisons on the primary risks\}(.*?)(?=\\subsection)",
        r"\\subsection\{Vetoes, fixed delay, and sensitivity\}(.*?)(?=\\section)",
    )
    for pattern in sections:
        match = re.search(pattern, audit.text, re.DOTALL)
        if match:
            audit.remaining(match.start(1), match[1])
        else:
            audit.record(0, "UNMATCHED", f"missing audited section {pattern}")
    return audit.report()


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
