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
SUPPLEMENT = PAPER.with_name("artifact-supplement.tex")
RESULTS = ROOT / "experiments/results/jmlr"
OPERATING = "figures/operating_points.md"
GRID_OPERATING = "figures/operating_points_grids.md"
PAIRED_REPORT = "figures/fixedcap_paired.md"
PAIRED_MATCHED, PAIRED_EXPANDED = "phase2c_paired_union.json", "phase2c_paired_both.json"
PAIRED_NONB_REPORT = "figures/fixedcap_paired_nonb.md"
PAIRED_NONB_MATCHED, PAIRED_NONB_EXPANDED = "phase2c_paired_nonb_union.json", "phase2c_paired_nonb_both.json"
PAIRED_ABS_REPORT, PAIRED_ABS = "figures/fixedcap_paired_abs.md", "phase2c_paired_abs.json"
WIDE, FRACTION, PRECHELT, DELAY, NOWMT = (
    f"phase2c_{name}.json" for name in ("widepat", "relonly", "prechelt", "delay", "nowmt_rel")
)
EPOCH = "phase2c_cf3_points.json"
ABSOLUTE = "phase2c.json"
MATCHED = "phase2c_union.json"
SOURCE_MENU = "fixedcap_pd1_source_menu.json"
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
WORDS = {word: str(i) for i, word in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
)}
NUMBER = re.compile(r"(?<!\w)(?:[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|"
                    + "|".join(WORDS) + r")(?!\w)", re.IGNORECASE)
IDENTIFIERS = re.compile(r"\b(?:PD1|own v2|NAS-Bench-201|CIFAR-10-valid|leave-one-(?:benchmark|workload)-out)\b|"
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


class Audit:
    def __init__(self, manuscript: str, supplement: str) -> None:
        self.text = manuscript + "\n" + supplement
        self.manuscript_lines = manuscript.count("\n") + 1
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
        match = re.search(prefix + r".*?\.(?=[\s}]|$)", self.text, re.DOTALL)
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
            path = PAPER if line <= self.manuscript_lines else SUPPLEMENT
            source_line = line if path == PAPER else line - self.manuscript_lines
            print(f"{status} {path.relative_to(ROOT).as_posix()}:{source_line} {message}")
        print("Summary: " + ", ".join(f"{counts[status]} {status}" for status in ("PASS", "FAIL", "UNMATCHED")))
        return int(bool(counts["FAIL"] or counts["UNMATCHED"]))


def check_table_cell(audit: Audit, offset: int, cell: str, fields: list[Evidence],
                     label: str) -> None:
    if cell.strip() in {"--", "---"}:
        audit.assertion(offset, f"{label} dash", True,
                        all(s.value is None or not isfinite(s.value) for s in fields),
                        ", ".join(s.source for s in fields))
        return
    for match, field in zip_longest(prose_numbers(cell), fields):
        expected = field or Evidence(None, "no mapped key")
        if match is None:
            audit.record(offset, "UNMATCHED", f"{label} missing paper value -> {expected.source}")
            continue
        position = offset + match.start()
        audit.number(position, match[0], expected, label)


def control_fields(table: str, panel: str, column: int, risk: str) -> list[Evidence]:
    if table == "delay-control":
        method = (FIXED, KAN_VETO, RIDGE_VETO)[column]
        delta = difference(DELAY, panel, risk, method)
        fields = [delta]
        if delta.value is None or not isfinite(delta.value):
            return fields  # Source usage is displayed only for evaluable target contrasts.
        usage = key(DELAY, "panels", panel, "selection_usage", risk, method)
        percent = derive(None if usage.value is None else 100 * mean(usage.value), usage, operation="100 × mean")
        return [*fields, percent]
    if table == "controls":
        file = (ABSOLUTE, WIDE, MATCHED, FRACTION, EXPANDED, WIDE, FRACTION)[column]
        if column >= 5:
            return [difference(file, panel, risk)]
        return [policy(file, panel, risk, PAT, "area")]
    if column == 1:
        return [difference(PRECHELT, panel, r, GL_UP) for r in RISKS]
    return [policy(PRECHELT, panel, r, GL_UP, "area") for r in RISKS]


def check_tables(audit: Audit, operating: list[str]) -> None:
    tables: Counter[str] = Counter()
    for match in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", audit.text, re.DOTALL):
        table = re.search(
            r"\\label\{tab:(controls|prechelt|delay-control|operating)\}"
            r"|\\tablecontinuation\{tab:(controls)\}", match[0],
        )
        if table is None:
            continue
        name = table[1] or table[2]
        part = f"{name} continuation" if table[2] else name
        tables[part] += 1
        caption = re.search(r"^\\caption\{(.+)\}$", match[0], re.MULTILINE)
        if caption is not None:
            values = caption_values(name, operating)
            audit.numbers(match.start() + caption.start(1), caption[1], values, f"tab:{name} caption")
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
                columns = {"controls": 5, "controls continuation": 2, "delay-control": 3, "prechelt": 2}[part]
                first_column = 5 if table[2] else 0
                if len(cells) != columns + 1:
                    audit.record(match.start() + row.start(), "UNMATCHED", f"tab:{name} {panel_label} expected {columns} data cells")
                for column, cell in enumerate(cells[1:columns + 1], first_column):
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
    for name in ("controls", "controls continuation", "delay-control", "prechelt", "operating"):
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
    audit.number(offset + cells[1].start() + len(cells[1][0]) - len(cells[1][0].lstrip()), cells[1][0].strip(), cap, label, *md_caps)
    for (file, method), cell, (md_line, md) in zip(OPERATING_POLICIES, cells[2:], md_rows, strict=True):
        position = offset + cell.start()
        values = re.fullmatch(r"\s*(\d+\.\d+) / (\d+\.\d+)(\\,\\\(\\dagger\\\))?\s*", cell[0])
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


def caption_values(table: str, operating: list[str]) -> list[Evidence]:
    if table == "operating":
        features = key(EXPANDED, "config", "features")
        return [*operating_fractions(operating), derive(len(features.value), features, operation="feature count")]
    if table in ("delay-control", "prechelt"):
        return []
    features = key(WIDE, "config", "features")
    return [folds(WIDE), derive(len(features.value), features, operation="len")]


def prose_numbers(text: str) -> list[re.Match[str]]:
    def blank(m: re.Match[str]) -> str:
        return " " * len(m[0])

    text = IDENTIFIERS.sub(blank, text)
    text = re.sub(r"\bP(?=\d+\b)", " ", text)
    # Citation locators, named products and TeX layout parameters are not measurements.
    text = re.sub(r"\\cite\w*\[[^]]*\]\{[^}]*\}|\\(?:url|includegraphics)(?:\[[^]]*\])?\{[^}]*\}"
                  r"|\\(?:cmidrule)(?:\([^)]*\))?\{[^}]*\}|\\multicolumn\{\d+\}"
                  r"|\\setlength\{[^}]*\}\{[^}]*\}|\\texttt\{[^}]*\}"
                  r"|\b(?:CIFAR-(?:10|100)|ImageNet16-120|One Billion Word Language Modeling Benchmark)\b",
                  blank, text)
    text = re.sub(r"(?<=\d)--(?=\d)|(?<=th)--(?=\d)", "  ", text)
    # Keep offsets stable while exposing ordinal percentiles and implicit multiplication.
    text = re.sub(r"(?<=\d)(?:th|st|nd|rd)\b", blank, text)
    text = re.sub(r"(?<=\d)[POBDT]\b", blank, text)
    text = re.sub(r"\\\(.*?\\\)", lambda m: m[0].replace(",", " ")
                  if m[0].count(",") > 1 or m[0].startswith(r"\([") else m[0], text)
    return list(NUMBER.finditer(text))


LC, PD, OWN, POOL = "lobo/lcbench", "lobo/pd1", "lobo/own_v2", "pooled"


def check_lcbench_sweep(audit: Audit) -> None:
    from experiments.jmlr.phase2_public import RISKS as replay_risks, TUNE_BUDGETS

    files = (PAIRED_MATCHED, PAIRED_EXPANDED, FRACTION)
    leads = ties = num_caps = 0
    fraction_ties = caps_met = True
    sources = []
    for risk in RISKS:
        caps = TUNE_BUDGETS * replay_risks[risk][1]
        savings = [policy(file, LC, risk, PAT, "points", "saved") for file in files]
        realized = [policy(file, LC, risk, PAT, "points", "risk") for file in files]
        sources.extend((*savings, *realized))
        if any(point.value is None or len(point.value) != len(caps) for point in (*savings, *realized)):
            audit.record(0, "UNMATCHED", f"Incomplete full-source LCBench sweep for {risk}")
            return
        matched, expanded, fraction = (point.value for point in savings)
        num_caps += len(caps)
        fraction_ties &= expanded == fraction
        leads += sum(e > m for m, e in zip(matched, expanded, strict=True))
        ties += sum(e == m for m, e in zip(matched, expanded, strict=True))
        caps_met &= all(all(r <= c for r, c in zip(point.value, caps, strict=True)) for point in realized)

    source = ", ".join(files) + " and phase2_public.py source caps"
    position = audit.sentence("Across all {n} full-source caps on held-out LCBench",
                              derive(num_caps, *sources, operation="count archived source caps"))
    audit.assertion(position, "Fraction-only and expanded-grid savings tie across the sweep", True, fraction_ties, source)
    audit.sentence("Fraction-only and expanded-grid patience each saved more epochs per run",
                   derive(leads, *sources, operation="count savings leads over matched-count"),
                   derive(ties, *sources, operation="count ties with matched-count"))
    position = audit.sentence("All {n} policies met every cap in the release average", Evidence(len(files), source))
    audit.assertion(position, "Every LCBench release-average risk meets its source cap", True, caps_met, source)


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
    audit.sentence("Source-only matched-count patience saved at most", max_savings)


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
    from experiments import generalization as G
    from experiments.jmlr import phase2_public as curves
    from experiments.jmlr.fixedcap_testacc import Curve, outcome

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
    position = audit.sentence(
        r"At the {n}\% source cap, calibration selected",
        cap, derive(100 * expanded.value[0], expanded, operation="selected fraction in percent"),
        derive(100 * expanded.value[1], expanded, operation="selected minimum improvement in percent"),
    )
    audit.sentence("On LCBench, that fraction gives a patience count of", effective_count)
    matched_grid = key(PAIRED_MATCHED, "config", "patience_grid")
    audit.assertion(position, "Matched-count grid offers the same target setting", True,
                    [effective_count.value, expanded.value[1]] in matched_grid.value, matched_grid.source)
    audit.sentence(
        "The matched-count grid selected count",
        derive(matched.value[0], matched, operation="selected absolute count"),
        derive(100 * matched.value[1], matched, operation="selected minimum improvement in percent"),
    )

    own_files = [ROOT / "experiments/data_v2" / f"curves_{name}.jsonl" for name in G.WORKLOAD_LABELS]
    runs = [json.loads(line) for path in own_files
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for benchmark, path in (("nb201", curves.NB201_OUTPUT), ("pd1", curves.PD1_OUTPUT)):
        groups, _ = curves.read_public(path, benchmark)
        runs.extend(run for group in groups.values() for run in group)
    fold_size = key(PAIRED_EXPANDED, "panels", LC, "folds", "lcbench", "training_curves")
    source = "archived own v2, NAS-Bench-201, and PD1 validation traces"
    audit.assertion(position, "Worked example covers the full archived source fold", True,
                    len(runs) == fold_size.value, f"{source}; {fold_size.source}")
    source_curves = [Curve(run["val_loss"], curves.metrics_at_each_epoch(run), False) for run in runs]
    metric, _ = curves.RISKS[CAPPED]
    fixed = (effective_count.value, expanded.value[1])
    fraction = tuple(expanded.value)
    audit.sentence(
        "Applying that fixed count and minimum improvement",
        *(Evidence(mean(float(outcome(curve, setting)[metric]) for curve in source_curves),
                   f"{source}, replayed with {setting}") for setting in (fixed, fraction)),
    )


class WorkloadSummary(NamedTuple):
    saved: Evidence
    risk: Evidence
    above: Evidence
    workloads: Evidence
    maximum: Evidence


def lcbench_summary(file: str, risk: str, index: int) -> tuple[Evidence, WorkloadSummary]:
    from experiments.jmlr.operating_points import FIXED_CAP_KEY

    point = key(file, "panels", LC, FIXED_CAP_KEY, risk, index)
    cap = key(file, "panels", LC, FIXED_CAP_KEY, risk, index, "source_cap_pct")
    setting = key(RISK_CONFIG, "config", "val_regret_clip_pct" if risk == CAPPED
                  else "premature_regret_threshold_pct")
    workload_risks = []
    savings_total = 0.0
    risk_total = 0.0
    count = 0
    maximum = 0.0
    for workload in point.value["workloads"].values():
        regrets = list(workload["val_regret_pct"].values())
        if not regrets or not all(v is not None and isfinite(v) for v in regrets):
            raise ValueError(f"Expected complete per-curve regrets in {point.source}")
        risks = ([min(v, setting.value) for v in regrets] if risk == CAPPED
                 else [100 * (v > setting.value) for v in regrets])
        workload_risks.append(mean(risks))
        savings_total += len(risks) * workload["mean_saved_pct"]
        risk_total += sum(risks)
        count += len(risks)
        maximum = max(maximum, max(regrets))
    return cap, WorkloadSummary(
        derive(savings_total / count, point, operation="curve-weighted savings"),
        derive(risk_total / count, point, setting, operation="release-average risk"),
        derive(sum(v > cap.value for v in workload_risks), point, setting, cap, operation="workloads above cap"),
        derive(len(workload_risks), point, operation="workload count"),
        derive(maximum, point, operation="maximum uncapped regret"),
    )


def check_lcbench_table(audit: Audit) -> None:
    from experiments.jmlr.operating_points import CAP_FRACTIONS

    tables = [m for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", audit.text, re.S)
              if r"\label{tab:lcbench-caps}" in m[0]]
    if len(tables) != 1:
        audit.record(0, "UNMATCHED", "Expected one main LCBench fixed-cap table")
        return
    table = tables[0]
    caption = re.search(r"^\\caption\{(.*)\}$", table[0], re.M)
    mixtures = {"Full source mixture": (PAIRED_MATCHED, PAIRED_EXPANDED),
                "Source mixture excluding NAS-Bench-201": (PAIRED_NONB_MATCHED, PAIRED_NONB_EXPANDED)}
    current = ""
    denominators: list[Evidence] = []
    counts: Counter[tuple[str, str]] = Counter()
    for row in re.finditer(r"^(.+?)\s*\\\\$", table[0], re.M):
        heading = re.search(r"\\textit\{([^}]+)\}", row[1])
        if heading:
            current = heading[1]
            continue
        label, _, values = row[1].partition(" & ")
        risk = RISK_LABELS.get(label)
        if risk not in RISKS:
            continue
        index = counts[current, risk]
        counts[current, risk] += 1
        if current not in mixtures or index >= len(CAP_FRACTIONS):
            audit.record(table.start() + row.start(), "UNMATCHED", "Unexpected LCBench fixed-cap row")
            continue
        fields = []
        for file in mixtures[current]:
            cap, stats = lcbench_summary(file, risk, index)
            if not fields:
                fields.append(cap)
            else:
                audit.assertion(table.start(), "Paired caps agree", True, cap.value == fields[0].value, cap.source)
            fields.extend(stats[:3])
            denominators.append(stats.workloads)
        audit.numbers(table.start() + row.start(1) + len(label) + 3, values, fields, f"{current} {label}")
    if caption and denominators:
        audit.numbers(table.start() + caption.start(1), caption[1], [denominators[0]], "LCBench denominator")
        audit.assertion(table.start(), "All rows have the caption's workload denominator", True,
                        all(d.value == denominators[0].value for d in denominators), "paired LCBench archives")
    else:
        audit.record(table.start(), "UNMATCHED", "Missing LCBench denominator")
    check_lcbench_release_caps(
        audit, "Each policy met all {n} caps in the original release average",
        (PAIRED_EXPANDED, PAIRED_MATCHED, FRACTION),
    )
    audit.assertion(table.start(), "LCBench table has all reported caps and mixtures", True,
                    counts == {(m, r): len(CAP_FRACTIONS) for m in mixtures for r in RISKS}, "paired archives")


def check_nb_exclusion_workload_risk(audit: Audit, cap: Evidence) -> None:
    from experiments.jmlr.operating_points import FIXED_CAP_KEY

    points = key(PAIRED_NONB_EXPANDED, "panels", LC, FIXED_CAP_KEY, CAPPED)
    index = next(i for i, row in enumerate(points.value) if row["source_cap_pct"] == cap.value)
    expanded, matched = (lcbench_summary(file, CAPPED, index)[1]
                         for file in (PAIRED_NONB_EXPANDED, PAIRED_NONB_MATCHED))
    audit.sentence(r"At the {n}\% capped-regret source cap, expanded-grid patience saves", cap, *expanded[:2])
    audit.sentence("Its mean capped regret exceeds", *expanded[2:])
    audit.sentence(r"Matched-count patience saves {n}\%, has release-average capped regret", *matched[:4])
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
    parts = {}
    for name, marker in (
        ("estimates", r"\label{tab:fixedcap-paired}"),
        ("tails", r"\tablecontinuation{tab:fixedcap-paired}"),
    ):
        matches = [table for table in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", audit.text, re.DOTALL)
                   if marker in table[0]]
        audit.assertion(0, f"Paired fixed-cap {name} present once", True, len(matches) == 1, "manuscript table")
        if len(matches) != 1:
            return
        parts[name] = matches[0]

    for part, pattern, fields, label in (
        (parts["estimates"], r"^\\caption\{(.+)\}$", [level, percentile], "caption"),
        (parts["tails"], r"^(Panel & .+?)\s*\\\\$", [percentile, percentile], "tail column headings"),
    ):
        match = re.search(pattern, part[0], re.MULTILINE)
        if match is None:
            audit.record(part.start(), "UNMATCHED", f"Paired fixed-cap table missing {label}")
        else:
            numeric_text = re.sub(r"\bP(?=\d+\b)", " ", match[1])
            audit.numbers(part.start() + match.start(1), numeric_text, fields, f"tab:fixedcap-paired {label}")

    for name, part in parts.items():
        risk = ""
        row_counts: Counter[tuple[str, str]] = Counter()
        for row in re.finditer(r"^([^\n]+?)\s*\\\\$", part[0], re.MULTILINE):
            if heading := re.search(r"\\textit\{([^}]+)\}", row[1]):
                risk = heading[1]
                continue
            if " & " not in row[1] or row[1].lstrip().startswith(("Panel &", "&")):
                continue
            panel, *cells = row[1].split(" & ")
            group = (PANELS.get(panel, ""), risk)
            index = row_counts[group]
            row_counts[group] += 1
            expected_rows = points.get(group, [])
            offset = part.start() + row.start(1) + len(panel) + len(" & ")
            label = f"tab:fixedcap-paired {name} {panel} {risk} row {index + 1}"
            if index >= len(expected_rows) or len(cells) != 5:
                audit.record(offset, "UNMATCHED", f"{label} missing archive row or malformed table row")
                continue
            expected = expected_rows[index]
            columns = [[expected.cap]]
            if name == "tails":
                columns.extend([field] for field in expected[4:])
            else:
                realized = paired_risk_evidence(group[0], RISK_LABELS[risk], index, expected.cap)
                columns.extend(([expected.difference], [expected.lower, expected.upper], realized[:2], realized[2:]))
                for method, observed in zip(("matched-count", "expanded"), realized[:2], strict=True):
                    report_rows = operating_rows(grid_report, panel, risk).get(f"{PAT} ({method})", [])
                    matching = [(line, values) for line, values in report_rows if float(values[2]) == expected.cap.value]
                    if len(matching) == 1 and observed.value is not None:
                        line, values = matching[0]
                        audit.assertion(offset, f"{label} {method} risk agrees with operating points", True,
                                        f"{observed.value:.3f}" == values[5], f"{observed.source}, {GRID_OPERATING}:{line}")
                    else:
                        audit.record(offset, "UNMATCHED", f"{label} missing {method} risk in both sources")
            for cell, fields in zip(cells, columns, strict=True):
                audit.numbers(offset, cell, fields, label)
                offset += len(cell) + len(" & ")
        audit.assertion(part.start(), f"Paired fixed-cap {name} has every archived row", True,
                        row_counts == Counter({group: len(rows) for group, rows in points.items()}), sources)

    lcb = [row for (panel, _risk), rows in points.items() if panel == LC for row in rows]
    pd1_capped = points.get((PD, "Capped regret"), [])
    all_rows = [row for rows in points.values() for row in rows]
    if not lcb or not pd1_capped:
        audit.record(parts["estimates"].start(), "UNMATCHED", f"Missing LOBO LCBench or LOBO PD1 capped-regret rows in {sources}")
        return
    null = Evidence(0, "null savings difference")
    differences = [row.difference for row in lcb]
    audit.sentence("Across the reported LOBO LCBench caps",
                   min(differences, key=lambda e: e.value), max(differences, key=lambda e: e.value))
    position = audit.sentence(r"All {n} pointwise paired", Evidence(len(lcb), sources), level, null)
    audit.assertion(position, "Every LOBO LCBench interval is above zero", True,
                    all(row.lower.value > 0 for row in lcb), sources)
    position = audit.sentence("At the {n} displayed capped-regret caps, pointwise intervals",
                              Evidence(len(pd1_capped), sources), null)
    audit.assertion(position, "Every LOBO PD1 capped-regret interval includes zero", True,
                    all(row.lower.value <= 0 <= row.upper.value for row in pd1_capped), sources)
    pd1 = [row for (panel, _risk), rows in points.items() if panel == PD for row in rows]
    audit.sentence("Across the full-source paired comparisons, the",
                   percentile, percentile,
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
    lcb_capped = points[LC, "Capped regret"]
    last_index = len(lcb_capped) - 1
    highest_cap = lcb_capped[last_index]
    matched_risk, expanded_risk, *_ = paired_risk_evidence(LC, CAPPED, last_index, highest_cap.cap)
    risk_bound = Evidence(0.001, "one unit at the fixed-cap table's three decimal places")
    audit.sentence(r"At the full-source {n}\% capped-regret cap, the savings gap is",
                   highest_cap.cap, highest_cap.difference)
    position = audit.sentence("Realized capped regret is", expanded_risk, risk_bound)
    audit.assertion(position, "Matched-count realized risk is strictly below the printed bound",
                    True, matched_risk.value < risk_bound.value if matched_risk.value is not None else None,
                    f"{matched_risk.source} = {matched_risk.value}")
    check_lcbench_calibration(audit, lcb_first.cap)
    zero_risk_savings = []
    for file in (PAIRED_MATCHED, PAIRED_EXPANDED):
        saved, risk = (policy(file, LC, PREMATURE, PAT, "points", field) for field in ("saved", "risk"))
        zero_risk_savings.append(derive(max(s for s, r in zip(saved.value, risk.value, strict=True) if r == 0),
                                        saved, risk, operation="maximum savings at exactly zero realized risk"))
    audit.sentence("At zero realized premature-stop rate on the full-source LOBO LCBench frontier",
                   Evidence(0, "realized risk filter"), *zero_risk_savings)
    check_paired_nb_exclusion(audit, {risk: rows for (panel, risk), rows in points.items() if panel == LC})
    check_paired_abs(audit)


def check_common_realized_risk(audit: Audit) -> None:
    from experiments.jmlr.fixedcap_common_risk import CEILINGS_PCT, OUTPUT, compare, markdown, self_check
    from experiments.jmlr.fixedcap_testacc import SAVED, load_curves, outcome
    from experiments.jmlr.phase2_public import RISKS as REPLAY_RISKS

    try:
        self_check()
        rows = compare(RESULTS)
        report_current = OUTPUT.read_text(encoding="utf-8") == markdown(rows)
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
        audit.record(0, "UNMATCHED", f"Common realized-risk comparison: {exc}")
        return
    report = OUTPUT.relative_to(RESULTS).as_posix()
    audit.assertion(0, "Common realized-risk report matches archived sweeps", True, report_current, report)
    table = re.search(r"\\label\{tab:common-realized-risk\}(.*?)\\end\{table\}", audit.text, re.S)
    if table is None:
        audit.record(0, "UNMATCHED", "Missing common realized-risk table")
        return
    seen: set[float] = set()
    by_ceiling = {row.ceiling_pct: row for row in rows}
    sweeps = [(policy(file, LC, CAPPED, PAT, "points", "saved"),
               policy(file, LC, CAPPED, PAT, "points", "risk")) for file in (PAIRED_MATCHED, PAIRED_EXPANDED)]
    for row in re.finditer(r"^LCBench & ((\d+\.\d+) & .+?\\\\)$", table[1], re.MULTILINE):
        offset = table.start(1) + row.start(1)
        ceiling = float(row[2])
        if ceiling in seen or ceiling not in by_ceiling:
            audit.record(offset, "UNMATCHED", f"Unexpected common realized-risk ceiling {ceiling:g}")
            continue
        seen.add(ceiling)
        expected = by_ceiling[ceiling]
        fields = [Evidence(expected.ceiling_pct, report)]
        for saved, risk in sweeps:
            highest = max((s for s, r in zip(saved.value, risk.value, strict=True) if r <= ceiling), default=0)
            fields.append(derive(highest, saved, risk, operation="max savings at or below realized ceiling"))
        audit.numbers(offset, row[1], fields, "Common realized-risk table")
        audit.assertion(offset, "Comparison agrees with exact target-risk filter", True,
                        tuple(field.value for field in fields[1:]) == expected[1:], report)
    audit.assertion(table.start(), "Common realized-risk table covers every configured ceiling", True,
                    seen == set(by_ceiling), report)
    tight, middle, loose = sorted(rows)
    audit.assertion(audit.sentence("At the tightest LCBench ceiling of",
                                   *(Evidence(value, report) for value in tight)),
                    "Common realized-risk ordering across ceilings", True,
                    tight.matched_saved_pct > tight.expanded_saved_pct
                    and middle.matched_saved_pct == middle.expanded_saved_pct
                    and loose.matched_saved_pct < loose.expanded_saved_pct, report)

    target = [curve for group in load_curves("lcbench").values() for curve in group.values()]
    metric, _ = REPLAY_RISKS[CAPPED]

    @cache
    def replay(setting: tuple[float, float]) -> tuple[float, float]:
        outcomes = [outcome(curve, setting) for curve in target]
        return (mean(float(row[SAVED]) for row in outcomes), mean(float(row[metric]) for row in outcomes))

    def best_candidate(ceiling: float, file: str) -> Evidence:
        grid = key(file, "config", "patience_grid")
        results = [replay(tuple(setting)) for setting in grid.value]
        saved = max((saved for saved, risk in results if risk <= ceiling), default=0.0)
        return derive(saved, grid, operation=f"replayed all settings on archived LCBench curves at ceiling {ceiling:g}%")

    middle_ceiling, loose_ceiling = CEILINGS_PCT[1:]
    audit.sentence(
        "Across all archived candidate settings",
        *(best_candidate(middle_ceiling, file) for file in (PAIRED_MATCHED, PAIRED_EXPANDED)),
        Evidence(middle_ceiling, report),
    )
    matched = best_candidate(loose_ceiling, PAIRED_MATCHED)
    expanded = best_candidate(loose_ceiling, PAIRED_EXPANDED)
    position = audit.sentence("Matched-count and expanded-grid patience each reach", matched, Evidence(loose_ceiling, report))
    audit.assertion(position, "All-candidate savings tie at the loose ceiling", True,
                    matched.value == expanded.value, f"{matched.source}; {expanded.source}")


def check_pd1_step_savings(audit: Audit) -> None:
    from experiments.jmlr.fixedcap_pd1_steps import Row, Savings

    report = SOURCE_MENU
    rows = []
    for cap in archive(SOURCE_MENU)["panels"]["pd1"]["rows"]:
        if cap["displayed"]:
            matched, expanded = (cap["policies"][name] for name in ("source_only", "expanded"))
            savings = [Savings(point["mean_per_run_saved_pct"], point["total_steps_saved_pct"])
                       for point in (matched, expanded)]
            rows.append(Row(cap["risk"], cap["source_cap_pct"], *savings,
                            matched["realized_risk_pct"], expanded["realized_risk_pct"]))

    def evidence(value: Any) -> Evidence:
        return Evidence(value, report)

    table = re.search(r"\\label\{tab:pd1-steps\}(.*?)\\end\{table\}", audit.text, re.S)
    if table is None:
        audit.record(0, "UNMATCHED", "Missing PD1 step savings table")
        return
    seen = set()
    table_rows = {(row.risk, row.cap_pct): row for row in rows}
    for match in re.finditer(r"^(Capped regret|Premature-stop rate) & (\d+\.\d+) .+$", table[1], re.M):
        offset = table.start(1) + match.start()
        row_key = (RISK_LABELS[match[1]], float(match[2]))
        if row_key in seen or row_key not in table_rows:
            audit.record(offset, "UNMATCHED", f"Unexpected PD1 step savings row {row_key}")
            continue
        seen.add(row_key)
        row = table_rows[row_key]
        values = (row.cap_pct, *row.matched, row.matched_risk_pct, *row.expanded, row.expanded_risk_pct)
        audit.numbers(offset, match[0], [evidence(value) for value in values], "PD1 step savings")
    audit.assertion(table.start(), "PD1 step savings table covers all reported caps", True,
                    seen == set(table_rows), report)

    capped = [row for row in rows if row.risk == CAPPED]
    premature = [row for row in rows if row.risk == PREMATURE]
    both_miss = all(min(row.matched_risk_pct, row.expanded_risk_pct) > row.cap_pct for row in premature)
    position = audit.sentence("Matched-count and expanded-grid patience exceed all", evidence(len(premature)))
    audit.assertion(position, "Displayed PD1 premature-stop risks exceed the caps", True, both_miss, report)
    lower_risk = all(row.expanded_risk_pct < row.matched_risk_pct for row in rows)
    matched_total_leads = all(row.matched.total_steps_pct > row.expanded.total_steps_pct for row in rows)
    position = audit.sentence("Expanded-grid patience has lower realized risk at all", evidence(len(rows)),
                              evidence(len(capped)))
    audit.assertion(position, "Expanded PD1 risk is lower at all caps and meets all capped-regret caps", True,
                    lower_risk and all(row.expanded_risk_pct <= row.cap_pct for row in capped), report)
    audit.assertion(audit.sentence("Matched-count patience exceeds all", evidence(len(rows))),
                    "Matched-count PD1 risk exceeds all displayed caps", True,
                    all(row.matched_risk_pct > row.cap_pct for row in rows), report)
    expanded_run_leads = sum(row.expanded.per_run_pct > row.matched.per_run_pct for row in rows)
    position = audit.sentence("Matched-count patience saves a greater share of total steps", evidence(expanded_run_leads),
                              evidence(len(rows)))
    audit.assertion(position, "Matched-count PD1 total-step savings lead at all caps", True, matched_total_leads, report)
    position = audit.sentence("Mean savings per run and the share of total steps saved ranked")
    audit.assertion(position, "Full-cohort PD1 savings rankings depend on weighting", True,
                    matched_total_leads and expanded_run_leads > 0, report)
    position = audit.sentence("The same comparison on the {n} retained PD1 runs favored matched-count",
                              key(PAIRED_EXPANDED, "panels", PD, "target_curves"), evidence(len(rows)))
    audit.assertion(position, "Matched-count leads on total-step savings with higher risk at each displayed cap",
                    True, matched_total_leads and lower_risk, report)


def check_pd1_selection_identity(audit: Audit, caps_per_risk: dict[str, int]) -> None:
    identity = r"Fraction-only and expanded-grid patience selected identical settings or full-budget fallback at all (\d+) PD1 caps\."
    source = f"{FRACTION}, {PAIRED_EXPANDED}: lobo/pd1 archived full-budget choices and patience grids"
    positions = list(re.finditer(identity, audit.text))
    sweep_caption = re.search(r"^\\caption\{[^\n]+\}\n\\label\{tab:pd1-source-sweep\}", audit.text, re.M)
    results_start = audit.text.index(r"\section{Results}")
    results_end = audit.text.index(r"\section{Limitations}")
    audit.assertion(0, "Selection identity appears in Results and the PD1 sweep caption", True,
                    len(positions) == 2 and results_start < positions[0].start() < results_end
                    and sweep_caption is not None and sweep_caption.start() < positions[1].start() < sweep_caption.end(),
                    source)
    for risk, count in caps_per_risk.items():
        settings = []
        for file in (FRACTION, PAIRED_EXPANDED):
            grid = key(file, "config", "patience_grid")
            rows = key(file, "panels", PD, "folds", "pd1", "choices", PAT, risk, "full")
            if not grid.value or not rows.value or len(rows.value) != 1 or len(rows.value[0]) != count or any(
                not isinstance(i, int) or not -1 <= i < len(grid.value) for i in rows.value[0]
            ):
                audit.record(0, "UNMATCHED", f"Invalid PD1 patience selections: {rows.source}")
                return
            settings.append([None if i == -1 else grid.value[i] for i in rows.value[0]])
        audit.assertion(0, f"Fraction-only and expanded-grid settings or fallback agree at every {risk} cap",
                        True, settings[0] == settings[1], source)
    for match in positions:
        audit.numbers(match.start(), match[0], [Evidence(sum(caps_per_risk.values()), source)], "PD1 selection identity")


def check_round22_pd1(audit: Audit) -> None:
    from experiments.jmlr import fixedcap_pd1_round21 as omitted

    omitted_row = omitted.replay(RESULTS)
    omitted_source = omitted.OUTPUT.relative_to(RESULTS).as_posix()
    inventory = audit.sentence(r"The \texttt{fixedcap\_pd1\_round21} module reproduces",
                               Evidence(omitted_row.cap_pct, omitted_source))
    audit.assertion(inventory, "Archive-wide sensitivity report matches its replay", True,
                    omitted.OUTPUT.read_text(encoding="utf-8") == omitted.report(omitted_row), omitted_source)

    panel = archive(SOURCE_MENU)["panels"]["pd1"]
    rows = panel["rows"]
    n = Evidence(panel["target_runs"], SOURCE_MENU)
    counts = Counter(row["risk"] for row in rows)
    check_pd1_selection_identity(audit, counts)
    audit.sentence("We evaluate the {n} primary risks on all", Evidence(len(RISKS), SOURCE_MENU), n)
    audit.sentence("Full-source leave-one-benchmark-out PD1 sweep over all", Evidence(len(rows), SOURCE_MENU), n)
    check_replay_table(audit, "pd1-source-sweep", [
        (next(label for label, risk in RISK_LABELS.items() if risk == row["risk"]),
         (row["source_cap_pct"], *(row["policies"][name][field] for name in ("source_only", "expanded")
                                   for field in ("mean_per_run_saved_pct", "total_steps_saved_pct", "realized_risk_pct"))))
        for row in rows
    ], SOURCE_MENU)
    misses = {}
    for name in ("expanded", "fraction", "source_only"):
        misses[name] = [sum(row["policies"][name]["realized_risk_pct"] > row["source_cap_pct"]
                            for row in rows if row["risk"] == risk) for risk in RISKS]
    audit.assertion(0, "Fractional policies exceed fewer capped-regret and more premature-stop caps", True,
                    misses["fraction"] == misses["expanded"] and misses["fraction"][0] < misses["source_only"][0]
                    and misses["fraction"][1] > misses["source_only"][1], SOURCE_MENU)
    audit.sentence("Across the {n} retained runs, fraction-only and expanded-grid patience each exceeded", n,
                   *(Evidence(value, SOURCE_MENU) for risk, missed in zip(RISKS, misses["fraction"], strict=True)
                     for value in (missed, counts[risk])))
    audit.sentence("All {n} policies frequently exceeded source caps", Evidence(len(misses), SOURCE_MENU))


def check_patience_menus(audit: Audit) -> None:
    from experiments.jmlr.fixedcap_pd1_source_menu import matched_grid

    file = SOURCE_MENU
    for target, comparison in archive(file)["panels"].items():
        induced = sorted({k for k, _ in matched_grid(comparison["source_horizons"])})
        audit.assertion(0, f"{target} matched-count menu derives from source horizons", True,
                        induced == comparison["source_only_counts"], file)
    panel = archive(file)["panels"]["pd1"]
    rows = panel["rows"]
    retained = key(file, "panels", "pd1", "target_runs")
    covered = key(file, "panels", "pd1", "test_covered_runs")
    counts = Counter(row["risk"] for row in rows)
    displayed = [row for row in rows if row["displayed"]]
    lowest = min((row for row in displayed if row["risk"] == CAPPED), key=lambda row: row["source_cap_pct"])
    audit.sentence("At the lowest displayed capped-regret cap, matched-count saved",
                   *(Evidence(lowest["policies"][menu][field], file)
                     for field in ("mean_per_run_saved_pct", "total_steps_saved_pct")
                     for menu in ("source_only", "fraction")))
    table = []
    for menu, label, menu_counts in (
        ("matched", "Archive-wide", archive(file)["archive_wide_counts"]),
        ("source_only", "Source-only", panel["source_only_counts"]),
    ):
        misses = [sum(row["policies"][menu]["realized_risk_pct"] > row["source_cap_pct"]
                      for row in rows if row["risk"] == risk) for risk in RISKS]
        for comparator in ("fraction", "expanded"):
            total = sum(row["policies"][menu]["total_steps_saved_pct"]
                        - row["policies"][comparator]["total_steps_saved_pct"] > 1e-10 for row in rows)
            per_run = sum(row["policies"][comparator]["mean_per_run_saved_pct"]
                          - row["policies"][menu]["mean_per_run_saved_pct"] > 1e-10 for row in rows)
            summary = archive(file)["pd1_summary"][menu][f"vs_{comparator}"]
            audit.assertion(0, f"{menu} versus {comparator} PD1 savings leads", True,
                            total == summary["total_steps_saved_pct"]["matched_leads"]
                            and per_run == summary["mean_per_run_saved_pct"]["baseline_leads"], file)
            audit.assertion(0, f"{menu} meets covered caps with smaller accuracy drops than {comparator}", True,
                            all(row["policies"][menu]["test_covered_risk_pct"] <= row["source_cap_pct"]
                                and row["policies"][menu]["mean_test_accuracy_drop_pp"]
                                < row["policies"][comparator]["mean_test_accuracy_drop_pp"] for row in displayed), file)
            values = (len(menu_counts), misses[0], counts[CAPPED], misses[1], counts[PREMATURE],
                      total, len(rows), per_run, len(rows))
            if comparator == "fraction":
                table.append((label, values))
            else:
                audit.assertion(0, f"Identical {label} counts against each fractional policy",
                                True, values == table[-1][1], file)
        if menu == "source_only":
            audit.sentence("On retained PD1 runs, fraction-only and expanded-grid patience each led",
                           *(Evidence(v, file) for v in (per_run, len(rows), total, len(rows))))
            audit.sentence("On the {n} retained PD1 runs, source-only matched-count", retained,
                           *(Evidence(value, file) for value in values[1:]))
    audit.sentence("This gives {n} counts for held-out PD1",
                   *(Evidence(len(p["source_only_counts"]), file)
                     for p in (panel, archive(file)["panels"]["lcbench"])))
    check_replay_table(audit, "pd1-menu", table, file)
    audit.sentence("Matched-count menu sensitivity. On the", retained)
    audit.sentence("On the {n} test-covered runs each matched-count menu", covered)
    audit.sentence("Fixed source caps on the {n} retained PD1 runs", retained)
    position = audit.sentence("Adding held-out horizons left every full-source LCBench selection unchanged", covered,
                              Evidence(len(displayed), file))
    changed = key(file, "panels", "lcbench", "changed_selections_this_sweep")
    audit.assertion(position, "LCBench selections agree at every source cap", True,
                    all(changed.value[risk] == 0 for risk in RISKS), changed.source)


def check_thinning(audit: Audit) -> None:
    from experiments.jmlr import thinning_replay as replay

    file = "thinning_replay.json"
    data = archive(file)
    conditions = data["conditions"]
    strides = sorted({c["stride"] for c in conditions})
    original, moderate, sparse = strides
    audit.assertion(0, "All thinning offsets occur exactly once", True,
                    all(sorted(c["offset"] for c in conditions if c["stride"] == s) == list(range(s))
                        for s in strides), file)
    reference, = (c for c in conditions if c["stride"] == original)
    summary = replay.summarize(conditions, reference)
    interpretation = replay.interpret(summary)
    audit.assertion(0, "Thinning verdict and gaps reproduce from offset-level results", True,
                    json.loads(json.dumps(interpretation)) == data["interpretation"], file)
    pairs = interpretation["comparisons"]
    def evidence(value: float) -> Evidence:
        return Evidence(value, file)

    table = []
    for row in pairs:
        if row["policy"] == "fraction":
            risk = "Capped regret" if row["risk"] == CAPPED else "Premature-stop rate"
            table.append((risk, (row["source_cap_pct"], *(row["gap_pp_by_stride"][s] for s in strides))))
    check_replay_table(audit, "thinning", table, file)
    header = re.search(r"^Risk & Source cap .* & Original cadence & Stride .+$", audit.text, re.M)
    if header:
        audit.numbers(header.start(), header[0], [evidence(moderate), evidence(sparse)], "Thinning table strides")
    else:
        audit.record(0, "UNMATCHED", "Thinning table stride header")
    audit.sentence("The LCBench savings ordering survived joint source and target thinning at strides",
                   evidence(moderate), evidence(sparse))
    audit.sentence("We thinned source and target traces at strides", evidence(moderate), evidence(sparse))
    position = audit.sentence("Fraction-only and expanded-grid patience each saved more epochs per run than "
                              "matched-count patience at all", evidence(len(table)))
    for stride in strides:
        for row in summary[stride]["lcbench"]["rows"]:
            if row["displayed"]:
                pts = row["policies"]
                audit.assertion(position, "LCBench fractional savings agree and exceed either count menu", True,
                                pts["fraction"] == pts["expanded"] and pts["matched"] == pts["source_only"]
                                and pts["fraction"]["mean_per_run_saved_pct"] > pts["matched"]["mean_per_run_saved_pct"], file)
    gaps = [r["gap_pp_by_stride"] for r in pairs]
    reduction = max(100 * (1 - gap[sparse] / gap[original]) for gap in gaps)
    plan = PAPER.with_name("thinning-plan.md").read_text(encoding="utf-8")
    threshold = Evidence(50 if "gap shrinks by more than half at stride 4" in plan else None, "thinning-plan.md")
    audit.sentence("From the original cadence to stride", evidence(sparse), evidence(reduction), threshold)
    lc = summary[sparse]["lcbench"]
    counts = Counter(row["risk"] for row in lc["rows"])
    misses = lc["counts"]
    position = audit.sentence("At stride {n}, all policies met every release-average LCBench cap",
                              evidence(sparse), evidence(misses[CAPPED]["fraction"]["exceedances"]["dense"]),
                              evidence(counts[CAPPED]), evidence(misses[PREMATURE]["fraction"]["exceedances"]["dense"]),
                              evidence(counts[PREMATURE]))
    audit.assertion(position, "LCBench observable risks meet caps and fractional dense counts agree", True,
                    all(misses[r]["fraction"]["exceedances"] == misses[r]["expanded"]["exceedances"]
                        and all(p["exceedances"]["observable"] == 0 for p in misses[r].values()) for r in RISKS), file)
    pd1 = reference["panels"]["pd1"]
    audit.sentence("On the {n} retained PD1 runs, the lower panel", evidence(pd1["target_runs"]))
    pd_counts = summary[sparse]["pd1"]["counts"]
    pd_caps = Counter(row["risk"] for row in pd1["rows"])
    check_replay_table(audit, "thinning", [
        (label, tuple(pd_counts[risk][name]["exceedances"][ref] for risk in RISKS for ref in ("dense", "observable")))
        for name, label in (("matched", "Matched-count (archive-wide)"), ("source_only", "Matched-count (source-only)"),
                            ("fraction", "Fraction-only"), ("expanded", "Expanded-grid"))
    ], file)
    pd_header = re.search(r"^PD1 at stride .+$", audit.text, re.M)
    if pd_header:
        audit.numbers(pd_header.start(), pd_header[0], [evidence(sparse), *(evidence(pd_caps[r]) for r in RISKS)],
                      "PD1 thinning table stride and cap counts")
    else:
        audit.record(0, "UNMATCHED", "PD1 thinning table stride header")
    position = audit.sentence("On the {n} retained PD1 runs, every policy exceeded all",
                              evidence(pd1["target_runs"]), evidence(len(pd1["rows"])))
    audit.assertion(position, "Every PD1 policy exceeds every dense-reference cap at each thinned stride", True,
                    all(p["dense_risk_pct"] > row["source_cap_pct"] for s in strides[1:]
                        for row in summary[s]["pd1"]["rows"] for p in row["policies"].values()), file)


def check_warmup(audit: Audit) -> None:
    from experiments import benchmark
    from experiments.jmlr import warmup_replay as warmup

    file = "warmup_replay.json"
    result = archive(file)
    lc, pd = (result["panels"][target] for target in ("lcbench", "pd1"))

    def evidence(*values: float) -> list[Evidence]:
        return [Evidence(value, file) for value in values]

    try:
        warmup.verify_subset(pd, archive(SOURCE_MENU)["panels"]["pd1"])
    except (AssertionError, ValueError, KeyError) as exc:
        audit.record(0, "FAIL", f"Source-menu and warm-up subset results differ: {exc}")
    grid = result["warmup_grid_count_fraction_delta"]
    audit.assertion(0, "Warm-up grid matches the frozen replay", True,
                    list(map(tuple, grid)) == warmup.GRID and result["plan_commit"] == warmup.PLAN_COMMIT, file)
    audit.assertion(0, "Warm-up report matches the archived results", True,
                    warmup.REPORT.read_text(encoding="utf-8") == warmup.markdown(result), file)
    audit.sentence("Calibration searched", *evidence(len(grid), *(len(set(column)) for column in zip(*grid, strict=True))))

    displayed = [row for row in lc["rows"] if row["displayed"]]
    interpretation = warmup.interpret(lc["rows"])
    audit.assertion(0, "Warm-up recovered less than half of fraction-only savings at every displayed LCBench cap", True,
                    interpretation == result["interpretation"] and all(
                        item["fraction_of_fraction_only_savings"] < 0.5 for item in interpretation["comparisons"]), file)
    met = sum(row["policies"]["warmup"]["dense_risk_pct"] <= row["source_cap_pct"] for row in lc["rows"])
    audit.sentence("On held-out LCBench, warm-up met all", *evidence(met, len(displayed)))
    gains = [row["policies"]["warmup"]["mean_per_run_saved_pct"] for row in displayed]
    best = displayed[gains.index(max(gains))]["policies"]
    audit.sentence("Warm-up saved zero epochs", *evidence(min(gains), gains.count(0),
                   best["warmup"]["mean_per_run_saved_pct"], best["fraction"]["mean_per_run_saved_pct"]))
    counts = Counter(row["risk"] for row in pd["rows"])
    full = warmup.exceedances(pd["rows"], "warmup", "dense_risk_pct")
    subset = warmup.exceedances(pd["rows"], "warmup", "test_covered_risk_pct")
    audit.sentence("On the {n} retained PD1 runs, warm-up exceeded", *evidence(
        pd["target_runs"], full[CAPPED], counts[CAPPED], full[PREMATURE], counts[PREMATURE]))
    covered = [row for row in pd["rows"] if row["displayed"]]
    audit.sentence("On the {n} test-covered runs, warm-up met all", *evidence(pd["test_covered_runs"], len(covered)))
    audit.assertion(0, "Warm-up meets every displayed test-covered cap", True, all(
        row["policies"]["warmup"]["test_covered_risk_pct"] <= row["source_cap_pct"] for row in covered), file)
    audit.sentence("Over the full sweep on these test-covered runs", *evidence(subset[CAPPED], counts[CAPPED]))
    audit.assertion(0, "Warm-up meets every test-covered premature-stop cap", True, subset[PREMATURE] == 0, file)

    by_cap = {(row["risk"], row["source_cap_pct"]): row["policies"]["warmup"] for row in covered}
    table = []
    for row in displayed:
        risk, cap = row["risk"], row["source_cap_pct"]
        fields = by_cap[risk, cap]
        p = row["policies"]
        values = (cap, p["warmup"]["mean_per_run_saved_pct"], p["fraction"]["mean_per_run_saved_pct"],
                  fields["mean_per_run_saved_pct"], fields["total_steps_saved_pct"], fields["dense_risk_pct"],
                  fields["mean_test_accuracy_drop_pp"])
        table.append(("Capped regret" if risk == CAPPED else "Premature-stop rate", values))
    check_replay_table(audit, "warmup", table, file)

    extras = warmup.archived_ceilings({name: archive(item[1]) for name, item in warmup.EXTRA.items()})
    ceiling = result["common_risk"]["lcbench"]["ceiling_pct"]
    cadence = benchmark.DEFAULT_CHECK_EVERY, benchmark.DEFAULT_FIRST_CHECK
    wide, ebm = (extras[name]["mean_per_run_saved_pct"] for name in ("wide", "ebm"))
    audit.assertion(0, "Retrospective ceiling results reproduce from policy sweeps", True,
                    warmup.common_risk(result["panels"], extras) == result["common_risk"], file)
    audit.sentence("Wide fixed-count patience saved", *evidence(wide))
    audit.sentence("The additive explainable boosting model (EBM) saved", *evidence(ebm, *cadence))
    lc_common = result["common_risk"]["lcbench"]["policies"]
    pd_common = result["common_risk"]["pd1"]
    audit.sentence("At the retrospective PD1 capped-regret ceiling of", *evidence(
        pd_common["ceiling_pct"], *(pd_common["policies"][name]["mean_per_run_saved_pct"]
                                    for name in ("warmup", "fraction", "source_only"))))
    audit.assertion(0, "Warm-up total steps and fractional means at the retrospective PD1 ceiling", True,
                    pd_common["policies"]["warmup"]["best_total_steps_saved_pct"] == 0 and
                    pd_common["policies"]["fraction"] == pd_common["policies"]["expanded"], file)
    check_replay_table(audit, "common-realized-risk", [
        ("Fraction-only", (ceiling, lc_common["fraction"]["mean_per_run_saved_pct"])),
        ("Warm-up count", (ceiling, lc_common["warmup"]["mean_per_run_saved_pct"])),
        ("Wide fixed-count", (ceiling, wide)), ("Additive EBM", (ceiling, ebm, *cadence))], file)


def check_gate_timing_table(audit: Audit) -> None:
    methods = ((DELAY, KAN_VETO), (DELAY, RIDGE_VETO), (DELAY, FIXED), (CADENCE, "Patience at gate checks"))
    check_replay_table(audit, "gate-timing", [
        (label, tuple(difference(file, LC, risk, name).value for file, name in methods))
        for label, risk in RISK_LABELS.items() if risk in RISKS
    ], f"{DELAY}, {CADENCE}")


def check_fixed_fraction_delta(audit: Audit) -> None:
    from experiments.jmlr import thinning_replay as replay

    fraction, = key(FIXED10, "config", "patience_grid").value
    grid = key(FRACTION, "config", "patience_grid")
    candidates = [tuple(pair) for pair in grid.value if pair[0] == fraction[0]]
    audit.sentence("Holding patience at", Evidence(100 * fraction[0], grid.source),
                   Evidence(len(candidates), grid.source))
    groups, sources = replay.C.load_groups()
    menus = {target: {"fixed_fraction": candidates} for target in replay.TARGETS}
    panels = replay.replay_condition(1, 0, groups, replay.C.lobo_panels(sources), menus)["panels"]
    source = "Dense replay of archived curves with " + grid.source
    lc = panels["lcbench"]["rows"]
    audit.sentence("On held-out LCBench this control fell back", Evidence(len(lc), source))
    audit.assertion(0, "Tuning minimum improvement at the fixed fraction gives only fallback on LCBench",
                    True, all(r["policies"]["fixed_fraction"]["setting"] is None for r in lc), source)
    pd1 = panels["pd1"]
    rows = pd1["rows"]
    displayed = [r for r in rows if r["displayed"]]
    selected = sum(r["policies"]["fixed_fraction"]["setting"] is not None for r in rows)
    audit.sentence("On the {n} retained PD1 runs it used full-budget fallback",
                   *(Evidence(n, source) for n in (pd1["target_runs"], len(displayed), selected, len(rows))))
    audit.assertion(0, "Tuned fixed fraction falls back at every displayed PD1 cap", True,
                    all(r["policies"]["fixed_fraction"]["setting"] is None for r in displayed), source)


def check_replay_table(audit: Audit, label: str, rows: list[tuple[str, tuple[float, ...]]],
                       source: str) -> None:
    table = re.search(rf"\\label\{{tab:{re.escape(label)}\}}(.*?)\\end\{{table\}}", audit.text, re.S)
    if table is None:
        audit.record(0, "UNMATCHED", f"Missing table {label}")
        return
    headings = "|".join(re.escape(heading) for heading in dict.fromkeys(heading for heading, _ in rows))
    matches = list(re.finditer(rf"^(?:{headings}) & (.+?\\\\)$", table[1], re.MULTILINE))
    audit.assertion(table.start(), f"{label} includes all replay rows", True, len(matches) == len(rows), source)
    for match, (heading, values) in zip(matches, rows):
        offset = table.start(1) + match.start()
        if heading:
            audit.assertion(offset, f"{label} row risk is {heading}", True,
                            match[0].split(" & ", 1)[0] == heading, source)
        audit.numbers(offset, match[0], [Evidence(value, source) for value in values], label)


def check_round16_replays(audit: Audit) -> None:
    from experiments.jmlr import fixedcap_pd1_dataset_bootstrap as clusters
    from experiments.jmlr import fixedcap_resource_replay as resources

    for module in (resources, clusters):
        module.self_check()
    try:
        resource_report = resources.replay(RESULTS)
        cluster_report = clusters.replay(RESULTS)
        resource_current = resources.OUTPUT.read_text(encoding="utf-8") == resources.markdown(resource_report)
        cluster_current = clusters.OUTPUT.read_text(encoding="utf-8") == clusters.markdown(cluster_report)
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
        audit.record(0, "UNMATCHED", f"Round 16 replay: {exc}")
        return
    resource_source = resources.OUTPUT.relative_to(RESULTS).as_posix()
    cluster_source = clusters.OUTPUT.relative_to(RESULTS).as_posix()
    audit.assertion(0, "Resource replay report matches archived selections", True, resource_current, resource_source)
    audit.assertion(0, "PD1 dataset sensitivity report matches archived workloads", True, cluster_current, cluster_source)
    labels = {CAPPED: "Capped regret", PREMATURE: "Premature-stop rate"}
    check_replay_table(audit, "lcbench-time",
                       [(labels[row.risk], row[1:]) for row in resource_report.timing], resource_source)
    pd_rows = archive(SOURCE_MENU)["panels"]["pd1"]["rows"]
    common = [
        (ceiling, *(max(row["policies"][name]["total_steps_saved_pct"] for row in pd_rows
                        if row["risk"] == CAPPED and row["policies"][name]["realized_risk_pct"] <= ceiling)
                    for name in ("source_only", "expanded")))
        for ceiling in resources.CEILINGS
    ]
    check_replay_table(audit, "common-realized-risk", [("PD1", row) for row in common], SOURCE_MENU)
    check_replay_table(audit, "pd1-dataset-bootstrap",
                       [(labels[row.risk], (row.cap, *row.workload_interval, *row.dataset_interval))
                        for row in cluster_report.rows], cluster_source)

    def resource(value: float) -> Evidence:
        return Evidence(value, resource_source)

    def cluster(value: float) -> Evidence:
        return Evidence(value, cluster_source)

    audit.sentence("All {n} LCBench curves have usable epoch timings", resource(resource_report.timed_curves))
    top = max((row for row in resource_report.timing if row.risk == CAPPED), key=lambda row: row.cap)
    audit.sentence(r"At the full-source {n}\% capped-regret cap, expanded-grid and matched-count",
                   *(resource(value) for value in (top.cap, top.expanded_time, top.matched_time,
                                                   top.expanded_epochs, top.matched_epochs)))
    low, high = common
    audit.sentence("At a common realized capped-regret ceiling of", *(Evidence(v, SOURCE_MENU) for v in low))
    audit.sentence("At the higher realized capped-regret ceiling of", Evidence(high[0], SOURCE_MENU),
                   key(PAIRED_EXPANDED, "panels", PD, "target_curves"),
                   *(Evidence(v, SOURCE_MENU) for v in high[1:]))
    audit.sentence("For the archive-wide menu sensitivity, we keep the original curve weights and group PD1's", cluster(cluster_report.workloads),
                   cluster(cluster_report.datasets))
    crossing = [row for row in cluster_report.rows if row.risk == PREMATURE
                and row.workload_interval[0] > 0 and row.dataset_interval[0] < 0 < row.dataset_interval[1]]
    audit.sentence("Across {n} paired draws", cluster(clusters.N_DRAWS), *(cluster(row.cap) for row in crossing),
                   Evidence(0, "null difference in savings"))
    cluster_code = "experiments/jmlr/fixedcap_pd1_dataset_bootstrap.py"
    percentile_bounds = re.search(r"np\.percentile\(.+?, \[([\d.]+), ([\d.]+)\]\)",
                                  (ROOT / cluster_code).read_text(encoding="utf-8"))
    confidence = Evidence(float(percentile_bounds[2]) - float(percentile_bounds[1]) if percentile_bounds else None,
                          cluster_code)
    audit.sentence("For the expanded-minus-matched difference in mean per-run step savings",
                   cluster(cluster_report.datasets), confidence,
                   *(cluster(bound) for row in crossing for bound in row.dataset_interval),
                   *(cluster(row.cap) for row in crossing))
    audit.sentence(
        "The last two columns give pointwise",
        Evidence(2, "workload and dataset interval columns"),
        confidence,
    )
    caption = re.search(r"^\\caption\{(Savings in percent at common realized capped-regret ceilings.*?)\}$",
                        audit.text, re.MULTILINE)
    if caption:
        audit.numbers(caption.start(1), caption[1], [resource(resource_report.pd1_points)], "PD1 sweep size")
    else:
        audit.record(0, "UNMATCHED", "Missing PD1 common-risk caption")


def check_pd1_covered_step_savings(audit: Audit, covered_runs: int, caps: list[tuple[str, float]]) -> None:
    import numpy as np

    from experiments.jmlr import phase2_public as replay
    from experiments.jmlr.fixedcap_resource_replay import Curve, clock_for, evaluate
    from experiments.jmlr.fixedcap_testacc import DROP

    workloads, _ = replay.read_public(replay.PD1_OUTPUT, "pd1")
    full_steps = 0.0
    covered: list[Curve] = []
    for runs in workloads.values():
        for run in runs:
            clock = clock_for(run, "pd1")
            full_steps += float(clock[-1])
            loss, test = run["val_loss"], run.get("test_acc")
            if test is not None and len(test) == len(loss) and np.isfinite(np.asarray(test, dtype=float)).all():
                covered.append(Curve(loss, clock, replay.metrics_at_each_epoch(run)))

    source = f"{replay.PD1_OUTPUT.relative_to(ROOT).as_posix()} and {SOURCE_MENU} source-only and expanded choices"
    position = audit.sentence("The {n} runs with complete test trajectories account for",
                              Evidence(len(covered), source),
                              Evidence(100 * sum(float(curve.clock[-1]) for curve in covered) / full_steps, source))
    audit.assertion(position, "PD1 step-share and accuracy cohorts agree in size", True, len(covered) == covered_runs, source)
    evaluate_covered = cache(lambda setting: evaluate(covered, setting))
    outcomes: dict[tuple[str, float], list[tuple[float, float]]] = {}
    for row in archive(SOURCE_MENU)["panels"]["pd1"]["rows"]:
        if row["displayed"]:
            results = []
            for name in ("expanded", "source_only"):
                setting = row["policies"][name]["setting"]
                total, means = evaluate_covered(None if setting is None else tuple(setting))
                results.append((total, float(means[DROP])))
            outcomes[row["risk"], row["source_cap_pct"]] = results

    position = audit.sentence("On these runs, expanded-grid patience saved more total steps")
    audit.assertion(position, "Expanded-grid leads on total steps at each test-covered cap", True,
                    outcomes.keys() == set(caps) and all(e[0] > m[0] for e, m in outcomes.values()), source)
    lowest = min((risk, cap) for risk, cap in caps if risk == CAPPED)
    expanded, matched = outcomes[lowest]
    audit.sentence(r"At the {n}\% capped-regret source cap, expanded-grid and matched-count patience saved",
                   *(Evidence(value, source) for value in (lowest[1], expanded[0], matched[0], expanded[1], matched[1])))


def check_round18_pd1(audit: Audit) -> None:
    from experiments.jmlr import fixedcap_pd1_test_coverage as coverage

    try:
        coverage.self_check()
        replay = coverage.replay(RESULTS)
        report_current = coverage.OUTPUT.read_text(encoding="utf-8") == coverage.markdown(replay)
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
        audit.record(0, "UNMATCHED", f"PD1 test coverage and candidate sweep: {exc}")
        return
    source = coverage.OUTPUT.relative_to(RESULTS).as_posix()
    audit.assertion(0, "PD1 test coverage and candidate sweep report matches replay", True, report_current, source)

    def evidence(value: float) -> Evidence:
        return Evidence(value, source)

    def displayed_caps(name: str) -> dict[tuple[str, float], coverage.FixedCap]:
        return {(row["risk"], row["source_cap_pct"]): coverage.FixedCap(
            *(row["policies"][name][field] for field in
              ("realized_risk_pct", "test_covered_risk_pct", "mean_test_accuracy_drop_pp")))
                for row in archive(SOURCE_MENU)["panels"]["pd1"]["rows"] if row["displayed"]}

    matched, expanded = (displayed_caps(name) for name in ("source_only", "expanded"))
    labels = {CAPPED: "Capped regret", PREMATURE: "Premature-stop rate"}
    check_replay_table(audit, "pd1-test-coverage", [
        (labels[risk], (cap, point.release_risk_pct, expanded[risk, cap].release_risk_pct,
                        point.covered_risk_pct, expanded[risk, cap].covered_risk_pct,
                        point.mean_drop_pp, expanded[risk, cap].mean_drop_pp))
        for (risk, cap), point in matched.items()
    ], SOURCE_MENU)
    audit.sentence("The full retained release has", evidence(replay.full_runs))
    audit.sentence("The same source-selected policies are evaluated on",
                   evidence(replay.covered_runs), evidence(replay.covered_workloads))
    reversal = matched.keys() == expanded.keys() and bool(matched) and all(
        expanded[key].release_risk_pct < point.release_risk_pct
        and expanded[key].covered_risk_pct > point.covered_risk_pct
        and expanded[key].mean_drop_pp > point.mean_drop_pp
        for key, point in matched.items()
    )
    displayed = Evidence(len(matched), SOURCE_MENU)
    position = audit.sentence("On these runs, expanded-grid patience saved more total steps", displayed)
    audit.assertion(position, "PD1 risk ordering reverses and expanded-grid test accuracy falls more", True, reversal, SOURCE_MENU)
    check_pd1_covered_step_savings(audit, replay.covered_runs, list(matched))
    expanded_misses = Evidence(sum(point.covered_risk_pct > cap for (_, cap), point in expanded.items()), SOURCE_MENU)
    matched_meets = Evidence(sum(point.covered_risk_pct <= cap for (_, cap), point in matched.items()), SOURCE_MENU)
    larger_drops = Evidence(sum(point.mean_drop_pp > matched[k].mean_drop_pp for k, point in expanded.items()), SOURCE_MENU)
    audit.sentence("On the subset of {n} runs with complete test trajectories, fraction-only and "
                   "expanded-grid patience each exceeded", evidence(replay.covered_runs),
                   expanded_misses, displayed, larger_drops)
    audit.sentence("Matched-count stayed within all {n} caps on that subset", matched_meets)
    audit.sentence("Expanded-grid patience exceeded {n} of the {n} displayed caps on this subset",
                   expanded_misses, displayed)
    audit.sentence("Matched-count patience met all", matched_meets)

    matched_best, expanded_best = (replay.best[grid] for grid in ("matched", "expanded"))
    low, high = sorted(matched_best)
    audit.sentence("Across all archived PD1 candidates", evidence(matched_best[low].total_saved_pct),
                   evidence(expanded_best[low].total_saved_pct), evidence(low))
    best = matched_best[high]
    count, delta = best.setting if best.setting is not None else (None, None)
    position = audit.sentence(r"At {n}\%, matched-count and expanded-grid patience each reach", evidence(high), evidence(best.total_saved_pct),
                              Evidence(count, source), Evidence(delta * 100 if delta is not None else None, source))
    audit.assertion(position, "PD1 full candidates tie at the upper ceiling with the same setting", True,
                    best == expanded_best[high], source)


def check_dense_deadline_grid(audit: Audit) -> None:
    from experiments.jmlr.fixedcap_deadline_grid import DENSE_PCT, DENSE_STEP_PCT, OUTPUT, markdown, replay

    report = OUTPUT.relative_to(RESULTS).as_posix()
    try:
        rows = replay(RESULTS)
        report_current = OUTPUT.read_text(encoding="utf-8") == markdown(rows)
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
        audit.record(0, "UNMATCHED", f"Fixed-deadline grid: {exc}")
        return
    audit.assertion(0, "Dense deadline report matches the replay", True, report_current, report)
    audit.sentence("The original fixed-deadline grid saves at most",
                   Evidence(max(row.original.saved_pct for row in rows), report),
                   Evidence(max(row.dense.saved_pct for row in rows), report))
    audit.sentence("A denser grid tests deadlines in",
                   *(Evidence(v, report) for v in (DENSE_STEP_PCT, DENSE_PCT[0], DENSE_PCT[-1])))
    audit.sentence("In ascending source-cap order on LOBO LCBench",
                   *(Evidence(row.dense.saved_pct, f"{report}: {row.risk} {row.cap_pct:g}% cap") for row in rows))
    audit.assertion(audit.sentence("All six realized risks are below their caps", Evidence(len(rows), report)),
                    "Every dense deadline realized risk is below its cap", True,
                    all(row.dense.risk_pct < row.cap_pct for row in rows), report)


def check_source_workload_bootstrap(audit: Audit) -> None:
    from experiments.jmlr.fixedcap_source_bootstrap import N_DRAWS, OUTPUT, markdown, replay

    report = OUTPUT.relative_to(RESULTS).as_posix()
    try:
        rows = replay(RESULTS)
        report_current = OUTPUT.read_text(encoding="utf-8") == markdown(rows)
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
        audit.record(0, "UNMATCHED", f"Source workload bootstrap: {exc}")
        return
    audit.assertion(0, "Source resampling report matches both replayed source mixtures", True, report_current, report)
    audit.sentence("For each source mixture, we drew", Evidence(N_DRAWS, report))
    excluded = [row for row in rows if row.mixture == "Excluding NAS-Bench-201"]
    capped = [row for row in excluded if row.risk == CAPPED]
    audit.sentence("With NAS-Bench-201 excluded, expanded-grid patience exceeded the",
                   *(Evidence(row.cap_pct, report) for row in capped),
                   *(Evidence(row.expanded_above_pct, report) for row in capped))
    audit.assertion(audit.sentence("In some draws, matched-count patience saved more"),
                    "Some source resamples reverse the LCBench savings ranking after exclusion", True,
                    any(row.expanded_lower_savings_pct > 0 for row in excluded), report)


def check_fixed_cap_weighting(audit: Audit) -> None:
    from experiments.jmlr.fixedcap_weighting import JSON_OUTPUT, MD_OUTPUT, WEIGHTINGS, markdown, replay

    filename = JSON_OUTPUT.name
    try:
        report = archive(filename)
        replayed = json.loads(json.dumps(replay(RESULTS)))
        markdown_current = MD_OUTPUT.read_text(encoding="utf-8") == markdown(report)
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
        audit.record(0, "UNMATCHED", f"Fixed-cap source weighting: {exc}")
        return
    audit.assertion(0, "Weighting JSON matches replay", True, report == replayed, filename)
    audit.assertion(0, "Weighting markdown matches JSON", True, markdown_current, MD_OUTPUT.name)

    table = re.search(r"\\label\{tab:fixedcap-weighting\}(.*?)\\end\{table\}", audit.text, re.S)
    if table is None:
        audit.record(0, "UNMATCHED", "Missing fixed-cap source weighting table")
        return
    paths = {
        (weighting, risk, point["source_cap_pct"]): ("weightings", weighting, risk, index)
        for weighting in WEIGHTINGS
        for risk in RISKS
        for index, point in enumerate(report["weightings"][weighting][risk])
    }
    risk_labels = {"Capped regret": CAPPED, "Premature-stop rate": PREMATURE}
    seen = set()
    for weighting, label in WEIGHTINGS.items():
        section = re.search(r"\\textit\{" + re.escape(label) + r"\}\}[^\n]*\n(.*?)\\(?:midrule|bottomrule)",
                            table[1], re.S)
        if section is None:
            audit.record(table.start(), "UNMATCHED", f"Missing weighting table section {label}")
            continue
        for row in re.finditer(r"^(Capped regret|Premature-stop rate) & (\d+\.\d+) & .+$", section[1], re.M):
            point = (weighting, risk_labels[row[1]], float(row[2]))
            offset = table.start(1) + section.start(1) + row.start()
            if point in seen or point not in paths:
                audit.record(offset, "UNMATCHED", f"Unexpected weighting table row {point}")
                continue
            seen.add(point)
            path = paths[point]
            fields = [key(filename, *path, "source_cap_pct")]
            fields.extend(key(filename, *path, grid, field)
                          for grid in ("matched", "expanded") for field in ("saved_pct", "risk_pct"))
            fields.append(key(filename, *path, "savings_gap_pp"))
            audit.numbers(offset, row[0], fields, f"Weighting {label}, {row[1]}")
            for grid, cell in zip(("matched", "expanded"), row[0].split(" & ")[2:4], strict=True):
                selected = key(filename, *path, grid)
                audit.assertion(offset, f"Weighting {label}, {row[1]} {grid} fallback marker",
                                r"\textsuperscript{F}" in cell, selected.value["setting"] is None,
                                selected.source)
    audit.assertion(table.start(), "Weighting table covers every reported cap", True, seen == set(paths), filename)

    highest_regret_cap = max(cap for _, risk, cap in paths if risk == CAPPED)
    lowest_premature_cap = min(cap for _, risk, cap in paths if risk == PREMATURE)
    audit.sentence("The main results weight source curves equally")
    audit.sentence(r"At the {n}\% capped-regret cap, the expanded-grid savings advantage",
                   key(filename, *paths["curve", CAPPED, highest_regret_cap], "source_cap_pct"),
                   *(key(filename, *paths[weighting, CAPPED, highest_regret_cap], "savings_gap_pp")
                     for weighting in WEIGHTINGS))
    matched_release = [key(filename, *path, "matched", "saved_pct")
                       for (weighting, _, _), path in paths.items() if weighting == "release"]
    maximum = max(matched_release, key=lambda e: e.value)
    audit.sentence("With equal release weights, matched-count patience saves", maximum)
    strict = key(filename, *paths["release", PREMATURE, lowest_premature_cap])
    setting = key(filename, *paths["release", PREMATURE, lowest_premature_cap], "matched", "setting", 0)
    lcb = key(COHORT, "benchmarks", "lcbench")
    horizons = {n for workload in lcb.value.values() for n in workload["evaluations"]}
    horizon = derive(next(iter(horizons)) if len(horizons) == 1 else None, lcb, operation="common logged horizon")
    offset = audit.sentence(r"At the {n}\% premature-stop cap under equal release weights",
                            key(filename, *paths["release", PREMATURE, lowest_premature_cap], "source_cap_pct"),
                            setting, horizon)
    audit.assertion(offset, "Expanded-grid falls back and matched-count patience exceeds the target horizon", True,
                    strict.value["expanded"]["setting"] is None
                    and setting.value is not None and horizon.value is not None and setting.value > horizon.value
                    and strict.value["matched"]["saved_pct"] == strict.value["expanded"]["saved_pct"] == 0,
                    f"{strict.source}, {horizon.source}")


def check_fixed_cap_testacc(audit: Audit) -> None:
    from experiments.jmlr.fixedcap_testacc import (
        OUTPUT, RUN_DROP_PP, RUN_REGRET_PCT, TAIL_PERCENTILE, WORKLOAD_DROP_PP, markdown, replay, self_check,
    )

    report_source = str(OUTPUT.relative_to(RESULTS))
    try:
        self_check()
        stats = replay(RESULTS)
        report = OUTPUT.read_text(encoding="utf-8")
        report_current = report == markdown(stats, RESULTS)
    except (AssertionError, OSError, ValueError, KeyError, TypeError) as exc:
        audit.record(0, "UNMATCHED", f"Fixed-cap test-accuracy replay: {exc}")
        return
    audit.assertion(0, "Fixed-cap test-accuracy report matches replay", True, report_current, report_source)
    threshold = Evidence(WORKLOAD_DROP_PP, "fixedcap_testacc.py: WORKLOAD_DROP_PP")
    percentile = Evidence(TAIL_PERCENTILE, "fixedcap_testacc.py: TAIL_PERCENTILE")

    def evidence(file: str, risk: str, cap: float, field: str) -> Evidence:
        row = stats[file, "lcbench", risk, cap]
        return Evidence(getattr(row, field), f"{file}: LOBO LCBench {risk} {cap:g}% replay, {field}")

    def drop(file: str, risk: str, cap: float) -> Evidence:
        return evidence(file, risk, cap, "mean_drop")

    exclusion_rows = [(risk, cap) for file, panel, risk, cap in stats
                      if file == PAIRED_NONB_EXPANDED and panel == "lcbench"]
    audit.sentence("The savings advantage is smaller at each capped-regret cap after the exclusion")

    def worst(files: tuple[str, ...]) -> Evidence:
        return max((drop(file, risk, cap) for file, panel, risk, cap in stats if file in files and panel == "lcbench"),
                   key=lambda e: e.value)

    audit.sentence("Across mixtures, mean LCBench test accuracy fell by up to",
                   worst((PAIRED_EXPANDED, PAIRED_NONB_EXPANDED)),
                   worst((PAIRED_MATCHED, PAIRED_NONB_MATCHED)))
    cap = max(cap for risk, cap in exclusion_rows if risk == CAPPED)
    audit.sentence(r"At the {n}\% capped-regret cap after excluding NAS-Bench-201",
                   Evidence(cap, f"{PAIRED_NONB_EXPANDED}: highest reported capped-regret cap"),
                   *(drop(file, CAPPED, cap) for file in (PAIRED_NONB_EXPANDED, PAIRED_NONB_MATCHED)))

    report_rows = [(line_number, [cell.strip() for cell in line.strip("|").split("|")])
                   for line_number, line in enumerate(report.splitlines(), 1) if line.startswith("|")]
    headings = next((cells for _, cells in report_rows if cells[0] == "Archive"), [])
    records = [(line_number, dict(zip(headings, cells, strict=True)))
               for line_number, cells in report_rows if len(cells) == len(headings)]
    counts: list[Evidence] = []
    joint: list[Evidence] = []
    for file in (PAIRED_NONB_EXPANDED, PAIRED_NONB_MATCHED):
        matches = [(line_number, row) for line_number, row in records
                   if row.get("Archive") == f"`{file}`" and row.get("Panel") == "LOBO LCBench"
                   and row.get("Source risk") == "Capped validation regret" and row.get("Cap (%)") == f"{cap:.2f}"]
        line_number, row = matches[0] if len(matches) == 1 else (0, {})
        counts.extend(Evidence(row.get(column), f"{report_source}:{line_number}#{column} ({file})")
                      for column in ("Workloads above threshold", "Workloads"))
        joint.extend(Evidence(row.get(column), f"{report_source}:{line_number}#{column} ({file})")
                     for column in ("Runs meeting both criteria", "Curves"))
    audit.sentence("Mean test accuracy drops by more than", threshold, *counts)
    audit.sentence("The largest per-curve drops are",
                   *(evidence(file, CAPPED, cap, "max_drop") for file in (PAIRED_NONB_EXPANDED, PAIRED_NONB_MATCHED)))
    audit.sentence("At that cap, {n} of {n} expanded-grid runs",
                   *joint, Evidence(RUN_DROP_PP, "fixedcap_testacc.py: RUN_DROP_PP"),
                   Evidence(RUN_REGRET_PCT, "fixedcap_testacc.py: RUN_REGRET_PCT"))
    audit.assertion(0, "Joint-count regret ceiling matches the validation criterion", True,
                    RUN_REGRET_PCT == key(RISK_CONFIG, "config", "premature_regret_threshold_pct").value,
                    RISK_CONFIG)

    table = re.search(r"\\caption\{(Held-out Learning Curve Benchmark \(LCBench\) test accuracy[^{}]+)\}\s*"
                      r"\\label\{tab:fixedcap-testacc\}(.+?)\\end\{table\}", audit.text, re.S)
    if table is None:
        audit.record(0, "UNMATCHED", "Missing fixed-cap test-accuracy table")
        return
    audit.numbers(table.start(1), table[1], [percentile, threshold], "Fixed-cap test-accuracy caption")
    header = re.search(r"^Risk & Source cap .*P\d+ drop.*$", table[2], re.M)
    if header:
        audit.numbers(table.start(2) + header.start(), header[0], [percentile, threshold], "Test-accuracy headings")
    else:
        audit.record(table.start(), "UNMATCHED", "Missing test-accuracy headings")
    sections = (
        ("Full source mixture", PAIRED_MATCHED, PAIRED_EXPANDED),
        ("Source mixture excluding NAS-Bench-201", PAIRED_NONB_MATCHED, PAIRED_NONB_EXPANDED),
    )
    for mixture, matched, expanded in sections:
        section = re.search(r"\\textit\{" + re.escape(mixture) + r"\}\}([^\n]*\n.*?)\\(?:midrule|bottomrule)",
                            table[2], re.S)
        if section is None:
            audit.record(table.start(), "UNMATCHED", f"Missing test-accuracy mixture {mixture}")
            continue
        seen = set()
        for row in re.finditer(r"^(Capped regret|Premature-stop rate) & (\d+\.\d+) .+$", section[1], re.M):
            risk, cap = RISK_LABELS[row[1]], float(row[2])
            position = table.start(2) + section.start(1) + row.start()
            if (risk, cap) in seen or (expanded, "lcbench", risk, cap) not in stats:
                audit.record(position, "UNMATCHED", f"Unexpected test-accuracy row {mixture}, {risk}, {cap}")
                continue
            seen.add((risk, cap))
            fields = [Evidence(cap, f"{expanded}: archived {risk} cap")]
            fields.extend(evidence(file, risk, cap, field)
                          for field in ("mean_drop", "p90_drop", "max_drop", "workloads_above")
                          for file in (matched, expanded))
            audit.numbers(position, row[0], fields, f"Test accuracy {mixture}")
        expected = {(risk, cap) for file, panel, risk, cap in stats if file == expanded and panel == "lcbench"}
        audit.assertion(table.start(), f"Test-accuracy table covers all reported caps for {mixture}",
                        True, seen == expected, expanded)


def check_paired_abs(audit: Audit) -> None:
    from experiments.jmlr.fixedcap_paired import markdown

    sources = f"{PAIRED_ABS_REPORT} regenerated from {PAIRED_ABS} and {PAIRED_EXPANDED}"
    report = (RESULTS / PAIRED_ABS_REPORT).read_text(encoding="utf-8")
    regenerated = markdown(archive(PAIRED_ABS), archive(PAIRED_EXPANDED), PAIRED_ABS, PAIRED_EXPANDED)
    audit.assertion(0, "Absolute-count paired report matches both archives", True, report == regenerated, sources)
    grid = key(PAIRED_ABS, "config", "patience_grid")
    audit.assertion(0, "Absolute-count paired replay uses the abs grid", True,
                    len(grid.value or []) == 100 and all(1 <= k <= 20 for k, _ in grid.value), grid.source)
    rows = {}
    for n, line in enumerate(regenerated.splitlines(), 1):
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] in ("lobo/lcbench", "lobo/pd1"):
            low, high = cells[6].strip("[]").split(", ")
            rows.setdefault(cells[0], []).append((cells[1], float(cells[2]), float(cells[5]), float(low), float(high), n))
    lc = rows.get("lobo/lcbench", [])
    deltas = [r[2] for r in lc]
    src = f"{PAIRED_ABS_REPORT} LOBO LCBench rows"
    position = audit.sentence("On the same paired workload draws, expanded-grid patience saves", Evidence(min(deltas), src),
                              Evidence(max(deltas), src), Evidence(len(lc), src), Evidence(0, src))
    audit.assertion(position, "Every LCBench absolute-count interval is above zero", True,
                    len(lc) == 6 and all(r[3] > 0 for r in lc), src)
    zero = [r[1] for r in rows.get("lobo/pd1", []) if r[0].startswith("Capped") and r[3] <= 0 <= r[4]]
    psrc = f"{PAIRED_ABS_REPORT} LOBO PD1 capped-regret rows containing zero"
    audit.sentence("On LOBO PD1, the capped-regret intervals of that", Evidence(0, psrc), *(Evidence(c, psrc) for c in zero))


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
    position = audit.sentence("Recalibrating matched-count and expanded-grid patience without the", nb_budget, target_count)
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

    position = audit.sentence("Calibration still selects budget-fraction settings from the expanded grid")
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
    interval_position = audit.sentence("All paired savings intervals remain above", Evidence(0, "null savings difference"))
    audit.assertion(interval_position, "Every source-exclusion interval is above zero", True,
                    bool(sensitivity) and all(row.lower.value > 0 and row.difference.value > 0
                                              for rows in sensitivity.values() for row in rows), sources)
    position = audit.sentence("The savings advantage is smaller at each capped-regret cap after the exclusion")
    capped = sensitivity.get("Capped regret", [])
    full_capped = full_source.get("Capped regret", [])
    audit.assertion(position, "Source exclusion reduces the savings difference at every capped-regret cap", True,
                    bool(capped) and len(capped) == len(full_capped)
                    and all(row.difference.value < full.difference.value for row, full in zip(capped, full_capped)),
                    f"{PAIRED_REPORT}, {sources}")
    if capped and full_capped:
        audit.sentence(r"At the {n}\% capped-regret cap, the savings difference shrinks",
                       capped[0].cap, full_capped[0].difference, capped[0].difference)
        check_nb_exclusion_workload_risk(audit, max(capped, key=lambda row: row.cap.value).cap)
    check_lcbench_release_caps(audit, "Release-average risks for matched-count and expanded-grid patience stay below",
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
    risk_claim = audit.sentence("Expanded-grid patience has higher realized capped regret")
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
    definition = audit.sentence("Our archive-wide sensitivity uses the", count)
    cohorts = key(COHORT, "benchmarks")
    horizons = {n for cohort in cohorts.value.values() for workload in cohort.values() for n in workload["evaluations"]}
    induced_counts = {max(1, round(q * n)) for q, _ in fraction_grid.value for n in horizons}
    audit.assertion(definition, "Matched counts equal fraction-induced counts across all archived horizons",
                    True, induced_counts == {k for k, _ in settings},
                    f"{cohorts.source}, {fraction_grid.source}, {grid.source}")
    audit.assertion(definition, "matched-count and fraction-only delta sets agree", True,
                    {d for _, d in settings} == {d for _, d in fraction_grid.value},
                    f"{grid.source}, {fraction_grid.source}")
    original = key(PAIRED_ABS, "config", "patience_grid")
    matched_counts = {k for k, _ in settings}
    original_counts = {k for k, _ in original.value}
    omitted = original_counts - matched_counts
    audit.sentence("The matched-count grid omits count",
                   derive(next(iter(omitted)) if len(omitted) == 1 else None,
                          original, grid, operation="sole omitted original count"))
    expanded = key(EXPANDED, "config", "patience_grid")
    overlap = audit.sentence("The matched-count and expanded grids share absolute counts")
    audit.assertion(overlap, "Expanded and matched-count grids have shared settings", True,
                    bool({tuple(setting) for setting in expanded.value} & {tuple(setting) for setting in settings}),
                    f"{expanded.source}, {grid.source}")

    files = (MATCHED, FRACTION, EXPANDED, ABSOLUTE)
    areas = {
        (panel, risk): [policy(file, panel, risk, PAT, "area") for file in files]
        for panel in PANELS.values() for risk in RISKS
    }
    example = audit.sentence("On LOBO LCBench, matched-count patience yields",
                             *(areas[LC, risk][0] for risk in RISKS))
    audit.sentence("The corresponding areas are",
                   *(areas[LC, risk][index] for index in (1, 3) for risk in RISKS))
    recovery = audit.sentence("Matched-count patience recovers less than half the fraction-only gain")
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
    own_veto = [difference(DELAY, OWN, r, KAN_VETO) for r in (MEAN, PREMATURE)]

    write("We replayed", derive(sum(w["curves"] for w in workloads), cohorts, operation="sum workload curves"),
          derive(len(workloads), cohorts, operation="count workloads"))
    write("The per-curve clipping limit is", definitions[0])
    percentile_source = ROOT / "experiments/jmlr/phase2_public.py"
    percentiles = re.search(r"np\.percentile\(finite, \[([\d.]+), ([\d.]+)\]\)",
                            percentile_source.read_text(encoding="utf-8"))
    interval = float(percentiles[2]) - float(percentiles[1]) if percentiles else None
    write("Brackets give descriptive {n}\\% paired bootstrap percentile intervals",
          Evidence(interval, "experiments/jmlr/phase2_public.py bootstrap percentiles"))
    extra_features = key(EXTRA, "config", "features")
    extra_count = derive(len(extra_features.value), extra_features, operation="len")
    write("For the secondary mean-validation-regret outcome, the", extra_count, difference(EXTRA, LC, MEAN),
          policy(EXTRA, LC, MEAN, PAT, "area"))
    write("On PD1, the {n}-feature KAN has", extra_count)
    cluster_counts = [derive(len(cohorts.value[cohort]), key(COHORT, "benchmarks", cohort), operation="count workloads")
                      for cohort in ("own_v2", "nb201")]
    write("Intervals for the locally recorded own v2 cohort", *cluster_counts)
    write("On LOBO own v2, the KAN veto changes", *own_veto, cluster_counts[0])
    write("In historical four-feature hindsight fits", feature_count)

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
    write("On held-out LCBench, expanded-grid patience has frontier areas of",
          *(policy(EXPANDED, LC, r, PAT, "area") for r in RISKS))
    write("The four-feature hindsight KAN", feature_count, kan_tolerance_pct,
          *(policy(EXPANDED, LC, r, KAN, "area") for r in RISKS))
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
    premature_gain_caps: dict[str, list[Evidence]] = {method: [] for method in (KAN_VETO, RIDGE_VETO)}
    for risk in RISKS:
        for fraction in operating_fractions(operating):
            point, cap = operating_point(LC, risk, fraction)
            baseline = policy(DELAY, LC, risk, PAT, "points", "saved", point)
            for method in (KAN_VETO, RIDGE_VETO):
                saved = policy(DELAY, LC, risk, method, "points", "saved", point)
                target = policy(DELAY, LC, risk, method, "points", "risk", point)
                point_sources.extend((cap, baseline, saved, target))
                if all(source.value is not None for source in (cap, baseline, saved, target)):
                    gain = saved.value > baseline.value and (
                        risk == CAPPED or target.value < cap.value
                    )
                    veto_savings[risk][method] += gain
                    if risk == PREMATURE and gain:
                        premature_gain_caps[method].append(cap)
    complete = bool(point_sources) and all(source.value is not None for source in point_sources)
    offset = write("Both vetoes save more than expanded-grid patience", *premature_gain_caps[KAN_VETO])
    audit.assertion(offset, "Both vetoes gain at the same premature-stop caps", True,
                    complete and premature_gain_caps[KAN_VETO] == premature_gain_caps[RIDGE_VETO], DELAY)
    audit.assertion(offset, "No LCBench veto savings gain at fixed capped-regret caps", True,
                    not any(veto_savings[CAPPED].values()) if complete else None, DELAY)
    write("We replay {n} exploratory control grids", Evidence(len((WIDE, FRACTION)), f"count({WIDE}, {FRACTION})"), folds(WIDE))
    epochs = [counts[0], epoch_max.value, *(k for k in counts if k > epoch_max.value)]
    write("The wide absolute-count grid adds to counts", *(derive(k, grid, operation="ordered distinct counts") for k in epochs))
    fractions = key(FRACTION, "config", "patience_grid")
    check_matched_count(audit, fractions)
    write("Fraction-only patience uses", derive(len({k for k, _ in fractions.value}), fractions, operation="count distinct fractions"))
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
    position = write("Fraction-only and expanded-grid patience have the same displayed areas on both primary risks in",
                     matching_areas, overlap)
    audit.assertion(position, "equal areas before and after rounding", True, exact_matches == displayed_matches,
                    f"{FRACTION}, {EXPANDED}: {exact_matches} exact and {displayed_matches} displayed matches")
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
    write("Prior work motivates the {n}\\% patience fraction",
          derive(100 * fixed_grid.value[0][0], fixed_grid, operation="fraction as percent"))
    fallback = key(FIXED10, "config", "fallbacks", "full")
    audit.assertion(write("For this untuned control, we set", derive(fixed_grid.value[0][1], fixed_grid, operation="min delta")),
                    "The fixed 10% control uses full-budget fallback", True, fallback.value == "full budget", fallback.source)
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
    audit.assertion(write("Under their respective replay schedules, standalone gates generally have lower"),
                    "Most standalone frontier contrasts favor expanded-grid patience", True,
                    sum(delta < 0 for delta in observed) > len(observed) / 2 if observed else None,
                    f"{EXPANDED}, {EXTRA}")
    lcpfn = "LC-PFN (probability of improvement)"
    write("In the same absolute-count comparison, LC-PFN gains", *(difference(LCPFN, LC, r, lcpfn) for r in RISKS))
    write("On LOBO NAS-Bench-201, it gains", difference(LCPFN, "lobo/nb201", CAPPED, lcpfn))
    write("On LOBO LCBench, the adapted LC-PFN frontier areas",
          *(difference(LCPFN_REL, LC, risk, lcpfn) for risk in RISKS))
    write(r"It gains \(", difference(LCPFN_REL, LC, MEAN, lcpfn), policy(LCPFN_REL, LC, MEAN, PAT, "area"))
    fx = "Fixed-fraction stop"
    fractions = key(BUDGETSTOP, "config", "fractions")
    write("It stops at evaluation", *(derive(q, fractions, operation="stop fraction") for q in fractions.value))
    nb_deltas = [difference(BUDGETSTOP, "lobo/nb201", risk, fx) for risk in RISKS]
    audit.assertion(write("On LOBO NAS-Bench-201, fixed-deadline stopping"),
                    "Fixed-fraction capped-regret deficit and premature-stop tie", True,
                    nb_deltas[0].value < 0 and nb_deltas[1].value == 0, BUDGETSTOP)
    write("On LOBO LCBench, its frontier areas for capped regret and the premature-stop rate are",
          *(policy(BUDGETSTOP, LC, r, m, "area") for m in (fx, PAT) for r in RISKS))
    gc = "Patience at gate checks"
    write("On LOBO LCBench, relative to expanded-grid patience, this timing change raises", difference(CADENCE, LC, PREMATURE, gc),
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
    target_savings = "At the {n} displayed caps, fractional patience saved"
    audit.assertion(audit.sentence(target_savings), "fraction grids below cap at LOBO LCBench caps", True, caps_ok, grid_md)
    src = Evidence(None, grid_md)
    cap_count = derive(len(grid_saved("Fixed-fraction stop")), src, operation="count caps")
    min_saved = derive(min(frac), src, operation="min saved")
    max_saved = derive(max(frac), src, operation="max saved")
    write(target_savings, cap_count, min_saved, max_saved)
    write("With all sources, fraction-only and expanded-grid patience saved", min_saved, max_saved, cap_count)
    intro = write("With full-source calibration, fraction-only and expanded-grid patience saved", cap_count)
    from experiments.jmlr.operating_points import CAP_FRACTIONS

    for risk in RISKS:
        for fraction in CAP_FRACTIONS:
            index, _ = operating_point(LC, risk, Evidence(100 * fraction, GRID_OPERATING))
            fraction_saved, expanded_saved, matched_saved = (
                policy(file, LC, risk, PAT, "points", "saved", index)
                for file in (FRACTION, PAIRED_EXPANDED, PAIRED_MATCHED)
            )
            audit.assertion(intro, "Fraction-only savings tie expanded-grid and exceed matched-count", True,
                            fraction_saved.value == expanded_saved.value and fraction_saved.value > matched_saved.value,
                            ", ".join(s.source for s in (fraction_saved, expanded_saved, matched_saved)))
    write("At those caps, absolute-count patience saves nothing",
          derive(max(grid_saved("Patience x min_delta (wide absolute-count)")), src, operation="max saved"))
    audit.assertion(audit.sentence("At those caps, absolute-count patience saves nothing"), "absolute-count saves nothing", True,
                    max(grid_saved("Patience x min_delta (absolute-count)")) == 0.0, grid_md)
    write("The {n}-feature KAN remains ahead", feature_count)

    candidates = key(PRECHELT, "config", "prechelt", "candidates")
    write("Within each outer split, source calibration selects among",
          *(derive(sum(c["rule"] == r for c in candidates.value), candidates, operation=f"count {r}")
            for r in ("GL", "UP")))
    write("On LOBO LCBench, the adapted GL/UP frontier areas",
          *(difference(PRECHELT, LC, risk, GL_UP) for risk in RISKS))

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
    write("The minimum strip length is",
          derive(minimum[1] if minimum else None, strip_rule, operation="fractional strip minimum"))

    delays = key(DELAY, "config", "delay_control", "budget_fractions")
    write("When patience proposes a stop, the control waits", *(key(DELAY, "config", "delay_control", "budget_fractions", i)
                                                               for i in range(len(delays.value))))
    fixed_deltas = [difference(DELAY, p, r, FIXED) for p in PANELS.values() for r in RISKS]
    write("For capped regret and the premature-stop rate, the frontier area for fixed delay differs",
          derive(max(abs(d.value) for d in fixed_deltas), *fixed_deltas, operation="max absolute difference"))
    write("For the secondary mean-validation-regret outcome on LOBO LCBench, fixed delay gains",
          difference(DELAY, LC, MEAN, FIXED), difference(DELAY, LC, MEAN, KAN_VETO))
    veto_zero = difference(DELAY, LC, MEAN, RIDGE_VETO)
    audit.assertion(write("and both vetoes gain"), "both vetoes gain zero on mean regret", True,
                    veto_zero.value == difference(DELAY, LC, MEAN, KAN_VETO).value == 0, veto_zero.source)
    write("The ridge veto's capped-regret gain in that panel", difference(VETO, LC, CAPPED, RIDGE_VETO), folds(VETO),
          difference(FIVE_FOLD, LC, CAPPED, RIDGE_VETO), folds(FIVE_FOLD))
    write("On LOBO LCBench, for capped regret and the premature-stop rate, respectively, the KAN veto differences are",
          *before_wmt, *(difference(DELAY, LC, r, RIDGE_VETO) for r in RISKS))
    write("On LOBO own v2, both vetoes", *(derive(-d.value, d, operation="size of reduction")
                                           for d in (own_veto[1], difference(DELAY, OWN, PREMATURE, RIDGE_VETO))))

    extra_veto_risks = ((LC, CAPPED), (LC, PREMATURE), (OWN, PREMATURE))
    extra_veto_claim = "The {n}-feature KAN veto has LOBO LCBench frontier-area differences"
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
    write("We repeated the WMT exclusion", folds(NOWMT))
    write("The LOBO PD1 target count falls", *(key(f, "panels", PD, "target_curves") for f in (EXPANDED, NOWMT)))
    write("On LOBO LCBench, only the sources change", key(NOWMT, "panels", LC, "target_curves"))
    wmt_panels = (PD, "lowo/pd1", POOL, LC)
    write("The capped-regret differences were", *(difference(NOWMT, p, CAPPED) for p in wmt_panels))
    write("The differences for the premature-stop rate were", *(difference(NOWMT, p, PREMATURE) for p in wmt_panels))
    write("In the exploratory rerun that excluded WMT and reassigned folds",
          before_wmt[0], after_wmt[0], before_wmt[1], after_wmt[1])


def check_frontier_and_cohort_tables(audit: Audit) -> None:
    panels = {label.lower().replace(" ", "-").replace("nas-bench-201", "nasbench201"): panel
              for label, panel in PANELS.items()}
    ridge = "Ridge (hindsight)"
    methods = {"Expanded-grid patience": (EXPANDED, PAT), "KAN, 4 features": (EXPANDED, KAN),
               "Ridge, 4 features": (EXPANDED, ridge), "Additive EBM": (EXPANDED, "EBM additive (hindsight)"),
               "KAN, 7 features": (EXTRA, KAN), "Ridge, 7 features": (EXTRA, ridge),
               "KAN veto, 4 features": (VETO, KAN_VETO), "Ridge veto, 4 features": (VETO, RIDGE_VETO)}
    cohort_names = {"own v2": "own_v2", "PD1": "pd1", "NAS-Bench-201": "nb201", "LCBench": "lcbench"}
    for table in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", audit.text, re.S):
        label_match = re.search(r"\\label\{tab:([^}]+)\}", table[0])
        if label_match is None:
            continue
        name = label_match[1]
        if name not in {*panels, "grid", "main", "envelopes", "data"}:
            continue
        for row in re.finditer(r"^([^&\n]+) & (.+?)\s*\\\\$", table[0], re.M):
            label, cells = row[1], row[2].split(" & ")
            fields: list[Evidence] = []
            offset = table.start() + row.start(2)
            if name == "data" and label in {*cohort_names, "Total"}:
                source = key(COHORT, "benchmarks")
                groups = ([g for bench in source.value.values() for g in bench.values()] if label == "Total"
                          else list(source.value[cohort_names[label]].values()))
                values = [len(groups), sum(g["curves"] for g in groups)]
                if label != "Total":
                    evals = [n for g in groups for n in g["evaluations"]]
                    values.extend(sorted({min(evals), max(evals)}))
                fields = [derive(v, source, operation=f"{label} cohort summary") for v in values]
            elif name in panels and label in methods:
                file, method = methods[label]
                panel = panels[name]
                for cell, risk in zip(cells, (*RISKS, MEAN, TEST_DROP), strict=True):
                    if method == PAT:
                        fields = [policy(file, panel, risk, method, "area")]
                    else:
                        path = (file, panel, risk, method, "minus_patience")
                        fields = [policy(*path, "difference"), *(policy(*path, "ci95", i) for i in range(2))]
                    if cell == "--":
                        audit.assertion(offset, "Unavailable target metric", True, fields[0].value is None
                                        or not isfinite(fields[0].value), fields[0].source)
                    else:
                        audit.numbers(offset, cell, fields, f"tab:{name} {label} {risk}")
                    offset += len(cell) + 3
                continue
            elif name == "grid" and label in PANELS:
                fields = [policy(EXPANDED, PANELS[label], risk, KAN, "area") for risk in RISKS]
            elif name == "main" and label in ("LOWO", "LOBO", "Pooled"):
                target = cells.pop(0)
                offset += len(target) + 3
                panel = PANELS[label if label == "Pooled" else f"{label} {target}"]
                fields = [difference(file, panel, risk, method)
                          for file, method in ((EXPANDED, KAN), (EXTRA, KAN), (VETO, KAN_VETO)) for risk in RISKS]
            elif name == "envelopes" and label in PANELS:
                fields = [key(file, "panels", PANELS[label], "comparison", risk, "policies", f"{method} | envelope", "area")
                          for file, method in ((EXPANDED, PAT), (EXPANDED, KAN), (EXTRA, KAN), (VETO, KAN_VETO))
                          for risk in RISKS]
            else:
                continue
            audit.numbers(offset, " & ".join(cells), fields, f"tab:{name} {label}")


def check_secondary_results(audit: Audit) -> None:
    from scipy.stats import sem, t, wilcoxon

    write = audit.sentence
    source = "formula_stability_real.json"
    fit = key(COHORT, "protocols", LC, "x5_div_budget", "folds", "lcbench", "kan", 1, "hindsight")
    features = key(EXPANDED, "config", "features")
    four = derive(len(features.value), features, operation="feature count")
    write("As an illustration, take the", four, derive(fit.value["seed"], fit, operation="fit seed"))
    # Check the complete expression, including coefficient signs, variables and power.
    terms = re.fullmatch(
        r"([\d.]+)\*epochs_since_improvement - ([\d.]+)\*gpu_hours_remaining_vs_budget"
        r" \+ ([\d.]+)\*loss_plateau_score - ([\d.]+)\*lr_decay_benefit"
        r" - ([\d.]+)\*\(([\d.]+) - ([\d.]+)\*gpu_hours_remaining_vs_budget\)\*\*(\d+) \+ ([\d.]+)",
        fit.value["formula"])
    formula = re.search(r"f\(P,O,B,D\)=.*?(?=\\label\{eq:formula\})", audit.text, re.S)
    if terms and formula:
        d, b, p, o, outer, intercept, slope, power, const = terms.groups()
        expected = f"f(P,O,B,D)={const}+{p}P-{o}O-{b}B+{d}D-{outer}({intercept}-{slope}B)^{power}."
        printed = re.sub(r"\s|\\notag|\\\\|&|\{\}", "", formula[0])
        audit.assertion(formula.start(), "Archived symbolic expression", True, printed == expected, fit.source)
        audit.checked.update(formula.start() + m.start() for m in prose_numbers(formula[0]))
    else:
        audit.record(0, "UNMATCHED", "Missing archived or printed symbolic expression")
    def stat(label: str, *path: str | int) -> Evidence:
        return key(source, "by_label", label, *path)

    fits = stat("hindsight", "fits")
    write("The separate formula study covers", fits, stat("rule", "fits"))
    normalizations = key(COHORT, "config", "x5_normalizations")
    seeds = key(COHORT, "config", "gate_seeds")
    nseeds = derive(len(seeds.value), seeds, operation="seed count")
    normalized = derive(fits.value // len(normalizations.value), fits, normalizations, operation="fits per normalization")
    write("The archive normalizes time", derive(int(normalizations.value[0].removeprefix("x5_div")), normalizations,
                                                operation="fixed normalization divisor"))
    write("For each normalization and label type", nseeds,
          derive(normalized.value // nseeds.value, normalized, nseeds, operation="outer splits"), normalized)
    write("The expanded hindsight expressions", stat("hindsight", "terms_median"))
    reference = key(source, "reference")
    write("The empirical reference sample", derive(int(re.search(r"([\d,]+) per benchmark", reference.value)[1]
                                                         .replace(",", "")), reference, operation="reference sample size"))
    write("Each contrast changes", Evidence(1, "one-feature partial dependence"),
          *(derive(int(re.search(r"(\d+)"+suffix, reference.value)[1]), reference, operation="feature percentile")
            for suffix in ("th percentile$", "th minus")))
    write("The archive classifies contrasts", key(source, "effect_threshold"))
    for prefix, feature, sign in (("The plateau contrast", 0, "positive"), ("The time-since-improvement contrast", 3, "positive"),
                                   ("The remaining-budget contrast", 2, "negative")):
        name = features.value[feature]
        count = stat("hindsight", "effect_direction_counts", name, sign)
        write(prefix, count, *([fits] if feature == 0 else []), stat("hindsight", "effect_size_p10_p50_p90", name, 1))
    write("The rule-label fits have", stat("rule", "effect_size_p10_p50_p90", features.value[3], 1))
    low = Evidence(10, f"{source}#seed_spearman_p10_p50_p90")
    write("On observed decision points, the median", stat("hindsight", "seed_spearman_p10_p50_p90", 1),
          low, stat("hindsight", "seed_spearman_p10_p50_p90", 0))
    write("After averaging scores across seeds", stat("hindsight", "fold_spearman_p10_p50_p90", 1))
    comparison = "LC-PFN (probability of improvement)"
    write("Under the historical absolute-count patience comparison",
          *(derive(-d.value, d, operation="deficit") for panel in ("lowo/own_v2", "lowo/lcbench")
            for d in [difference(LCPFN, panel, TEST_DROP, comparison)]))

    live = key("../closed_loop.json", "summary")
    def prototype(value: float, label: str) -> Evidence:
        return derive(value, live, operation=label)
    runs = live.value
    diffs = [row["best_val_controlled"] - row["best_val_uncontrolled"] for row in runs]
    rel = [100 * d / row["best_val_uncontrolled"] for d, row in zip(diffs, runs, strict=True)]
    count = prototype(len(runs), "matched configurations")
    write("On {n} held-out configurations", count, prototype(sum(r["epochs_run"] for r in runs), "epochs run"),
          prototype(sum(r["epochs_budget"] for r in runs), "planned epochs"))
    ci = t.interval(.95, len(rel) - 1, loc=mean(rel), scale=sem(rel))
    write("Relative to matched uncontrolled runs that used the full budget", prototype(mean(rel), "mean relative change"), Evidence(95, "paired t interval"),
          *(prototype(x, "paired t endpoint") for x in ci))
    zero = Evidence(0, "zero difference")
    write("Four of the {n} paired differences", prototype(diffs.count(0), "unchanged pairs"), count, zero)
    write("The two-sided Wilcoxon", Evidence(2, "two-sided alternative"),
          prototype(wilcoxon(diffs, zero_method="zsplit", alternative="two-sided").pvalue, "paired Wilcoxon p"), zero)
    for panel, prefix in ((LC, "Using the least-risk fallback"), (POOL, "The pooled differences move")):
        write(prefix, *([four] if panel == LC else []),
              *(key(EXPANDED, "panels", panel, "comparison", risk, "policies", f"{KAN} | {risk} | least_risk",
                    "minus_patience", "difference") for risk in RISKS))
    more = key(EXTRA, "config", "features")
    seven = derive(len(more.value), more, operation="feature count")
    write("The seven-feature run has smaller", seven, four)
    write("We did not test the difference between the four-", four, seven)
    write("The frontier-area differences are", *(difference(EXTRA, panel, r) for panel in (PD, "lowo/pd1") for r in RISKS))
    write("On LOBO LCBench the seven-feature KAN still trails", seven,
          *(derive(-v.value, v, operation="deficit") for v in [difference(EXTRA, LC, r) for r in RISKS]),
          seven, *(derive(-v.value, v, operation="deficit") for v in
                   [difference(EXTRA, LC, r, "Ridge (hindsight)") for r in RISKS]))


def check_calibration_protocol(audit: Audit) -> None:
    from experiments.jmlr.operating_points import CAP_FRACTIONS

    source = "experiments/jmlr/phase2c.py"
    replay = (ROOT / source).read_text(encoding="utf-8")
    selection = audit.sentence("For each source cap, calibration selects a setting separately in each outer split "
                               "and separately for each seed of the standalone Kolmogorov--Arnold network (KAN)")
    fraction = Evidence(100 * CAP_FRACTIONS[0], "operating_points.py#CAP_FRACTIONS")
    index, _ = operating_point(LC, CAPPED, fraction)
    for panel in ("lowo/lcbench", POOL):
        folds = key(EXPANDED, "panels", panel, "folds")
        slots = {fold["choices"][PAT][CAPPED]["full"][0][index] for fold in folds.value.values()}
        audit.assertion(selection, "Patience calibration can select different slots across outer splits",
                        True, len(slots) > 1, folds.source)
    seeds = key(PAIRED_EXPANDED, "config", "gate_seeds")
    choices = key(PAIRED_EXPANDED, "panels", LC, "folds", "lcbench", "choices", KAN, CAPPED, "full")
    slots = [row[index] for row in choices.value]
    audit.assertion(selection, "Standalone KAN has separate source selections for all gate seeds",
                    True, len(slots) == seeds.value and len(set(slots)) > 1, f"{choices.source} = {slots}")
    pooling = audit.sentence("We pool the held-out outcomes and average across standalone KAN seeds")
    audit.assertion(pooling, "Replay pools held-out split outcomes and averages standalone KAN outcomes",
                    True, all(fragment in replay for fragment in (
                        "policies[k][:, cols] = v", "scored(P.KAN_H, kan_scores, job.seeds)",
                        'put(f"{name} | {risk} | {fb}", stack, denom)', "policies[name] += value / denom",
                    )), source)
    position = audit.sentence("The resulting target risk can exceed the source cap")
    index, cap = operating_point(PD, PREMATURE, fraction, PAIRED_EXPANDED)
    realized = policy(PAIRED_EXPANDED, PD, PREMATURE, PAT, "points", "risk", index)
    audit.assertion(position, "Held-out PD1 risk can exceed the source cap", True,
                    realized.value > cap.value if None not in (realized.value, cap.value) else None,
                    f"{realized.source} = {realized.value}, {cap.source} = {cap.value}")


def check_protocol_numbers(audit: Audit) -> None:
    from experiments.jmlr.phase1_replay import THRESHOLDS
    from experiments.jmlr.operating_points import CAP_FRACTIONS
    from experiments.jmlr.phase2_public import PD1_OUTPUT, TUNE_BUDGETS, read_public

    write = audit.sentence

    def implementation(path: str, fragment: str, *values: float) -> list[Evidence]:
        # Pin the implementation as well as the reported constants. Some values are unit conversions.
        present = fragment in (ROOT / path).read_text(encoding="utf-8")
        return [Evidence(value if present else None, f"{path} [{fragment}]") for value in values]

    def cfg(field: str, *path: str | int) -> Evidence:
        return key(RISK_CONFIG, "config", field, *path)

    def scaled(e: Evidence) -> Evidence:
        return derive(100 * e.value, e, operation="fraction as percent")

    features = key(EXPANDED, "config", "features")
    four = derive(len(features.value), features, operation="feature count")
    extra = key(EXTRA, "config", "features")
    seven = derive(len(extra.value), extra, operation="feature count")
    gate_seeds = key(EXPANDED, "config", "gate_seeds")
    clip, premature = cfg("val_regret_clip_pct"), cfg("premature_regret_threshold_pct")
    zero, one, percent = (Evidence(v, label) for v, label in ((0, "zero reference"), (1, "unit fraction"),
                                                                (100, "percentage scale")))
    interval = Evidence(95, "2.5th to 97.5th bootstrap percentiles")
    feature_code = "kan_gate/features.py"
    public_code = "experiments/jmlr/phase2_public.py"
    write("sets a fixed patience count for a single", Evidence(10, "Vinod (2023), PDF p. 13"))
    write("In one electroencephalography", one, Evidence(10, "Truong et al. (2026), Appendix C.3"))
    write("On PD1, "+r"\(u_t\)", one)
    write("The percentage of the recorded budget", percent, one)
    write("For a positive reference loss", percent)
    write("We evaluate mean validation regret", premature, clip)
    write("When the current loss", one)
    grid = key(EXPANDED, "config", "patience_grid")
    counts = [n for n, _ in grid.value if n >= 1]
    write("The absolute-count patience grid uses", *(derive(op(counts), grid, operation=op.__name__) for op in (min, max)))
    fractions = key(FRACTION, "config", "patience_grid")
    write("Expanded-grid patience retains", *(derive(100 * q, fractions, operation="grid fraction")
                                              for q in sorted({n for n, _ in fractions.value})))
    write(r"A fraction \(q\) gives count", one)
    write("A score of", percent)
    write("Remaining gain at or above", zero)
    write("The main tolerance is", scaled(cfg("tau")), scaled(cfg("tau_sweep", 0)))
    write("Gates check at evaluation", cfg("first_check"), cfg("check_every"))
    write("The four inputs lie in", four, zero, one)
    write(r"Let \(a\) and \(z\) be", *implementation(feature_code, "window: int = 5", 5))
    write("The plateau feature is", *implementation(feature_code, "1.0 - relative_drop * 10", 1, 10, 0),
          *implementation(feature_code, "scale = abs(recent[0]) + 1e-8", 10, -8), zero, one)
    write("Pairs with a zero difference", zero)
    write("The unused fraction", one)
    write("The seven-feature variant adds", seven,
          derive(len(extra.value) - len(features.value) - 1, extra, features, operation="number of counters"),
          *(derive(float(re.search(r"improve_([\d.]+)pct", name)[1]), extra, operation=name) for name in extra.value[4:6]))
    write(r"The variant computes the recent best-loss gain feature using a lag of "
          r"\(\max(1,\operatorname{round}(0.1T))\) logged evaluations",
          *implementation(public_code, "lag = max(1, int(round(0.1 * budget)))", 1, .1))
    write("The KAN veto uses the mean score", gate_seeds)
    point_grid = policy(EXPANDED, LC, CAPPED, PAT, "points", "saved")
    write("For capped regret and premature-stop rate, we sweep",
          derive(len(point_grid.value), point_grid, operation="number of source caps"),
          *(key(EXPANDED, "panels", LC, "comparison", risk, "cap_range", edge)
            for risk in RISKS for edge in (0, 1)))
    write("The fixed-cap tables show",
          *(Evidence(100 * fraction, "experiments/jmlr/operating_points.py#CAP_FRACTIONS")
            for fraction in CAP_FRACTIONS))
    audit.assertion(0, "Source caps use equally spaced fractions of each risk range", True,
                    list(TUNE_BUDGETS) == [i * (1 / (len(point_grid.value) - 1)) for i in range(len(point_grid.value))],
                    "experiments/jmlr/phase2_public.py#TUNE_BUDGETS")
    calibration_path = ROOT / "experiments/jmlr/phase2c.py"
    audit.assertion(write("The primary calibration weights source runs equally"),
                    "Source calibration averages eligible runs equally", True,
                    "return covered[..., 0].mean(axis=1), covered[..., metric].mean(axis=1) * scale"
                    in calibration_path.read_text(encoding="utf-8"), "experiments/jmlr/phase2c.py")

    nb_source = "experiments/data_public/nb201/conversion_audit.json"
    nb_audit = json.loads((ROOT / nb_source).read_text(encoding="utf-8"))
    excluded = [nb_audit["excluded"][dataset] for dataset in ("cifar100", "ImageNet16-120")]
    schedules = [
        [(int(budget), int(points), count) for entry, count in item["loss_coverage_by_budget_split_points"].items()
         for budget, split, points in [entry.split("/")] if split == item["validation_split"]]
        for item in excluded
    ]
    long_schedules = [max(schedule) for schedule in schedules]
    position = write("In the sampled archive records for CIFAR-100 and ImageNet16-120",
                     Evidence(long_schedules[0][0], nb_source), Evidence(long_schedules[0][1], nb_source))
    audit.assertion(position, "Each excluded workload has one validation observation per sampled long run", True,
                    all((budget, points, count) == (long_schedules[0][0], 1, len(item["candidate_ids"]))
                        and item["complete_200_epoch_curves"] == 0
                        for (budget, points, count), item in zip(long_schedules, excluded, strict=True)), nb_source)
    write("We assign whole workloads to folds in round-robin order", folds(EXPANDED))
    write("For standalone KAN, we calibrate", gate_seeds)
    write(r"Here \(\mathcal C\) is", *implementation("experiments/jmlr/phase2c.py", "np.linspace(0, cap_max, 201)", 201))
    boot = key(EXPANDED, "config", "bootstrap")
    write("We use {n} paired bootstrap draws", derive(int(boot.value.split()[0]), boot, operation="draw count"))
    write("Frontier-area differences and their", interval)
    cohort = key(COHORT, "benchmarks")
    curves = {b: derive(sum(w["curves"] for w in groups.values()), cohort, operation=f"{b} curves")
              for b, groups in cohort.value.items()}
    total = derive(sum(x.value for x in curves.values()), cohort, operation="all retained curves")
    # Local recording files carry each configuration's actual recording seed.
    own_seeds = set()
    for workload in cohort.value["own_v2"]:
        path = ROOT / "experiments/data_v2" / f"curves_{workload.split('/')[1]}.jsonl"
        with path.open(encoding="utf-8") as stream:
            own_seeds.update(json.loads(line)["seed"] for line in stream if line.strip())
    write("Each configuration uses recording seeds", *(Evidence(x, "experiments/data_v2/curves_*.jsonl seed")
                                                        for x in sorted(own_seeds)))
    write("and all {n} curves have complete test-accuracy trajectories", curves["own_v2"])
    lcb_groups = cohort.value["lcbench"].values()
    common_count, = {w["curves"] for w in lcb_groups}
    write("We sampled {n} curves per dataset from the LCBench", derive(common_count, cohort, operation="LCBench curves per workload"))
    write("We sampled those curves with seed", key(COHORT, "conversion", "lcbench", "sampling_seed"), one, cfg("public_budget"))
    write("All {n} curves have complete test-accuracy trajectories", curves["lcbench"])
    write("For NAS-Bench-201, we sample", curves["nb201"], key(COHORT, "conversion", "nb201", "sampling_seed"))
    write("At evaluation", one)
    pd1 = key(COHORT, "conversion", "pd1", "datasets")
    pd1_groups, _ = read_public(PD1_OUTPUT, "pd1")
    pd1_source = PD1_OUTPUT.relative_to(ROOT).as_posix() + "/curves_*.jsonl#global_step"
    schedule = write("Within each of the {n} retained workloads, all sampled trials share the same recorded checkpoint sequence",
                     Evidence(len(pd1_groups), pd1_source))
    audit.assertion(schedule, "Checkpoint sequences agree within each workload across all retained PD1 trials", True,
                    pd1_groups.keys() == pd1.value.keys()
                    and sum(map(len, pd1_groups.values())) == curves["pd1"].value
                    and all(runs and all(run.get("global_step") for run in runs)
                            and len({tuple(run["global_step"]) for run in runs}) == 1
                            for runs in pd1_groups.values()), pd1_source)
    pd1_limits = "MIN_POINTS, MIN_CONFIGS, MAX_CONFIGS = 10, 20, 100"
    write("We retain completed trials with", *implementation("experiments/jmlr/pd1_convert.py", pd1_limits, 10), one)
    write("We sample up to", *implementation("experiments/jmlr/pd1_convert.py", pd1_limits, 100),
          key(COHORT, "conversion", "pd1", "sampling_seed"))
    coverage = [w["complete_test_accuracy_curves"] for w in pd1.value.values()]
    write("Eight workloads comprising", derive(sum(n > 0 for n in coverage), pd1, operation="covered workloads"),
          derive(sum(coverage), pd1, operation="covered curves"))
    pooled = key(EXPANDED, "panels", POOL, "folds")
    write("The pooled evaluation uses", derive(len(pooled.value), pooled, operation="pooled folds"))
    write("All {n} curves have finite validation losses", total)
    write("The LCBench and NAS-Bench-201 source repositories", Evidence(2.0, "Apache License version"))
    write("The PD1 data use", Evidence(4.0, "PD1 CC BY 4.0 license"))
    write("Replay clips the score", zero, percent)
    rule = "kan_gate/reference_policy.py"
    write(r"The hand-written \texttt", *implementation(rule, '"early_stop": 90.0', 90),
          *implementation(rule, "plateau > 0.85 and (budget_left < 0.5 or since_improve > 0.4)", .85, .5, .4))
    write("If the stop condition fails", *implementation(rule, '"adjust_lr": 50.0', 50),
          *implementation(rule, "plateau > 0.55 and lr_benefit > 0.4", .55, .4), *implementation(rule, '"continue": 10.0', 10))
    write("Its stopping score is", *implementation("experiments/jmlr/lcpfn_scores.py", "100 * (1 - p)", 100, 1))
    write("They normalize the observed prefix before inference and use a confidence level",
          Evidence(.95, "https://arxiv.org/html/2310.20447#S4.SS3"))
    lcpfn_scores = "experiments/jmlr/lcpfn_scores.py"
    published_rule = (
        r"At each decision cutoff, \citet[Section~4.3]{adriaensen2023} estimate, for each remaining epoch, "
        "the probability of beating the best result observed across runs so far."
    )
    audit.assertion(write(r"At each decision cutoff, \citet[Section~4.3]{adriaensen2023}"),
                    "Published LC-PFN incumbent and prediction horizon",
                    True, published_rule in audit.text, "https://arxiv.org/html/2310.20447#S4.SS3")
    adaptation = write("Our exploratory adaptation predicts improvement over the current run's best observed "
                       "validation accuracy at the final evaluation using clipped validation accuracy")
    scorer = (ROOT / lcpfn_scores).read_text(encoding="utf-8")
    cadence = re.search(r"^FIRST, EVERY, MAX_X, MAX_CTX = (\d+), (\d+),", scorer, re.MULTILINE)
    position = write("The replay checks after evaluation",
                     *(Evidence(cadence[i] if cadence else None, lcpfn_scores) for i in (1, 2)))
    audit.assertion(position, "LC-PFN checks use the scorer cadence and exclude the terminal evaluation", True,
                    "for j, seen in enumerate(range(FIRST, T, EVERY)):" in scorer, lcpfn_scores)
    candidate = Evidence(THRESHOLDS[-1], "experiments/jmlr/phase1_replay.py#THRESHOLDS")
    probability = derive((100 - candidate.value) / 100, candidate,
                         operation="invert the LC-PFN score 100 * (1 - p)")
    position = write("The candidate threshold of", candidate, probability)
    audit.assertion(position, "LC-PFN stops at or above the candidate score", True,
                    "hit = clipped[None] >= levels[:, None, None]" in (ROOT / public_code).read_text(encoding="utf-8"),
                    public_code)
    accuracy_clip = re.search(r"acc = np\.clip\(acc, (\d+), (\d+)\)", scorer)
    position = write("Our replay feeds the validation-accuracy prefix clipped to",
                     *(Evidence(accuracy_clip[i] if accuracy_clip else None, lcpfn_scores) for i in (1, 2)))
    audit.assertion(position, "LC-PFN feeds clipped accuracy prefixes directly to the model", True,
                    all(fragment in scorer for fragment in ("prefix = acc[:, ctx]", "prefix[ok].T.copy()",
                                                            "model((xs, pre), single_eval_pos=len(ctx))")),
                    lcpfn_scores)
    audit.assertion(adaptation, "LC-PFN predicts at the final evaluation against the best observed validation accuracy",
                    True, all(fragment in scorer for fragment in (
                        'r["val_acc"]', 'np.r_[x[ctx], x[T - 1]]', 'np.nanmax(acc[ok, :seen], axis=1)',
                        'crit.pi(logits, best)',
                    )), lcpfn_scores)
    write("We use logged evaluation indices",
          *implementation(lcpfn_scores, "MAX_X, MAX_CTX = 4, 2, 100.0, 100", 100),
          *implementation(lcpfn_scores, "return e if T <= MAX_X else 1 + (MAX_X - 1) * (e - 1) / (T - 1)", 1, 100))
    write("We subsample prefixes longer than",
          *implementation(lcpfn_scores, "MAX_X, MAX_CTX = 4, 2, 100.0, 100", 100))
    provenance = re.search(
        r"The archived scores used \\texttt\{lcpfn\} version (\d+\.\d+\.\d+) with its default checkpoint,"
        r" whose Secure Hash Algorithm digest \(SHA-(\d+)\) is \\path\{([a-f0-9]+)\}\.", audit.text,
    )
    # The archived score JSON has no metadata. Pin the identifiers recovered from the original venv
    # named by run_lcpfn.cmd so the paper audit can also run without that local installation.
    source = "run_lcpfn.cmd scoring environment: lcpfn wheel metadata and default checkpoint bytes"
    if provenance:
        version, bits, digest = provenance.groups()
        audit.assertion(provenance.start(), "LC-PFN package version", True, version == "0.1.3", source)
        for component in re.finditer(r"\d+", version):
            audit.checked.add(provenance.start(1) + component.start())
        audit.number(provenance.start(2), bits, Evidence(256, source), "LC-PFN checkpoint digest algorithm")
        audit.assertion(provenance.start(), "LC-PFN default checkpoint digest", True,
                        digest == "195df6bafff54addf3535ceb15944d1f6d48924221911f7b48517dab2e0e7b84", source)
    else:
        audit.record(0, "UNMATCHED", "Missing LC-PFN package and checkpoint provenance")
    write("Equal finite losses yield", zero)
    write("If a candidate has undefined regret", Evidence(3, f"{CAPPED}, {MEAN}, {PREMATURE}"))
    deltas = sorted({d for _, d in grid.value})
    write("Each absolute count and budget fraction is paired", *(derive(100*d, grid, operation="min delta percent") for d in deltas))
    fixed = cfg("thresholds")
    write("The standalone grid includes fixed thresholds", cfg("thresholds", 0), cfg("thresholds", -1),
          derive(fixed.value[1]-fixed.value[0], fixed, operation="threshold spacing"),
          *(cfg("fixed_grid_tail", i) for i in range(len(cfg("fixed_grid_tail").value))))
    write("It also includes thresholds at source-score percentiles",
          *(cfg("training_score_percentiles", i) for i in range(len(cfg("training_score_percentiles").value))))
    veto = key(VETO, "config", "veto", "levels")
    write("The candidate set contains plain patience", *(derive(v, veto, operation="veto level") for v in veto.value))
    write("Source and target risk caps range", *(cfg("risk_cap_ranges", r, i) for r in (MEAN, PREMATURE, CAPPED) for i in (0, 1)))
    write("For signed test-accuracy drop, the range", *(cfg("risk_cap_ranges", TEST_DROP, i) for i in (0, 1)))
    write("The capped-regret metric can reach", clip)
    write("For the recent best-loss gain feature, we compare", *implementation(public_code, "max(1, int(round(0.1 * budget)))", 1, .1))
    write("A zero or non-finite reference gives", zero, zero)
    write("We multiply the relative gain", *implementation(public_code, "gain * 10, nan=0.0, posinf=1.0, neginf=0.0), 0, 1", 10, 0, 1))
    write("We fit two ridge regression models with penalty",
          *implementation(public_code, "Ridge(alpha=1e-3)", 2, 10, -3), one, one)
    write("Each KAN fit randomly splits its source decision points",
          *implementation(public_code, "split = int(len(order) * 0.8)", 80, 20))
    phase2c = (ROOT / "experiments/jmlr/phase2c.py").read_text(encoding="utf-8")
    audit.assertion(write("Ridge and EBM receive the full fitting set from each source fold"),
                    "Ridge and EBM use the whole source-fold fitting set", True,
                    all(fragment in phase2c for fragment in ("fn(X[~hold], labels[~hold], X[hold])",
                        "Ridge(alpha=1e-3).fit(A[:, c], b)", "random_state=0).fit(A, b).predict(Z)")),
                    "experiments/jmlr/phase2c.py: fit_predict, ridge, ebm")
    write("Each fitting batch contains at most", cfg("kan_batch_max"))
    write("Replay uses the converted model and clips", zero, percent)
    write("We fit the KAN with five seeds", gate_seeds)
    write("The network has layer widths", *implementation(public_code, "width=[len(COLS), 3, 1]", 3, 1),
          *implementation("kan_gate/gate.py", "grid: int = 5", 5))
    steps = cfg("kan_steps")
    write("We fit the model for {n} steps with Adam", steps,
          *implementation(public_code, "lamb=0.01, lamb_entropy=2.0", .01, 2))
    write("After pruning, we refit for",
          *implementation(public_code, "steps=max(20, B.KAN_STEPS // 5), lamb=0.01", max(20, steps.value // 5), .01))


def check_repeated_numbers(audit: Audit) -> None:
    """Bind repeated captions, headers and mathematical constants to their sources."""
    four, seven = [derive(len(e.value), e, operation="feature count") for e in
                   (key(EXPANDED, "config", "features"), key(EXTRA, "config", "features"))]
    zero = Evidence(0, "zero reference")
    one = Evidence(1, "one selected object")
    write = audit.sentence
    for prefix in ("In historical four-feature", "The four-feature KAN is the same comparator",
                   "The stability analysis measures", "The veto results use", "The veto rows use",
                   "Under LOBO, the four-feature",
                   r"Table~\ref{tab:delay-control} reports"):
        write(prefix, four)
    for prefix in ("The seven-feature comparison adds", "We designed expanded-grid patience and the later controls, including"):
        write(prefix, seven)
    for prefix in ("A count measured", "The resulting operating points define",
                   "This formula illustrates"):
        write(prefix, one)
    write("At each target threshold", zero)
    normalized = key("formula_stability_real.json", "by_label", "hindsight", "fits")
    modes = key(COHORT, "config", "x5_normalizations")
    count = derive(normalized.value // len(modes.value), normalized, modes, operation="fits per normalization")
    ci = "experiments/jmlr/figures.py"
    bands = re.search(r"np\.percentile\(c, \[(\d+), \d+, (\d+)\]", (ROOT / ci).read_text(encoding="utf-8"))
    caption = re.search(r"^\\caption\{(Partial dependence .*)\}$", audit.text, re.M)
    if caption and bands:
        audit.numbers(caption.start(1), caption[1],
                      [four, four, zero, one, Evidence(5, "formula_stability_real.json#/percentiles_5_95"), zero, zero,
                       Evidence(100, "clipped stop-score scale"), count,
                       *(Evidence(int(v), ci) for v in bands.groups()), one], "partial dependence caption")
    else:
        audit.record(0, "UNMATCHED", "Missing partial-dependence caption or percentile bands")

    # These equations express identities and unit conversions; the fitted formula is checked separately.
    for pattern, numbers, source in (
        (r"^g_t=.+$", [0, 10, -8], "kan_gate/hindsight.py: remaining_gain"),
        (r"^\\qquad y_t=.+$", [100, 1, 0, 1], "kan_gate/hindsight.py: hindsight_score"),
        (r"^\s*\\max\\bigl.+$", [0], "experiments/jmlr/phase2c.py: zero savings for no feasible policy"),
    ):
        m = re.search(pattern, audit.text, re.M)
        if m:
            audit.numbers(m.start(), m[0], [Evidence(v, source) for v in numbers], "equation")
        else:
            audit.record(0, "UNMATCHED", f"Missing equation for {source}")

    for m in re.finditer(r"On LOBO own v2, the KAN veto changes the frontier areas.*?\.(?=\s)", audit.text):
        groups = key(COHORT, "benchmarks", "own_v2")
        audit.numbers(m.start(), m[0], [difference(DELAY, OWN, MEAN, KAN_VETO),
                      difference(DELAY, OWN, PREMATURE, KAN_VETO), derive(len(groups.value), groups, operation="workloads")],
                      "own v2 veto")
    for m in re.finditer(r"^(?:Panel & Four-feature KAN|Panel & Fixed delay & Four-feature KAN veto|Split & Target & Four-feature KAN"
                         r"|Panel & \\shortstack\{Expanded-grid|Panel & \\shortstack\{Source cap).+$",
                         audit.text, re.M):
        fields = ([four, seven, four] if "Panel & \\shortstack{Expanded-grid" in m[0] else
                  [four, seven, four] if "Split &" in m[0] else [four, Evidence(100 * key(RISK_CONFIG, "config", "tau").value,
                  f"{RISK_CONFIG}#/config/tau as percent")] if "Source cap" in m[0] else [four])
        audit.numbers(m.start(), m[0], fields, "comparison headings")
    for m in re.finditer(r"^(?:KAN|Ridge)(?: veto)?, (\d+) features &", audit.text, re.M):
        e = seven if m[1] == "7" else four
        audit.number(m.start(1), m[1], e, "model feature count")


def check_lcbench_dataset(audit: Audit, bibliography: str) -> None:
    # Verified metadata from the versioned DataCite record keeps the audit offline.
    doi = "10.6084/m9.figshare.11662428.v1"
    source = f"https://api.datacite.org/dois/{doi}"
    url = f"https://doi.org/{doi}"
    year = 2020
    entry = re.search(r"@misc\{zimmer2020lcbench,(.*?)^\}", bibliography, re.S | re.M)
    for field, expected in (
        ("author", "Lucas Zimmer"),
        ("title", r"{data\_2k.zip}"),
        ("howpublished", "figshare"),
        ("year", str(year)),
        ("doi", doi),
        ("url", url),
    ):
        actual = re.search(rf"^\s*{field}\s*=\s*\{{(.*)\}},?$", entry[1], re.M) if entry else None
        audit.assertion(0, f"LCBench dataset bibliography {field}", True, actual[1] == expected if actual else None,
                        source)
    citation = r"\texttt{data\_2k.zip} archive \citep{zimmer2021,zimmer2020lcbench}"
    audit.assertion(audit.sentence("We sampled {n} curves per dataset from the LCBench"),
                    "LCBench archive cites the paper and versioned dataset", True,
                    citation in audit.text, source)
    audit.sentence(
        r"The LCBench curves are derived from Zimmer's \texttt{data\_2k.zip} release (figshare, {n}, "
        rf"digital object identifier (DOI) \url{{{url}}}), distributed under the Creative Commons Attribution",
        Evidence(year, source), Evidence(4.0, f"{source} CC BY license"),
    )


def main() -> int:
    audit = Audit(PAPER.read_text(encoding="utf-8"), SUPPLEMENT.read_text(encoding="utf-8"))
    audit.assertion(0, "Descriptive frontier tables have no significance notation", True,
                    not re.search(r"(?i)\bHolm\b|\b(?:starred|significant|significance)\b|\^\{\*\}|\\sig\b", audit.text),
                    "round 11 descriptive reporting convention")

    operating = (RESULTS / OPERATING).read_text(encoding="utf-8").splitlines()
    grid_report = (RESULTS / GRID_OPERATING).read_text(encoding="utf-8").splitlines()
    check_tables(audit, operating)
    check_lcbench_table(audit)
    check_lcbench_sweep(audit)
    check_frontier_and_cohort_tables(audit)
    check_fixed_cap_grids(audit, operating, grid_report)
    check_paired_fixed_caps(audit, grid_report)
    check_common_realized_risk(audit)
    check_pd1_step_savings(audit)
    check_round22_pd1(audit)
    check_patience_menus(audit)
    check_thinning(audit)
    check_warmup(audit)
    check_gate_timing_table(audit)
    check_fixed_fraction_delta(audit)
    check_round16_replays(audit)
    check_round18_pd1(audit)
    check_dense_deadline_grid(audit)
    check_source_workload_bootstrap(audit)
    check_fixed_cap_testacc(audit)
    check_fixed_cap_weighting(audit)
    bibliography = PAPER.with_name("refs.bib").read_text(encoding="utf-8")
    check_lcbench_dataset(audit, bibliography)
    ifbo = re.search(r"@inproceedings\{rakotoarison2024,(.*?)^\}", bibliography, re.S | re.M)
    audit.assertion(0, "In-Context Freeze-Thaw bibliography title", True,
                    "title = {In-Context Freeze-Thaw {Bayesian} Optimization for Hyperparameter Optimization}" in ifbo[1]
                    if ifbo else None, "https://proceedings.mlr.press/v235/rakotoarison24a.html")
    prechelt = re.search(r"@incollection\{prechelt1998,(.*?)^\}", bibliography, re.S | re.M)
    audit.assertion(0, "Prechelt bibliography chapter editors", True,
                    r'editor = {Genevieve B. Orr and Klaus-Robert M{\"u}ller}' in prechelt[1] if prechelt else None,
                    "https://doi.org/10.1007/3-540-49430-8_3")
    domhan = re.search(r"@inproceedings\{domhan2015,.*?pages\s*=\s*\{(\d+--\d+)\}", bibliography, re.S)
    audit.assertion(0, "Domhan bibliography page range", True, domhan[1] == "3460--3467" if domhan else None,
                    "https://ijcai.org/proceedings/2015/bibtex/487")
    budgeted = re.search(r"@inproceedings\{li2020budgeted,(.*?)^\}", bibliography, re.S | re.M)
    for field, expected in (
        ("author", "Mengtian Li and Ersin Yumer and Deva Ramanan"),
        ("title", "Budgeted Training: Rethinking Deep Neural Network Training Under Resource Constraints"),
        ("booktitle", "International Conference on Learning Representations"),
        ("year", "2020"),
        ("url", "https://openreview.net/forum?id=HyxLRTVKPH"),
    ):
        actual = re.search(rf"^\s*{field}\s*=\s*\{{([^}}]+)\}}", budgeted[1], re.M) if budgeted else None
        audit.assertion(0, f"Budgeted Training bibliography {field}", True,
                        actual[1] == expected if actual else None,
                        "https://iclr.cc/virtual_2020/poster_HyxLRTVKPH.html")
    gradstop = re.search(r"@inproceedings\{jamshidi2025gradstop,(.*?)^\}", bibliography, re.S | re.M)
    for field, expected in (("volume", "413"), ("pages", "2057--2064")):
        actual = re.search(rf"^\s*{field}\s*=\s*\{{([^}}]+)\}}", gradstop[1], re.M) if gradstop else None
        audit.assertion(0, f"GRADSTOP bibliography {field}", True,
                        actual[1] == expected if actual else None,
                        "https://researchr.org/publication/JamshidiSHLBP25/bibtex")
    editors = (
        r"In{\^e}s Lynce and Nello Murano and Mauro Vallati and Serena Villata and "
        "Federico Chesani and Michela Milano and Andrea Omicini and Mehdi Dastani"
    )
    audit.assertion(0, "GRADSTOP proceedings editors", True, f"editor    = {{{editors}}}" in gradstop[1]
                    if gradstop else None, "https://www.iospress.com/catalog/books/ecai-2025")
    check_prose(audit, operating)
    check_calibration_protocol(audit)
    check_protocol_numbers(audit)
    check_secondary_results(audit)
    check_repeated_numbers(audit)
    for heading in (r"\begin{abstract}", r"\subsection{Patience savings and realized risk at fixed source caps}",
                    r"\section{Resource savings and clustering sensitivity}",
                    r"\section{Fixed-cap sensitivity analyses}",
                    r"\subsection{Standalone comparisons on the primary risks}",
                    r"\subsection{Vetoes, fixed delay, and sensitivity}"):
        audit.assertion(0, f"Audited section {heading}", True, audit.text.count(heading) == 1, "manuscript sections")
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", audit.text, re.S)
    abstract_words = len(abstract[1].split()) if abstract else None
    audit.assertion(abstract.start() if abstract else 0, "Abstract names all three patience policies", True,
                    all(name in abstract[1].lower() for name in ("matched-count", "fraction-only", "expanded-grid"))
                    and "both grids" not in abstract[1].lower() if abstract else None, "Round 26 abstract requirements")
    audit.assertion(abstract.start() if abstract else 0, f"Abstract word limit ({abstract_words}/250)", True,
                    abstract_words <= 250 if abstract_words is not None else None, "whitespace-delimited words")
    for document in re.finditer(r"\\begin\{document\}(.*?)\\end\{document\}", audit.text, re.DOTALL):
        audit.remaining(document.start(1), document[1])
    return audit.report()


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
