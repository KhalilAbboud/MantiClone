"""Deterministic v4 structure checks and narrow explicit-capacity consistency check."""
import re

from .claim_review import source_key
from .capacity_checks import capacity_errors

_TABLE_REQUEST = re.compile(r"\b(?:in|as|make|create|provide|using|use)\s+(?:a\s+)?(?:markdown\s+)?table\b|\b(?:sous forme de|dans un|en|fais un|faire un)\s+tableau\b", re.I)
# Recognize the inline citation convention emitted by the model, including its
# bare bracketed element IDs. Do not confuse normal Markdown prose with citations.
_INLINE = re.compile(r"【([^】\n]+)】|\[((?:[\w.-]+/)?(?:p\d+-(?:s\d+|tab\d+-r\d+)|FIG-\d+|AL-\d+|INC-\d+))\]", re.I)
_SEPARATOR = re.compile(r"^:?-{3,}:?$")


def _cells(line):
    # Ignore escaped pipes and pipes inside inline code spans.
    line = line.strip()
    line = re.sub(r"`+[^`]*`+", "CODE", line)
    line = re.sub(r"\\\|", "PIPE", line)
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def table_errors(question, answer):
    # Fenced code is not a rendered table. Validate each actual table block.
    lines = answer.splitlines()
    fenced = False
    rows = []
    blocks = []
    for line in lines + [""]:
        if re.match(r"^\s*(?:```|~~~)", line):
            fenced = not fenced
            line = ""
        if not fenced and "|" in line and (len(_cells(line)) >= 2 or (rows and line.strip().startswith("|"))):
            rows.append(line)
        elif rows:
            blocks.append(rows)
            rows = []
    valid = 0
    errors = []
    for block in blocks:
        is_table = len(block) >= 2 and (all(_SEPARATOR.fullmatch(c) for c in _cells(block[1])) or
                                         any(line.strip().startswith("|") for line in block))
        if not is_table:
            continue
        cells = [_cells(line) for line in block]
        width = len(cells[0])
        if len(cells) < 3 or not all(_SEPARATOR.fullmatch(c) for c in cells[1]) or any(len(row) != width for row in cells):
            errors.append("Malformed Markdown table: use one header, matching separator, and equal columns on every row.")
        else:
            valid += 1
    if _TABLE_REQUEST.search(question) and not valid:
        errors.append("The requested Markdown table is missing or invalid.")
    return errors


def output_errors(question, draft, shown, max_citations=4):
    errors = table_errors(question, draft.answer) + capacity_errors(question, draft.answer, shown)
    keys = [source_key(c) for c in draft.citations]
    if len(keys) != len(set(keys)):
        errors.append("Duplicate structured citations.")
    if len(keys) > max_citations:
        errors.append(f"Use at most {max_citations} structured citations; do not omit needed support.")
    for match in _INLINE.finditer(draft.answer):
        marker = (match.group(1) or match.group(2)).strip()
        if "/" in marker:
            ok = marker in keys
        else:
            # Ambiguous across manuals even if only one was structured-cited.
            hits = [source_key(e) for e in shown if e.element_id == marker]
            ok = len(hits) == 1 and hits[0] in keys
        if not ok:
            errors.append("Inline citation is missing from structured citations or ambiguous; use structured citations only.")
    return list(dict.fromkeys(errors))
