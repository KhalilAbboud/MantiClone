"""Evidence selection: what the answer step reads = retrieved top-k + what they link to + figures on the same page."""
from __future__ import annotations

import re
from dataclasses import dataclass

import psycopg

from .search import DEFAULT_GROUPS

_TABLE_ROW = re.compile(r"(p\d+-tab\d+)-r\d+$")  # rows named by position, e.g. p6-tab1-r4
COLS = "element_id, document_id, revision, page, modality, text, meta, image_path, links"


@dataclass
class Evidence:
    element_id: str
    document_id: str
    revision: str
    page: int
    modality: str
    text: str  # the manual's own words: the only thing a citation may quote
    description: str | None  # machine-generated figure description, an observation and not a quote
    image_path: str | None
    links: list[str]
    why: str
    header: list[str] | None = None  # column names of the table a row comes from
    heading: str | None = None  # section the element sits in
    ocr_text: str | None = None  # text read on a figure by OCR: a machine reading, not a quote
    retrieval_facets: tuple[int, ...] = ()  # targeted-query matches, not semantic coverage


def _evidence(row, why: str) -> Evidence:
    eid, doc, rev, page, modality, text, meta, image_path, links = row
    return Evidence(eid, doc, rev, page, modality, text, meta.get("vlm_description"), image_path, links, why,
                    meta.get("header"), meta.get("heading"), meta.get("ocr_text") or None)


def select_evidence(conn: psycopg.Connection, ranked: list, k: int = 5, max_items: int = 8,
                    max_figures: int = 2, table_extra: int = 4, max_table_rows: int = 6, groups=DEFAULT_GROUPS, *,
                    document_ids=None) -> list[Evidence]:
    """Retrieved elements always come first; expansions fill the remaining budget in a fixed order.
    `ranked` holds (document_id, element_id) keys; a bare element id is still accepted (first match)."""
    top = ranked[:k]
    ids = [x[1] if isinstance(x, tuple) else x for x in top]
    scope = "" if document_ids is None else " AND document_id = ANY(%s)"
    args = () if document_ids is None else (list(document_ids),)
    found = conn.execute(f"SELECT {COLS} FROM elements WHERE element_id = ANY(%s) AND acl_groups && %s"
                         + scope + " ORDER BY id", (ids, groups, *args)).fetchall()
    by_key = {(r[1], r[0]): r for r in found}
    by_id: dict[str, tuple] = {}
    for r in found:
        by_id.setdefault(r[0], r)
    chosen: dict[tuple[str, str], Evidence] = {}
    for rank, x in enumerate(top, 1):
        row = by_key.get(x) if isinstance(x, tuple) else by_id.get(x)
        if row:
            chosen.setdefault((row[1], row[0]), _evidence(row, f"retrieved #{rank}"))
    retrieved = list(chosen.values())

    def room(modality: str) -> bool:
        figures = sum(e.modality == "figure" for e in chosen.values())
        return len(chosen) < max_items and (modality != "figure" or figures < max_figures)

    def add(row, why: str):
        if row and (row[1], row[0]) not in chosen and room(row[4]):
            chosen[(row[1], row[0])] = _evidence(row, why)

    for src in retrieved:  # 1) elements the retrieved ones point to (AL-01 -> FIG-02, DIAG-FC-01 ...)
        for link in src.links:
            where = "document_id=%s AND revision=%s AND acl_groups && %s"
            args = (src.document_id, src.revision, groups)
            row = conn.execute(f"SELECT {COLS} FROM elements WHERE {where} AND element_id=%s", (*args, link)).fetchone()
            if not row:  # a procedure id has no element of its own: use the text chunk that names it
                row = conn.execute(f"SELECT {COLS} FROM elements WHERE {where} AND modality='text' "
                                   "AND position(%s in text) > 0 ORDER BY page, id LIMIT 1", (*args, link)).fetchone()
            add(row, f"linked from {src.element_id} ({link})")

    for src in retrieved:  # 2) figures illustrate the text around them
        for row in conn.execute(
                f"SELECT {COLS} FROM elements WHERE document_id=%s AND revision=%s AND page=%s "
                "AND modality='figure' AND acl_groups && %s ORDER BY id",
                (src.document_id, src.revision, src.page, groups)).fetchall():
            add(row, f"figure on page {src.page} (same page as {src.element_id})")

    # 3) whole-table questions ("which operations are forbidden?") need the other rows of a retrieved row's table.
    #    Small tables only (an index/listing of 10+ rows would flood the prompt), each table once, in rank order,
    #    lowest priority and with its own extra room, so it never displaces links or figures.
    seen: set[tuple[str, str, str]] = set()
    for src in retrieved:
        m = _TABLE_ROW.match(src.element_id)
        key = (src.document_id, src.revision, m.group(1) if m else "")
        if not (m and src.modality == "table_row") or key in seen:
            continue
        seen.add(key)
        rows = conn.execute(
            f"SELECT {COLS} FROM elements WHERE document_id=%s AND revision=%s AND acl_groups && %s "
            "AND modality='table_row' AND element_id LIKE %s ORDER BY id",
            (src.document_id, src.revision, groups, m.group(1) + "-r%")).fetchall()
        if len(rows) > max_table_rows:
            continue
        for row in rows:
            if (row[1], row[0]) not in chosen and len(chosen) < max_items + table_extra:
                chosen[(row[1], row[0])] = _evidence(row, f"row of the same table as {src.element_id}")
    return list(chosen.values())
