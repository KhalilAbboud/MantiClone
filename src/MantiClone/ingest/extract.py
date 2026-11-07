"""PDF -> elements: section chunks, table rows, figures bound to their FIG caption."""
from __future__ import annotations

import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

ID_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]{2,})*-\d{2,3}\b")  # AL-01, FIG-02, DIAG-FC-01, INC-104
ROW_ID_RE = re.compile(r"^(AL-\d{2}|INC-\d{3})$")  # table rows that get a meaningful element_id
CAPTION_RE = re.compile(r"^(FIG-\d{2}) :")
FOOTER_RE = re.compile(r"\|.*\bPage \d+\s*$")
EVAL_TABLE_HEADER = "sourceattendue"  # the Q01-Q12 table is the eval set: never index it


@dataclass
class Element:
    element_id: str
    page: int
    modality: str  # text | table_row | figure
    text: str
    figure_id: str | None = None
    image_path: str | None = None
    links: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


def clean(s: str) -> str:
    return " ".join(s.split())


def find_links(text: str, own_ids: set[str]) -> list[str]:
    return sorted(set(ID_RE.findall(text)) - own_ids)


def doc_info(doc: pymupdf.Document) -> tuple[str, str]:
    first = doc[0].get_text()
    doc_id = re.search(r"\b[A-Z]{2,}-[A-Z]{2,}-\d{3}\b", first)
    rev = re.search(r"Revision\s+(\d+\.\d+)", first)
    if not (doc_id and rev):
        raise ValueError("document_id / revision not found on page 1")
    return doc_id.group(0), rev.group(1)


def text_blocks(page: pymupdf.Page, table_boxes: list[pymupdf.Rect]):
    """Text blocks in reading order as (rect, text, is_heading); tables excluded."""
    blocks = [b for b in page.get_text("dict", sort=True)["blocks"] if b["type"] == 0]
    sizes = [s["size"] for b in blocks for l in b["lines"] for s in l["spans"] for _ in s["text"]]
    body = statistics.median(sizes) if sizes else 10
    out = []
    for b in blocks:
        rect = pymupdf.Rect(b["bbox"])
        if rect.get_area() and any((rect & t).get_area() > 0.5 * rect.get_area() for t in table_boxes):
            continue
        spans = [s for l in b["lines"] for s in l["spans"] if s["text"].strip()]
        text = clean(" ".join(s["text"] for l in b["lines"] for s in l["spans"]))
        if not spans or not text:
            continue
        bold = all(s["flags"] & 16 or "Bold" in s["font"] for s in spans)
        big = max(s["size"] for s in spans) >= 1.15 * body
        out.append((rect, text, len(text) <= 90 and (bold or big) and not text.endswith(".")))
    return out


def extract_pdf(path: str | Path, fig_dir: str | Path = "data/processed/figures"):
    doc = pymupdf.open(path)
    document_id, revision = doc_info(doc)
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    elements: list[Element] = []

    for page in doc:
        p = page.number + 1
        tables = page.find_tables().tables
        boxes = [pymupdf.Rect(t.bbox) for t in tables]
        blocks = [b for b in text_blocks(page, boxes) if not FOOTER_RE.search(b[1])]
        heads = [(r, t) for r, t, h in blocks if h]

        # --- table rows (cell text re-read by clip so spaces are kept)
        for ti, tab in enumerate(tables, 1):
            rows = [[clean(page.get_text("text", clip=pymupdf.Rect(c))) if c else "" for c in r.cells]
                    for r in tab.rows]
            if not rows or EVAL_TABLE_HEADER in "".join(rows[0]).lower().replace(" ", ""):
                continue
            for ri, row in enumerate(rows[1:], 1):
                text = " | ".join(c for c in row if c)
                if not text:
                    continue
                eid = row[0] if ROW_ID_RE.match(row[0]) else f"p{p}-tab{ti}-r{ri}"
                above = [h for h in heads if h[0].y1 <= tab.bbox[1] + 2]
                heading = max(above, key=lambda h: h[0].y1)[1] if above else None
                elements.append(Element(eid, p, "table_row", text,
                                        links=find_links(text, {eid, document_id}),
                                        meta={"header": rows[0], "table": ti, "heading": heading}))

        # --- captions, text chunks
        captions, chunks = [], []
        for rect, text, heading in blocks:
            cap = captions[-1] if captions else None
            if m := CAPTION_RE.match(text):
                captions.append([m.group(1), rect, text])
            elif (cap and not heading and -2 <= rect.y0 - cap[1].y1 <= 6
                  and abs(rect.x0 - cap[1].x0) < 5):  # wrapped caption line
                cap[1] = cap[1] | rect
                cap[2] += " " + text
            elif heading and chunks and len(chunks[-1]) == 1 and chunks[-1][0][1]:
                chunks[-1].append((text, True))  # consecutive headings stay together
            elif heading or not chunks:
                chunks.append([(text, heading)])
            else:
                chunks[-1].append((text, heading))
        for n, parts in enumerate(chunks, 1):
            text = "\n".join(t for t, _ in parts)
            if len(text) < 20 or all(h for _, h in parts):  # near-empty page, or heading with no body
                continue
            eid = f"p{p}-s{n}"
            head = parts[0][0] if parts[0][1] else None
            elements.append(Element(eid, p, "text", text, links=find_links(text, {eid, document_id}),
                                    meta={"heading": head}))

        # --- figures: an image counts only if a FIG caption sits right below it
        for img in page.get_images(full=True):
            for r in page.get_image_rects(img[0]):
                below = [(c[1].y0 - r.y1, c) for c in captions if 0 <= c[1].y0 - r.y1 + 5 and c[1].y0 - r.y1 <= 40]
                if not below:
                    continue
                _, (fig_id, _, cap) = min(below, key=lambda x: x[0])
                info = doc.extract_image(img[0])
                out = fig_dir / f"{fig_id}.{info['ext']}"
                out.write_bytes(info["image"])
                elements.append(Element(fig_id, p, "figure", cap, figure_id=fig_id, image_path=str(out),
                                        links=find_links(cap, {fig_id, document_id}),
                                        meta={"width": info["width"], "height": info["height"]}))
    ids = [e.element_id for e in elements]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"duplicate element_id: {sorted(dup)}")
    return document_id, revision, elements


if __name__ == "__main__":
    doc_id, rev, els = extract_pdf(sys.argv[1])
    print(f"document_id={doc_id} revision={rev} elements={len(els)}")
    for e in els:
        print(f"p{e.page} {e.modality:<9} {e.element_id:<12} links={e.links} | {e.text[:70]!r}")
    for kind in ("text", "table_row", "figure"):
        print(kind, sum(e.modality == kind for e in els))