"""PDF -> elements: section chunks, table rows, figures bound to their FIG caption."""
from __future__ import annotations

import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import pymupdf

from .translation_profiles import translated_region, translation_bands

ID_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]{2,})*-\d{2,3}\b")  # AL-01, FIG-02, DIAG-FC-01, INC-104
ROW_ID_RE = re.compile(r"^(AL-\d{2}|INC-\d{3})$")  # table rows that get a meaningful element_id
CAPTION_RE = re.compile(r"^(?:(FIG-\d{2}) :|FIGURE\s+(\d+)\b)")  # "FIG-02 : ..." (SAN manual) or "FIGURE 2 Front view"
FIGURE_REF_RE = re.compile(r"\bFIGURE\s+(\d+)\b", re.I)  # "see FIGURE 3" links to FIG-03
DOTS_RE = re.compile(r"\.{5,}")  # table-of-contents leaders
PUBLICATION_RE = re.compile(r"\b\d{2}-\d{7}-\d{2}\b")  # e.g. 53-1005193-04
MIN_IMAGE_PX, MIN_IMAGE_PT = 60, 40  # smaller pictures are icons, not figures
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


def caption_id(m: re.Match) -> str:
    return m.group(1) or f"FIG-{int(m.group(2)):02d}"


def find_links(text: str, own_ids: set[str]) -> list[str]:
    refs = {f"FIG-{int(n):02d}" for n in FIGURE_REF_RE.findall(text)}
    return sorted((set(ID_RE.findall(text)) | refs) - own_ids)


def doc_info(doc: pymupdf.Document, fallback_name: str | None = None) -> tuple[str, str]:
    """(document_id, revision): "SAN-MAN-001" + "Revision 1.1" on page 1, else (when a file name is given) the file name
    and the publication number printed on the first pages, else revision "1"."""
    first = doc[0].get_text()
    doc_id = re.search(r"\b[A-Z]{2,}-[A-Z]{2,}-\d{3}\b", first)
    rev = re.search(r"Revision\s+(\d+\.\d+)", first)
    if doc_id and rev:
        return doc_id.group(0), rev.group(1)
    if fallback_name is None:
        raise ValueError("document_id / revision not found on page 1")
    pub = PUBLICATION_RE.search(" ".join(doc[i].get_text() for i in range(min(3, len(doc)))))
    return re.sub(r"[^A-Za-z0-9]+", "-", fallback_name).strip("-").upper(), pub.group(0) if pub else "1"


def fold(text: str) -> str:
    return re.sub(r"\d+", "#", clean(text).lower())


def repeated_lines(doc: pymupdf.Document) -> set[str]:
    """Running headers and footers: a line (digits folded) among the first or last two of at least half of the pages."""
    if len(doc) < 4:
        return set()
    counts: Counter = Counter()
    for page in doc:
        lines = [fold(x) for x in page.get_text().splitlines() if x.strip()]
        counts.update(set(lines[:2] + lines[-2:]))
    return {k for k, v in counts.items() if k and v >= max(3, len(doc) / 2)}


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



def footer_signature(rect: pymupdf.Rect, text: str, page_rect: pymupdf.Rect) -> tuple[str, ...] | None:
    """Match complete bottom-margin blocks, folding digits and ignoring mirrored page-number order."""
    if rect.y0 < page_rect.y0 + 0.9 * page_rect.height:
        return None
    return tuple(sorted(fold(text).split())) or None


def repeated_footer_blocks(doc: pymupdf.Document) -> set[tuple[str, ...]]:
    """A footer can be three separate lines merged into one block by PyMuPDF. The last two raw lines
    miss its title, and alternating left/right page numbers change the block's word order. Count each
    complete margin-block signature once per page; do not apply these signatures to body text."""
    if len(doc) < 4:
        return set()
    counts: Counter = Counter()
    for page in doc:
        keys = {footer_signature(rect, text, page.rect) for rect, text, _ in text_blocks(page, [])}
        counts.update(key for key in keys if key is not None)
    return {key for key, count in counts.items() if count >= max(3, len(doc) / 2)}

def extract_pdf(path: str | Path, fig_dir: str | Path = "data/processed/figures"):
    doc = pymupdf.open(path)
    document_id, revision = doc_info(doc, Path(path).stem)
    # a block made only of words that run in the headers/footers ("53-1005193-04 7" next to the page number) is one too
    running = {w for line in repeated_lines(doc) for w in line.split()}
    footer_blocks = repeated_footer_blocks(doc)
    translations = translation_bands(path)
    # Figure IDs are local to a document, not globally unique. Keep old images
    # intact even if a different PDF uses the same document ID and revision.
    digest = sha256(Path(path).read_bytes()).hexdigest()
    fig_dir = Path(fig_dir) / f"doc-{document_id}" / f"rev-{revision}" / digest
    fig_dir.mkdir(parents=True, exist_ok=True)
    elements: list[Element] = []

    for page in doc:
        p = page.number + 1
        bands = translations.get(p, ())
        tables = page.find_tables().tables
        boxes = [pymupdf.Rect(t.bbox) for t in tables]
        blocks = [b for b in text_blocks(page, boxes)
                  if not (translated_region(b[0], bands) or FOOTER_RE.search(b[1]) or DOTS_RE.search(b[1])
                          or footer_signature(b[0], b[1], page.rect) in footer_blocks
                          or all(w in running for w in fold(b[1]).split()))]
        heads = [(r, t) for r, t, h in blocks if h]

        # --- table rows (cell text re-read by clip so spaces are kept)
        for ti, tab in enumerate(tables, 1):
            if translated_region(tab.bbox, bands):
                continue
            rows = [[clean(page.get_text("text", clip=pymupdf.Rect(c))) if c else "" for c in r.cells]
                    for r in tab.rows]
            if not rows or EVAL_TABLE_HEADER in "".join(rows[0]).lower().replace(" ", ""):
                continue
            for ri, row in enumerate(rows[1:], 1):
                if translated_region(tab.rows[ri].bbox, bands):
                    continue
                text = " | ".join(c for c in row if c)
                if not text:
                    continue
                eid = row[0] if ROW_ID_RE.match(row[0]) else f"p{p}-tab{ti}-r{ri}"
                above = [h for h in heads if h[0].y1 <= tab.bbox[1] + 2]
                heading = max(above, key=lambda h: h[0].y1)[1] if above else None
                elements.append(Element(eid, p, "table_row", text,
                                        links=find_links(text, {eid, document_id}),
                                        meta={"header": [c for c in rows[0] if c], "table": ti, "heading": heading}))

        # --- captions, text chunks
        captions, chunks = [], []
        for rect, text, heading in blocks:
            cap = captions[-1] if captions else None
            if m := CAPTION_RE.match(text):
                captions.append([caption_id(m), rect, text])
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
            # A list item can look like a heading (especially on a sparse continuation page).
            # Removing the footer must not make a real packing list disappear as a heading-only chunk.
            list_item = any(t.startswith(("\u2022 ", "\u2013 ", "\u2014 ", "- ")) for t, _ in parts)
            if len(text) < 20 or (all(h for _, h in parts) and not list_item):
                continue
            eid = f"p{p}-s{n}"
            head = parts[0][0] if parts[0][1] else None
            elements.append(Element(eid, p, "text", text, links=find_links(text, {eid, document_id}),
                                    meta={"heading": head}))

        # --- figures: an image counts only if a figure caption sits within 40 pt above or below it; of several
        # pictures under one caption the largest is kept; small ones are icons
        best: dict[str, tuple[int, str, dict, pymupdf.Rect, bool]] = {}
        for img in page.get_images(full=True):
            info = None
            for r in page.get_image_rects(img[0]):
                if r.width < MIN_IMAGE_PT or r.height < MIN_IMAGE_PT:
                    continue
                near = []
                for c in captions:
                    below, above = c[1].y0 - r.y1, r.y0 - c[1].y1
                    gap = below if -5 <= below <= 40 else above if -5 <= above <= 40 else None
                    if gap is not None:
                        near.append((abs(gap), c))
                if not near:
                    continue
                _, (fig_id, _, cap) = min(near, key=lambda x: x[0])
                info = info or doc.extract_image(img[0])
                px = info["width"] * info["height"]
                if min(info["width"], info["height"]) >= MIN_IMAGE_PX and (fig_id not in best or px > best[fig_id][0]):
                    best[fig_id] = (px, cap, info, pymupdf.Rect(r), bool(img[1]))
        taken = {e.element_id for e in elements}
        for fig_id, (_, cap, info, rect, masked) in best.items():
            uid, k = fig_id, 1
            while uid in taken:  # the same number again later in the document
                uid, k = f"{fig_id}{chr(97 + k)}", k + 1
            taken.add(uid)
            if masked:
                # The raw XObject omits its soft mask and may have a black background.
                # Render the displayed region on the PDF's white page instead. A new
                # directory protects paths already referenced by an older index.
                rendered = fig_dir / "render-v2"
                rendered.mkdir(exist_ok=True)
                out = rendered / f"{uid}.png"
                pix = page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=rect,
                                      colorspace=pymupdf.csRGB, alpha=False)
                pix.save(out)
                width, height = pix.width, pix.height
            else:
                out = fig_dir / f"{uid}.{info['ext']}"
                out.write_bytes(info["image"])
                width, height = info["width"], info["height"]
            elements.append(Element(uid, p, "figure", cap, figure_id=uid, image_path=str(out),
                                    links=find_links(cap, {uid, document_id}),
                                    meta={"width": width, "height": height}))
        # a caption with no usable picture (a vector drawing, an icon only) is still text worth finding
        for n, (fig_id, _, cap) in enumerate(captions, 1):
            if fig_id not in best:
                eid = f"p{p}-c{n}"
                elements.append(Element(eid, p, "text", cap, links=find_links(cap, {eid, document_id}),
                                        meta={"heading": None, "caption_without_picture": fig_id}))
    ids = [e.element_id for e in elements]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"duplicate element_id: {sorted(dup)}")
    return document_id, revision, elements


def summary(document_id: str, revision: str, elements: list[Element]) -> str:
    """One screen: what was extracted and how big the chunks are (the embedder reads about 2000 characters)."""
    lens = sorted(len(e.text) for e in elements if e.modality == "text") or [0]
    kinds = Counter(e.modality for e in elements)
    pick = lambda kind, n: [e for e in elements if e.modality == kind][:: max(1, kinds[kind] // n)][:n]
    out = [f"document_id={document_id} revision={revision} elements={len(elements)} " + " ".join(f"{k}={v}" for k, v in kinds.items()),
           f"text chunk length: median {lens[len(lens) // 2]}, p90 {lens[int(len(lens) * 0.9)]}, max {lens[-1]}, "
           f"over 1500 chars: {sum(x > 1500 for x in lens)}",
           "figures: " + ", ".join(f"{e.element_id}(p{e.page})" for e in elements if e.modality == "figure")]
    for kind in ("text", "table_row"):
        out += [f"  {kind} p{e.page} {e.element_id}: {e.text[:90]!r}" for e in pick(kind, 6)]
    return "\n".join(out)


if __name__ == "__main__":
    doc_id, rev, els = extract_pdf(sys.argv[1])
    if "--all" in sys.argv:
        for e in els:
            print(f"p{e.page} {e.modality:<9} {e.element_id:<12} links={e.links} | {e.text[:70]!r}")
    print(summary(doc_id, rev, els))
