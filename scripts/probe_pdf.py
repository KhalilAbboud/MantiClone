"""What is in this PDF? One screen of facts to decide how to ingest it (text or scanned, language, figures, tables,
captions, repeated headers/footers). Usage: uv run python scripts/probe_pdf.py data/raw/manual.pdf"""
import re
import sys
from collections import Counter

import pymupdf

CAPTION = re.compile(r"^\s*(Figure|Fig\.|Table|Tableau|Schéma|图|表)\s*[\dA-Za-z][\dA-Za-z.\-]*", re.I)
CJK = re.compile(r"[\u4e00-\u9fff]")
EN = {"the", "and", "of", "to", "is", "for", "with", "this", "that", "must", "from"}
FR = {"le", "la", "les", "des", "et", "est", "pour", "avec", "une", "dans", "sur", "du"}


def _norm(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


def probe(path: str) -> dict:
    doc = pymupdf.open(path)
    texts = [p.get_text() for p in doc]
    n = len(doc)
    edge = Counter()
    for t in texts:
        lines = [_norm(x) for x in t.splitlines() if x.strip()]
        edge.update(set(lines[:2] + lines[-2:]))
    words = re.findall(r"[a-zA-Zàâçéèêëîïôûùüÿœ]+", " ".join(texts).lower())
    cjk, letters = len(CJK.findall(" ".join(texts))), max(len(words), 1)
    en, fr = sum(w in EN for w in words), sum(w in FR for w in words)
    language = "zh" if cjk > 0.2 * max(sum(len(t) for t in texts), 1) else "fr" if fr > en else "en" if en else "unknown"
    captions = [line.strip()[:70] for t in texts for line in t.splitlines() if CAPTION.match(line)]
    sizes = Counter(round(s["size"]) for p in doc for b in p.get_text("dict")["blocks"] if b["type"] == 0
                    for l in b["lines"] for s in l["spans"] for _ in s["text"])
    body = sizes.most_common(1)[0][0] if sizes else 0
    return {
        "pages": n, "language": language, "chars": sum(len(t) for t in texts),
        "scanned_pages": [i + 1 for i, t in enumerate(texts) if len(t.strip()) < 50 and doc[i].get_images()],
        "empty_pages": [i + 1 for i, t in enumerate(texts) if len(t.strip()) < 50 and not doc[i].get_images()],
        "images": sum(len(p.get_images(full=True)) for p in doc),
        "pages_with_vector_art": sum(len(p.get_drawings()) > 30 for p in doc),
        "tables": sum(len(p.find_tables().tables) for p in doc),
        "repeated_edges": [(k, v) for k, v in edge.most_common(8) if v >= max(2, n // 2) and k],
        "captions": len(captions), "caption_examples": captions[:6], "body_font_size": body,
        "sample": " ".join(texts[min(4, n - 1)].split())[:400] if n else "",
    }


def show(r: dict) -> str:
    out = [f"pages {r['pages']} | language {r['language']} | characters {r['chars']} | body font {r['body_font_size']} pt",
           f"scanned pages (image, no text): {r['scanned_pages'] or 'none'} | empty pages: {r['empty_pages'] or 'none'}",
           f"images {r['images']} | pages with vector drawings {r['pages_with_vector_art']} | tables found {r['tables']}",
           f"captions {r['captions']}: " + " || ".join(r["caption_examples"]),
           "repeated header/footer lines: " + (" || ".join(f"{k!r} x{v}" for k, v in r["repeated_edges"]) or "none"),
           "sample (page 5): " + r["sample"]]
    return "\n".join(out)


if __name__ == "__main__":
    print(show(probe(sys.argv[1])))
