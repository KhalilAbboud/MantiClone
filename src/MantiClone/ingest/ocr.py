"""Read the text printed on each figure with Tesseract and index it next to the VLM description (dense + full text).

Like the description, it is a machine reading: it lives in elements.meta, never in elements.text, so a citation
still quotes the manual's own caption. Run alone: uv run python -m MantiClone.ingest.ocr
"""
from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from pathlib import Path

from dotenv import load_dotenv
from psycopg.types.json import Jsonb

from .extract import Element
from .load import connect, default_embedder, embedding_input

CACHE_DIR = Path("data/processed/ocr")
DEFAULT_LANG = "fra+eng"
MAX_CHARS = 1500
MAX_SIDE = 1200  # px: a phone photo is shrunk before the passes (two of them double it)
CLEAN_VERSION = 2  # part of the cache key: changing how text is cleaned re-reads the figures
_DISK_ID = re.compile(r"\bB[0O][0-9OSGZI]\b")  # disk labels B01..B09 as Tesseract garbles them: BO3, BOS, BOG
_CONFUSED = str.maketrans("OSGZI", "05621")


def fix_disk_ids(text: str) -> str:
    """BO3 -> B03, BOS -> B05, BOG -> B06: the O/S/G Tesseract reads for 0/5/6 in disk labels. Narrow on purpose (a B,
    a zero or an O, one more character, nothing around it), so words like BIOS or BOSS are left alone."""
    return _DISK_ID.sub(lambda m: m.group(0).translate(_CONFUSED), text)


def clean(text: str) -> str:
    """Whitespace squeezed, lines with fewer than 2 letters or digits dropped (OCR noise on lines and arrows)."""
    lines = (re.sub(r"\s+", " ", line).strip() for line in text.splitlines())
    return fix_disk_ids("\n".join(line for line in lines if sum(c.isalnum() for c in line) >= 2)[:MAX_CHARS])


PASSES = ((6, 1), (6, 2), (11, 2))  # (page segmentation mode, upscale): see tesseract_ocr


def _fold(line: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", line.casefold()) if unicodedata.category(c) != "Mn")


def merge(texts: list[str]) -> str:
    """Union of the lines of several readings, in order of first appearance, duplicates (accents/case aside) dropped."""
    seen, out = set(), []
    for text in texts:
        for line in text.splitlines():
            key = _fold(line)
            if key not in seen:
                seen.add(key)
                out.append(line)
    return "\n".join(out)


def tesseract_ocr(lang: str = DEFAULT_LANG, passes=PASSES):
    """Returns (ocr_fn, engine_tag). Raises RuntimeError when Tesseract or one of the languages is missing.
    One reading is not enough on a diagram: mode 6 (a block of text) reads labels inside boxes, mode 11 (sparse text)
    reads labels floating between them, and upscaling helps small labels but can hurt large ones. So the lines of
    several readings are merged: this feeds a search index, where a missed label costs more than a duplicate."""
    import pytesseract
    from PIL import Image

    try:
        version = str(pytesseract.get_tesseract_version())
    except pytesseract.TesseractNotFoundError as e:
        raise RuntimeError("Tesseract is not installed or not on PATH") from e
    missing = [x for x in lang.split("+") if x not in pytesseract.get_languages(config="")]
    if missing:
        raise RuntimeError(f"Tesseract language data missing: {', '.join(missing)} (tesseract --list-langs)")

    def ocr(image: bytes) -> str:
        base = Image.open(io.BytesIO(image)).convert("L")
        base.thumbnail((MAX_SIDE, MAX_SIDE))
        readings = []
        for psm, scale in passes:
            img = base if scale == 1 else base.resize((base.width * scale, base.height * scale), Image.LANCZOS)
            readings.append(clean(pytesseract.image_to_string(img, lang=lang, config=f"--psm {psm}")))
        return merge(readings)

    return ocr, f"tesseract{version}-{lang}-" + "-".join(f"p{p}x{s}" for p, s in passes)


def run(conn, ocr_fn, embed=None, engine: str = "ocr", cache_dir=CACHE_DIR, commit: bool = False, *, document_id: str | None = None) -> dict:
    """Returns counts: read (OCR ran), cached (cache file reused), skipped (already up to date), empty (no text found)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    counts = {"read": 0, "cached": 0, "skipped": 0, "empty": 0}
    engine_tag = re.sub(r"\W+", "_", engine)
    scope = "" if document_id is None else " AND document_id=%s"
    args = () if document_id is None else (document_id,)
    rows = conn.execute("SELECT id, element_id, page, text, image_path, meta FROM elements "
                        "WHERE modality='figure'" + scope + " ORDER BY id", args).fetchall()
    for pk, eid, page, text, image_path, meta in rows:
        image = Path(image_path).read_bytes()
        key = f"{hashlib.sha256(image).hexdigest()[:16]}.{engine_tag}.c{CLEAN_VERSION}"
        if meta.get("ocr_key") == key:
            counts["skipped"] += 1
            continue
        cache = cache_dir / f"{key}.txt"
        if cache.exists():
            found, source = cache.read_text(encoding="utf-8"), "cached"
        else:
            found, source = clean(ocr_fn(image)), "read"
            cache.write_text(found, encoding="utf-8")  # saved before the DB update; an empty file means "nothing found"
        counts[source] += 1
        counts["empty"] += not found
        meta = {**meta, "ocr_text": found, "ocr_key": key, "ocr_generated": True}
        embed = embed or default_embedder()
        vec = embed([embedding_input(Element(eid, page, "figure", text, meta=meta))])[0]
        conn.execute("UPDATE elements SET meta=%s WHERE id=%s", (Jsonb(meta), pk))
        conn.execute("UPDATE text_embeddings SET embedding=%s WHERE element_pk=%s", (vec, pk))
        if commit:
            conn.commit()
    return counts


def report(conn) -> list[str]:
    """One line per figure: what was read (first 300 characters), to check by eye."""
    rows = conn.execute("SELECT element_id, meta->>'ocr_text' FROM elements WHERE modality='figure' ORDER BY id").fetchall()
    return [f"{eid}: " + ("(not read)" if text is None else text.replace("\n", " / ")[:300] or "(no text found)")
            for eid, text in rows]


if __name__ == "__main__":
    load_dotenv()
    fn, tag = tesseract_ocr()
    with connect() as conn:
        print(tag, run(conn, fn, None, tag, commit=True))
        print("\n".join(report(conn)))
