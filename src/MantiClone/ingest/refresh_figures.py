"""Refresh corrected figure pixels in an existing index, without deleting documents.

Only matching PDF SHA, revision, figure IDs, captions and pages are accepted.
The caller owns the transaction. Old image files are kept intact.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from psycopg.types.json import Jsonb

from .extract import extract_pdf
from .ocr import CACHE_DIR, run as ocr_run


def refresh_figures(conn, pdf, *, embed, ocr_fn, engine, fig_dir="data/processed/figures", cache_dir=CACHE_DIR):
    pdf = Path(pdf)
    digest = sha256(pdf.read_bytes()).hexdigest()
    root = Path(fig_dir)
    with TemporaryDirectory() as tmp:
        document_id, revision, elements = extract_pdf(pdf, tmp)
        row = conn.execute("SELECT sha256 FROM documents WHERE document_id=%s AND revision=%s FOR UPDATE",
                           (document_id, revision)).fetchone()
        if row is None or row[0] != digest:
            raise ValueError(f"Indexed PDF does not match {document_id} revision {revision}; refusing refresh")
        figures = {e.element_id: e for e in elements if e.modality == "figure"}
        rows = conn.execute("SELECT id, element_id, page, text, image_path, meta FROM elements "
                            "WHERE document_id=%s AND revision=%s AND modality='figure' ORDER BY id FOR UPDATE",
                            (document_id, revision)).fetchall()
        expected = {(e.element_id, e.page, e.text) for e in figures.values()}
        if expected != {(eid, page, text) for _, eid, page, text, _, _ in rows} or len(rows) != len(figures):
            raise ValueError("Figure identities changed; refusing an in-place image refresh")
        # Don't create stale paths if the operator accidentally uses a different manual.
        changed = 0
        for pk, eid, _, _, old_path, meta in rows:
            e = figures[eid]
            data = Path(e.image_path).read_bytes()
            old = Path(old_path) if old_path else None
            if old is not None and old.is_file() and old.read_bytes() == data:
                continue
            # Content-addressed separate output: no overwritten old figure even if DB rolls back.
            target = root / f"doc-{document_id}" / f"rev-{revision}" / digest / "visual-refresh-v2" / sha256(data).hexdigest() / Path(e.image_path).name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(data)
            elif target.read_bytes() != data:
                raise RuntimeError("Unexpected content at refreshed figure path")
            clean = {k: v for k, v in meta.items() if not k.startswith(("ocr_", "vlm_", "clip_"))}
            clean.update(e.meta)
            conn.execute("UPDATE elements SET image_path=%s, meta=%s WHERE id=%s",
                         (target.as_posix(), Jsonb(clean), pk))
            conn.execute("DELETE FROM image_embeddings WHERE element_pk=%s", (pk,))
            changed += 1
        # Re-read only stale images for this manual, rebuilding their text vectors.
        # The current OCR implementation skips unchanged cache keys.
        counts = ocr_run(conn, ocr_fn, embed=embed, engine=engine, document_id=document_id, cache_dir=cache_dir)
    return {"document_id": document_id, "figures": len(figures), "refreshed": changed, "ocr": counts}
