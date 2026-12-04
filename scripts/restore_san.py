"""Restore the teacher's SAN manual alongside Brocade, without a drop or migration.
Run: uv run python scripts/restore_san.py
The document load and document-scoped OCR commit together, or roll back together.
"""
from pathlib import Path
import hashlib

from MantiClone.ingest.load import connect, default_embedder, load_pdf
from MantiClone.ingest.ocr import CACHE_DIR, run as ocr_run, tesseract_ocr
from MantiClone.ingest.rebuild import check_counts, verify_index
from MantiClone.retrieval.scope import PRIMARY, SECONDARY

PDF = Path("data/raw/Manuel_Maintenance_SAN_Projet_Integrateur.pdf")


def restore(conn, pdf=PDF, *, embed, ocr_fn, engine, fig_dir="data/processed/figures", cache_dir=CACHE_DIR):
    """Caller owns the transaction; no other document is enriched or deleted."""
    before = verify_index(conn, PRIMARY)
    check_counts(before)  # don't accidentally run this against the wrong/empty database
    status = load_pdf(conn, pdf, embed=embed, fig_dir=fig_dir)
    sha = hashlib.sha256(Path(pdf).read_bytes()).hexdigest()
    row = conn.execute("SELECT sha256 FROM documents WHERE document_id=%s", (SECONDARY,)).fetchone()
    if row is None or row[0] != sha:
        raise RuntimeError("expected SAN-MAN-001; refusing to commit")
    counts = ocr_run(conn, ocr_fn, embed=embed, engine=engine, document_id=SECONDARY, cache_dir=cache_dir)
    san = verify_index(conn, SECONDARY)
    check_counts(san)
    if verify_index(conn, PRIMARY) != before:
        raise RuntimeError("primary index changed; refusing to commit")
    return {"status": status, "san": san, "brocade": before, "ocr": counts}


def main():
    if not PDF.is_file():
        raise FileNotFoundError(PDF)
    fn, engine = tesseract_ocr()
    embed = default_embedder()
    with connect() as conn:
        result = restore(conn, embed=embed, ocr_fn=fn, engine=engine)
    print("SAN restored (Brocade retained):", result)


if __name__ == "__main__":
    main()
