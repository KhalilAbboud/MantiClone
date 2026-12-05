"""Refresh figures in both existing manuals. Never drops the index or changes ticket data."""
from pathlib import Path

from MantiClone.ingest.load import connect, default_embedder
from MantiClone.ingest.ocr import tesseract_ocr
from MantiClone.ingest.refresh_figures import refresh_figures
from MantiClone.ingest.rebuild import verify_index, check_counts
from MantiClone.retrieval.scope import PRIMARY, SECONDARY


def main():
    pdfs = [Path("data/raw/BrocadeG620.pdf"), Path("data/raw/Manuel_Maintenance_SAN_Projet_Integrateur.pdf")]
    for pdf in pdfs:
        if not pdf.is_file():
            raise FileNotFoundError(pdf)
    fn, engine = tesseract_ocr()
    embed = default_embedder()
    with connect() as conn:
        before = {doc: verify_index(conn, doc) for doc in (PRIMARY, SECONDARY)}
        for counts in before.values():
            check_counts(counts)
        reports = [refresh_figures(conn, pdf, embed=embed, ocr_fn=fn, engine=engine) for pdf in pdfs]
        for doc, counts in before.items():
            after = verify_index(conn, doc)
            check_counts(after)
            if any(after[k] != counts[k] for k in ("documents", "elements", "text_embeddings", "figures")):
                raise RuntimeError(f"Unexpected count change for {doc}; rolling back")
    for report in reports:
        print(report)


if __name__ == "__main__":
    main()
