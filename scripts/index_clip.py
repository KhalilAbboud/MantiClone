"""Build the existing CLIP figure index without rebuilding text or touching tickets.
Run from the repository root after refresh_visual_index.py. The entire update
is transactional; no per-figure commits. Re-running unchanged images is safe.
"""
from MantiClone.ingest.clip_index import run
from MantiClone.ingest.load import connect
from MantiClone.retrieval.clip import IMAGE_MODEL, image_encoder
from MantiClone.retrieval.scope import PRIMARY, SECONDARY


def index_figures(conn, encode):
    def counts():
        return conn.execute("SELECT document_id, count(*), count(*) FILTER (WHERE modality='figure') "
                            "FROM elements GROUP BY document_id ORDER BY document_id").fetchall()
    before = counts()
    figures = {doc: nfig for doc, _, nfig in before}
    if any(not figures.get(doc) for doc in (PRIMARY, SECONDARY)):
        raise RuntimeError("Both indexed manuals must have figures before building CLIP")
    report = run(conn, encode, IMAGE_MODEL, commit=False)
    after = conn.execute("SELECT e.document_id, count(*) FROM elements e JOIN image_embeddings i "
                         "ON i.element_pk=e.id WHERE e.modality='figure' GROUP BY e.document_id ORDER BY e.document_id").fetchall()
    indexed = dict(after)
    if counts() != before or any(indexed.get(doc, 0) != nfig for doc, nfig in figures.items()):
        raise RuntimeError("CLIP index coverage mismatch; rolling back")
    return {"model": IMAGE_MODEL, **report, "figures_by_document": figures, "indexed_by_document": indexed}


def main():
    with connect() as conn:
        report = index_figures(conn, image_encoder())
    print(report)


if __name__ == "__main__":
    main()
