"""Cross-encoder reranking of the candidates produced by dense + full-text + RRF."""
from __future__ import annotations

import psycopg

from ..ingest.extract import Element
from ..ingest.load import passage_text
from .search import DEFAULT_GROUPS

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # small, multilingual (incl. French), Apache-2.0


def default_reranker(path: str | None = None):
    """The original model, or a fine-tuned one saved in a local directory (same loader, so scores are comparable)."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(path or RERANK_MODEL, device="cpu", max_length=512)
    return lambda query, passages: [float(s) for s in
                                    model.predict([(query, p) for p in passages], batch_size=8, show_progress_bar=False)]


def passage_texts(conn: psycopg.Connection, ids: list[str], groups=DEFAULT_GROUPS) -> dict[str, str]:
    rows = conn.execute("SELECT element_id, page, modality, text, meta FROM elements "
                        "WHERE element_id = ANY(%s) AND acl_groups && %s", (ids, groups)).fetchall()
    return {eid: passage_text(Element(eid, page, modality, text, meta=meta)) for eid, page, modality, text, meta in rows}


def rerank(question: str, candidates: list[str], texts: dict[str, str], score_fn, top_n: int = 10) -> list[str]:
    """Candidates without a readable text (e.g. filtered by ACL) are dropped, never ranked blind."""
    kept = [c for c in candidates if c in texts]
    if not kept:
        return []
    scores = score_fn(question, [texts[c] for c in kept])
    order = sorted(range(len(kept)), key=lambda i: scores[i], reverse=True)
    return [kept[i] for i in order][:top_n]
