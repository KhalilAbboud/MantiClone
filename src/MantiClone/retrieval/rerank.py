"""Cross-encoder reranking of the candidates produced by dense + full-text + RRF."""
from __future__ import annotations

import psycopg

from ..ingest.extract import Element
from ..ingest.load import passage_text
from .search import DEFAULT_GROUPS

from .profile import RERANK_MODEL  # small, multilingual (incl. French)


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


def scoped_passages(conn, candidates, groups, *, document_ids=None):
    """Only authorized, document-qualified candidates can reach a reranker.

    SQL restricts both ACL and requested documents. The pair check also rejects
    cross-product matches (an identical element ID in a different manual).
    No global passage lookup or fallback to an unscoped search.
    """
    if not groups or document_ids == () or document_ids == [] or not candidates:
        return {}
    keys = set(candidates)
    allowed = {doc for doc, _ in keys}
    if document_ids is not None:
        allowed.intersection_update(document_ids)
    keys = {(doc, eid) for doc, eid in keys if doc in allowed}
    if not keys:
        return {}
    rows = conn.execute(
        "SELECT document_id, element_id, page, modality, text, meta FROM elements "
        "WHERE document_id = ANY(%s) AND element_id = ANY(%s) AND acl_groups && %s ORDER BY id",
        (sorted(allowed), sorted({eid for _, eid in keys}), groups)).fetchall()
    out = {}
    for doc, eid, page, modality, text, meta in rows:
        if (doc, eid) not in keys:
            continue
        body = passage_text(Element(eid, page, modality, text, meta=meta))
        header = meta.get("header")
        if header:
            body = " | ".join(header) + "\n" + body
        out[(doc, eid)] = body
    return out


def rerank_scoped(question, candidates, passages, score_fn, *, top_n=10):
    """Cross-encoder ranking over the authorized pool, with stable RRF tie breaks."""
    import math

    kept = [k for k in dict.fromkeys(candidates) if k in passages]
    if not kept:
        return []
    scores = [float(s) for s in score_fn(question, [passages[k] for k in kept])]
    if len(scores) != len(kept) or any(not math.isfinite(s) for s in scores):
        raise ValueError("invalid reranker score vector")
    order = sorted(range(len(kept)), key=lambda i: scores[i], reverse=True)
    return [kept[i] for i in order[:top_n]]
