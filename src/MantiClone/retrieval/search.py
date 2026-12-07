"""Retrieval over pgvector/Postgres. Every query is ACL-filtered in SQL, before ranking."""
from __future__ import annotations

import re
import unicodedata

import psycopg

DEFAULT_GROUPS = ["maintenance"]  # same group the loader assigns

# French function words that would match nearly every chunk in an OR query
STOPWORDS = set("""le la les l un une des du de d et ou a au aux en dans par pour sur avec sans
que qui quoi quel quelle quels quelles est sont il elle on ce cet cette ces se ne pas plus peut
peuvent faut doit depuis vers entre comment ou ou y a t s c n j m""".split())


# Keep technical abbreviations, units, and negations intact. Used only by
# the opt-in coverage profiles; historical evaluation stays reproducible.
ENGLISH_STOPWORDS = set("""a an the and or of in on at to for from by with as is are was were be been being
what which who whom whose how why when where do does did can could should would will shall
it its they them their this that these those there here you your we our i me my
please give list describe explain compare summarize detail outline indicate show provide include""".split())


def normalize(text: str) -> str:
    """Lowercase and strip accents: the manual is written without accents."""
    nfd = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def build_tsquery(question: str, *, english_stopwords: bool = False) -> str | None:
    """OR of the meaningful tokens; codes like AL-01 stay whole. None if nothing useful is left."""
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalize(question))
    stopwords = STOPWORDS | ENGLISH_STOPWORDS if english_stopwords else STOPWORDS
    tokens = [t for t in dict.fromkeys(tokens) if t not in stopwords and len(t) > 1]
    return " | ".join(tokens) if tokens else None


def _document_filter(document_ids):
    # None is the legacy unscoped API. An explicitly empty scope matches nothing.
    return ("", ()) if document_ids is None else (" AND e.document_id = ANY(%s)", (list(document_ids),))


def dense_keys(conn: psycopg.Connection, query_vec, k: int = 10, groups=DEFAULT_GROUPS, *, document_ids=None) -> list[tuple[str, str]]:
    """(document_id, element_id): element ids are unique per document only."""
    scope, args = _document_filter(document_ids)
    rows = conn.execute(
        "SELECT e.document_id, e.element_id FROM text_embeddings t JOIN elements e ON e.id = t.element_pk "
        "WHERE e.acl_groups && %s" + scope + " ORDER BY t.embedding <=> %s LIMIT %s",
        (groups, *args, query_vec, k)).fetchall()
    return [(r[0], r[1]) for r in rows]


def image_keys(conn: psycopg.Connection, text_vec, k: int = 10, groups=DEFAULT_GROUPS, *, document_ids=None) -> list[tuple[str, str]]:
    """Figures ranked by CLIP similarity between the question (text_vec, from the CLIP text encoder) and the picture."""
    scope, args = _document_filter(document_ids)
    rows = conn.execute(
        "SELECT e.document_id, e.element_id FROM image_embeddings i JOIN elements e ON e.id = i.element_pk "
        "WHERE e.acl_groups && %s" + scope + " ORDER BY i.embedding <=> %s LIMIT %s",
        (groups, *args, text_vec, k)).fetchall()
    return [(r[0], r[1]) for r in rows]


def fulltext_keys(conn: psycopg.Connection, question: str, k: int = 10, groups=DEFAULT_GROUPS, *, document_ids=None, english_stopwords: bool = False) -> list[tuple[str, str]]:
    q = build_tsquery(question, english_stopwords=english_stopwords)
    if q is None:
        return []
    scope, args = _document_filter(document_ids)
    rows = conn.execute(
        "SELECT e.document_id, e.element_id FROM elements e, to_tsquery('simple', %s) q "
        "WHERE e.tsv @@ q AND e.acl_groups && %s" + scope + " ORDER BY ts_rank(e.tsv, q) DESC LIMIT %s",
        (q, groups, *args, k)).fetchall()
    return [(r[0], r[1]) for r in rows]


def dense(conn: psycopg.Connection, query_vec, k: int = 10, groups=DEFAULT_GROUPS) -> list[str]:
    """Bare element ids (eval/legacy callers). The agent uses dense_keys."""
    return [eid for _, eid in dense_keys(conn, query_vec, k, groups)]


def image(conn: psycopg.Connection, text_vec, k: int = 10, groups=DEFAULT_GROUPS) -> list[str]:
    return [eid for _, eid in image_keys(conn, text_vec, k, groups)]


def fulltext(conn: psycopg.Connection, question: str, k: int = 10, groups=DEFAULT_GROUPS) -> list[str]:
    return [eid for _, eid in fulltext_keys(conn, question, k, groups)]


def rrf(rankings: list[list], k: int = 60) -> list:
    """Reciprocal Rank Fusion over ranked lists of any hashable ids (bare ids or (document_id, element_id))."""
    scores: dict = {}
    for ranking in rankings:
        for rank, eid in enumerate(ranking, 1):
            scores[eid] = scores.get(eid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


# Aliases used by app.py
full_text = fulltext
reciprocal_rank_fusion = rrf
