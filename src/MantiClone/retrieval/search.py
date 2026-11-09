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


def normalize(text: str) -> str:
    """Lowercase and strip accents: the manual is written without accents."""
    nfd = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def build_tsquery(question: str) -> str | None:
    """OR of the meaningful tokens; codes like AL-01 stay whole. None if nothing useful is left."""
    tokens = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalize(question))
    tokens = [t for t in dict.fromkeys(tokens) if t not in STOPWORDS and len(t) > 1]
    return " | ".join(tokens) if tokens else None


def dense(conn: psycopg.Connection, query_vec, k: int = 10, groups=DEFAULT_GROUPS) -> list[str]:
    rows = conn.execute(
        "SELECT e.element_id FROM text_embeddings t JOIN elements e ON e.id = t.element_pk "
        "WHERE e.acl_groups && %s ORDER BY t.embedding <=> %s LIMIT %s",
        (groups, query_vec, k)).fetchall()
    return [r[0] for r in rows]


def fulltext(conn: psycopg.Connection, question: str, k: int = 10, groups=DEFAULT_GROUPS) -> list[str]:
    q = build_tsquery(question)
    if q is None:
        return []
    rows = conn.execute(
        "SELECT e.element_id FROM elements e, to_tsquery('simple', %s) q "
        "WHERE e.tsv @@ q AND e.acl_groups && %s ORDER BY ts_rank(e.tsv, q) DESC LIMIT %s",
        (q, groups, k)).fetchall()
    return [r[0] for r in rows]


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion over ranked id lists."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, eid in enumerate(ranking, 1):
            scores[eid] = scores.get(eid, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


# Aliases used by app.py
full_text = fulltext
reciprocal_rank_fusion = rrf
