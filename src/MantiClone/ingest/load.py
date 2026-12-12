"""Embed extracted elements and load them into Postgres/pgvector. Re-running changes nothing."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from .extract import Element, extract_pdf

EMBED_MODEL = "intfloat/multilingual-e5-small"  # 384 dims; must match vector(384) in the schema
EQUIPMENT_TYPE = "SAN"
ACL_GROUPS = ["maintenance"]  # single group for now; real per-document ACLs come with step 5


def passage_text(e: Element) -> str:
    """What a model reads for an element: section heading + text (+ figure description when present)."""
    heading = e.meta.get("heading")
    body = f"{heading}\n{e.text}" if heading else e.text
    if e.meta.get("vlm_description"):  # machine-generated observation, searchable but never quoted as manual text
        body += "\n" + e.meta["vlm_description"]
    if e.meta.get("ocr_text"):  # machine-read text printed on the figure, same status as the description
        body += "\n" + e.meta["ocr_text"]
    return body


def embedding_input(e: Element) -> str:
    return "passage: " + passage_text(e)


from .embedding_cache import LazyEmbedder


def _new_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


_EMBEDDER = LazyEmbedder(_new_embedding_model)


def default_embedder():
    """Lazy process-wide CPU model. Auth/safety stops never need to load it."""
    return _EMBEDDER


def load_pdf(conn: psycopg.Connection, pdf: str | Path, embed=None, fig_dir="data/processed/figures") -> str:
    """Returns 'loaded', 'replaced' or 'unchanged'. The caller commits."""
    pdf = Path(pdf)
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    document_id, revision, elements = extract_pdf(pdf, fig_dir)

    row = conn.execute("SELECT sha256 FROM documents WHERE document_id=%s AND revision=%s",
                       (document_id, revision)).fetchone()
    if row and row[0] == sha:
        return "unchanged"
    if row:  # same revision, different content: replace (cascade removes elements + vectors)
        conn.execute("DELETE FROM documents WHERE document_id=%s AND revision=%s", (document_id, revision))
    # Queries address elements by (document_id, element_id): an older revision left in place would double every hit.
    older = conn.execute("DELETE FROM documents WHERE document_id=%s AND revision<>%s RETURNING revision",
                         (document_id, revision)).fetchall()

    vectors = (embed or default_embedder())([embedding_input(e) for e in elements])

    conn.execute("INSERT INTO documents (document_id, revision, sha256, title, equipment_type) "
                 "VALUES (%s,%s,%s,%s,%s)", (document_id, revision, sha, pdf.name, EQUIPMENT_TYPE))
    for e, vec in zip(elements, vectors):
        pk = conn.execute(
            "INSERT INTO elements (document_id, revision, element_id, page, modality, figure_id, text, "
            "image_path, acl_groups, links, meta) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (document_id, revision, e.element_id, e.page, e.modality, e.figure_id, e.text,
             Path(e.image_path).as_posix() if e.image_path else None, ACL_GROUPS, e.links,
             Jsonb({**e.meta, "embed_model": EMBED_MODEL}))).fetchone()[0]
        conn.execute("INSERT INTO text_embeddings (element_pk, embedding) VALUES (%s,%s)", (pk, vec))
    return "replaced" if (row or older) else "loaded"


def connect() -> psycopg.Connection:
    load_dotenv()
    # TCP keepalives: a run can leave the connection idle for 10+ minutes (model calls); without them Docker/WSL or
    # Windows may drop it silently and the next query fails with "connection abort". connect_timeout: a database that
    # does not answer (Docker stopped) fails in 10 s instead of hanging.
    conn = psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=10, keepalives=1, keepalives_idle=30,
                           keepalives_interval=10, keepalives_count=5)
    register_vector(conn)
    return conn


if __name__ == "__main__":
    with connect() as conn:  # commits on success, rolls back on error
        print(load_pdf(conn, sys.argv[1]))
        n = conn.execute("SELECT count(*) FROM elements").fetchone()[0]
        v = conn.execute("SELECT count(*) FROM text_embeddings").fetchone()[0]
        print(f"elements={n} text_embeddings={v}")
