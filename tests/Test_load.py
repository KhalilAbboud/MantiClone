import os
import zlib
from pathlib import Path

import numpy as np
import pytest

psycopg = pytest.importorskip("psycopg")
from dotenv import load_dotenv  # noqa: E402

from MantiClone.ingest.extract import extract_pdf  # noqa: E402
from MantiClone.ingest.load import connect, load_pdf  # noqa: E402

PDF = Path("data/raw/Manuel_Maintenance_SAN_Projet_Integrateur.pdf")
load_dotenv()


def fake_embed(texts):  # deterministic stand-in: no model download, no RAM
    return np.array([np.random.default_rng(zlib.crc32(t.encode())).random(384) for t in texts], dtype=np.float32)


@pytest.fixture
def conn():
    if not (PDF.exists() and os.environ.get("DATABASE_URL")):
        pytest.skip("needs the manual in data/raw and DATABASE_URL")
    try:
        c = connect()
    except psycopg.OperationalError:
        pytest.skip("database not reachable")
    yield c
    c.rollback()  # nothing from these tests is ever committed
    c.close()


def test_load_is_idempotent_and_complete(conn, tmp_path):
    doc_id, rev, els = extract_pdf(PDF, tmp_path)
    conn.execute("DELETE FROM documents WHERE document_id=%s AND revision=%s", (doc_id, rev))
    assert load_pdf(conn, PDF, fake_embed, tmp_path) == "loaded"
    assert load_pdf(conn, PDF, fake_embed, tmp_path) == "unchanged"
    count = lambda t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]  # noqa: E731
    assert count("elements") >= len(els)
    assert count("text_embeddings") == count("elements")


def test_alarm_row_provenance(conn, tmp_path):
    doc_id, rev, _ = extract_pdf(PDF, tmp_path)
    conn.execute("DELETE FROM documents WHERE document_id=%s AND revision=%s", (doc_id, rev))
    load_pdf(conn, PDF, fake_embed, tmp_path)
    rows = conn.execute("SELECT document_id, revision, page, modality, links FROM elements "
                        "WHERE element_id='AL-01'").fetchall()
    assert rows == [("SAN-MAN-001", "1.1", 5, "table_row", ["DIAG-FC-01", "FIG-02"])]