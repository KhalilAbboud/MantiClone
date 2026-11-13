"""Tests for MantiClone.ingest.rebuild."""
import os
import zlib

import numpy as np
import pytest
from dotenv import load_dotenv

load_dotenv()

psycopg = pytest.importorskip("psycopg")
from MantiClone.ingest.load import connect  # noqa: E402
from MantiClone.ingest.rebuild import DEFAULT_PDF, apply_migrations, rebuild, verify_index  # noqa: E402


def fake_embed(texts):
    return np.array([np.random.default_rng(zlib.crc32(t.encode())).random(384) for t in texts], dtype=np.float32)


@pytest.fixture
def conn():
    if not (DEFAULT_PDF.exists() and os.environ.get("DATABASE_URL")):
        pytest.skip("needs raw PDF and DATABASE_URL")
    try:
        c = connect()
    except psycopg.OperationalError:
        pytest.skip("database not reachable")
    yield c
    c.rollback()
    c.close()


def test_rebuild_index_pipeline(conn, tmp_path):
    applied = apply_migrations(conn)
    assert any("002_schema.sql" in f for f in applied)

    res = rebuild(
        pdf_path=DEFAULT_PDF,
        drop=False,
        run_vlm=True,
        fig_dir=str(tmp_path / "figs"),
        embedder=fake_embed,
        describer=lambda img: "Mock description: panel A to B",
    )
    assert res["elements"] > 0
    assert res["elements"] == res["text_embeddings"]
    assert res["figures"] > 0
    assert res["described_figures"] == res["figures"]
