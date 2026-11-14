"""Rebuild pipeline. The destructive test runs ONLY on a dedicated database (TEST_DATABASE_URL, name ending in
_test) and never on DATABASE_URL; the VLM stage is not run (its cache would be shared with real descriptions)."""
import os
import zlib
from urllib.parse import urlparse

import numpy as np
import pytest
from dotenv import load_dotenv

load_dotenv()

psycopg = pytest.importorskip("psycopg")
from MantiClone.ingest.rebuild import DEFAULT_PDF, check_counts, main, pick_document, rebuild  # noqa: E402


def fake_embed(texts):
    return np.array([np.random.default_rng(zlib.crc32(t.encode())).random(384) for t in texts], dtype=np.float32)


def test_drop_needs_explicit_confirmation(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:secret@host:5432/maintidoc")
    with pytest.raises(SystemExit) as e:
        main(["--drop"])
    assert e.value.code == 2


def test_pick_document_never_guesses():
    rows = [("A", "1", "x", "a.pdf"), ("B", "1", "y", "b.pdf")]
    assert pick_document(rows, "b.pdf") == ("B", "1", "y")
    assert pick_document(rows[:1], "other.pdf") == ("A", "1", "x")
    with pytest.raises(RuntimeError):
        pick_document(rows, "other.pdf")


def test_count_checks_raise_even_without_asserts():
    good = {"documents": 1, "elements": 3, "text_embeddings": 3}
    check_counts(good)
    for bad in ({**good, "documents": 0}, {**good, "elements": 0}, {**good, "text_embeddings": 2}):
        with pytest.raises(RuntimeError):
            check_counts(bad)


def test_rebuild_pipeline_on_the_test_database(monkeypatch, tmp_path):
    url = os.environ.get("TEST_DATABASE_URL")
    if not url or not DEFAULT_PDF.exists():
        pytest.skip("needs TEST_DATABASE_URL (scripts/create_test_db.py) and the raw PDF")
    assert urlparse(url).path.lstrip("/").endswith("_test"), "TEST_DATABASE_URL must name a *_test database"
    assert url != os.environ.get("DATABASE_URL"), "the test database must not be the dev database"
    try:
        psycopg.connect(url).close()
    except psycopg.OperationalError:
        pytest.skip("test database not reachable")
    monkeypatch.setenv("DATABASE_URL", url)
    res = rebuild(pdf_path=DEFAULT_PDF, drop=True, run_vlm=False, fig_dir=str(tmp_path / "figs"), embedder=fake_embed)
    assert res["elements"] > 0 and res["elements"] == res["text_embeddings"] and res["figures"] > 0
