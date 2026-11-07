import os
import zlib
from pathlib import Path

import numpy as np
import pytest

psycopg = pytest.importorskip("psycopg")
from dotenv import load_dotenv  # noqa: E402

from types import SimpleNamespace  # noqa: E402

from MantiClone.ingest.describe import ollama_describer, run  # noqa: E402
from MantiClone.ingest.extract import extract_pdf  # noqa: E402
from MantiClone.ingest.load import connect, load_pdf  # noqa: E402

PDF = Path("data/raw/Manuel_Maintenance_SAN_Projet_Integrateur.pdf")
load_dotenv()


def fake_embed(texts):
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


def test_descriptions_are_generated_once_cached_and_kept_out_of_text(conn, tmp_path):
    doc_id, rev, els = extract_pdf(PDF, tmp_path / "figs")
    n_figs = sum(e.modality == "figure" for e in els)
    conn.execute("DELETE FROM documents WHERE document_id=%s AND revision=%s", (doc_id, rev))
    load_pdf(conn, PDF, fake_embed, tmp_path / "figs")
    captions = dict(conn.execute("SELECT element_id, text FROM elements WHERE modality='figure'").fetchall())

    calls = []
    fn = lambda img: calls.append(1) or "Texte visible : A, B. Connexions : A -> B"  # noqa: E731
    kw = dict(model="m:1", prompt_version="v1", cache_dir=tmp_path / "cache")
    assert run(conn, fn, fake_embed, **kw) == {"described": n_figs, "cached": 0, "skipped": 0}
    assert run(conn, fn, fake_embed, **kw) == {"described": 0, "cached": 0, "skipped": n_figs}
    assert len(calls) == n_figs

    # simulate a replaced document: meta lost, cache survives -> no new VLM call
    conn.execute("UPDATE elements SET meta = meta - 'vlm_description_key' WHERE modality='figure'")
    assert run(conn, fn, fake_embed, **kw) == {"described": 0, "cached": n_figs, "skipped": 0}
    assert len(calls) == n_figs

    rows = conn.execute("SELECT element_id, text, meta->>'vlm_generated' FROM elements WHERE modality='figure'").fetchall()
    assert all(text == captions[eid] and flag == "true" for eid, text, flag in rows)  # caption untouched


def fake_client(content, calls):
    def chat(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=content, thinking="x" * 500), done_reason="length")
    return SimpleNamespace(chat=chat)


def test_describer_disables_thinking_and_fails_loudly_on_empty_content():
    calls = []
    assert ollama_describer(fake_client("Texte visible : A", calls), "m", "p")(b"img") == "Texte visible : A"
    assert calls[0]["think"] is False and calls[0]["messages"][0]["images"] == [b"img"]
    with pytest.raises(RuntimeError, match="thinking_chars=500"):
        ollama_describer(fake_client("", []), "m", "p")(b"img")
