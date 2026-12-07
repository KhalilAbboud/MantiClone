"""Shared fixtures. Anything that WRITES tickets runs on the dedicated *_test database, never on DATABASE_URL."""
import os
from urllib.parse import urlparse

import pytest


@pytest.fixture(autouse=True)
def baseline_retrieval_profile(monkeypatch):
    """Historical tests must not inherit a production retrieval experiment."""
    monkeypatch.setenv("MAINTIDOC_RETRIEVAL_PROFILE", "baseline")
    monkeypatch.setenv("MAINTIDOC_COMPLEX_ANSWER", "0")


@pytest.fixture(scope="session")
def ticket_db_url():
    """URL of the dedicated test database, with the migrations (and the seeded INC-104..130) applied. Skips without one."""
    psycopg = pytest.importorskip("psycopg")
    from dotenv import load_dotenv

    from MantiClone.ingest.rebuild import apply_migrations

    load_dotenv()
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("needs TEST_DATABASE_URL (uv run python scripts/create_test_db.py prints how to set it)")
    assert urlparse(url).path.lstrip("/").endswith("_test"), "TEST_DATABASE_URL must name a *_test database"
    assert url != os.environ.get("DATABASE_URL"), "the test database must not be the dev database"
    try:
        with psycopg.connect(url) as conn:
            apply_migrations(conn)
    except psycopg.OperationalError:
        pytest.skip("test database not reachable")
    return url


@pytest.fixture(scope="session")
def test_db_url(ticket_db_url):
    """Same dedicated test database, under a name that fits non-ticket tests."""
    return ticket_db_url


@pytest.fixture
def isolated_index_conn(test_db_url):
    """Index fixtures must not depend on (or modify) the live corpus.

    test_db_url enforces a dedicated *_test database. Only the transaction sees
    an empty index; its pre-existing rows are restored even if a test fails.
    """
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(test_db_url)
    try:
        register_vector(conn)
        conn.execute("DELETE FROM documents")
        yield conn
    finally:
        try:
            conn.rollback()
        finally:
            conn.close()
