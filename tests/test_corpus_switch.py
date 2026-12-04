"""The legacy index fixture uses the supplied test DB and always rolls back."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from conftest import isolated_index_conn


@pytest.mark.parametrize("fails", [False, True])
def test_isolated_index_conn_transaction_cleanup(monkeypatch, fails):
    events = []
    conn = SimpleNamespace(
        execute=lambda sql: events.append(sql),
        rollback=lambda: events.append("rollback"),
        close=lambda: events.append("close"),
    )
    url = "postgresql://localhost/example_test"
    psycopg = ModuleType("psycopg")
    psycopg.connect = lambda u: events.append(("connect", u)) or conn
    pgvector = ModuleType("pgvector")
    pgvector.__path__ = []
    vector = ModuleType("pgvector.psycopg")
    vector.register_vector = lambda c: events.append(("register", c is conn))
    monkeypatch.setitem(sys.modules, "psycopg", psycopg)
    monkeypatch.setitem(sys.modules, "pgvector", pgvector)
    monkeypatch.setitem(sys.modules, "pgvector.psycopg", vector)
    fixture = isolated_index_conn.__wrapped__(url)
    assert next(fixture) is conn
    assert events == [("connect", url), ("register", True), "DELETE FROM documents"]
    if fails:
        with pytest.raises(RuntimeError, match="test failure"):
            fixture.throw(RuntimeError("test failure"))
    else:
        with pytest.raises(StopIteration):
            next(fixture)
    assert events[-2:] == ["rollback", "close"]
