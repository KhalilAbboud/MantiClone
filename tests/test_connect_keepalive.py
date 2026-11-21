import socket
import sys

import pytest

from MantiClone.ingest import load


def test_connect_asks_for_tcp_keepalives(monkeypatch):
    seen = {}
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/x")
    monkeypatch.setattr(load.psycopg, "connect", lambda url, **kw: seen.update(url=url, **kw) or "conn")
    monkeypatch.setattr(load, "register_vector", lambda c: None)
    assert load.connect() == "conn"
    assert seen == {"url": "postgresql://u:p@localhost:5432/x", "connect_timeout": 10, "keepalives": 1,
                    "keepalives_idle": 30, "keepalives_interval": 10, "keepalives_count": 5}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="socket options are read back on Linux only")
def test_the_real_socket_has_keepalive_on(monkeypatch, ticket_db_url):
    monkeypatch.setenv("DATABASE_URL", ticket_db_url)  # the dedicated test database
    with load.connect() as conn:
        s = socket.fromfd(conn.fileno(), socket.AF_INET, socket.SOCK_STREAM)
        try:
            assert s.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 1
            assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE) == 30
        finally:
            s.close()
