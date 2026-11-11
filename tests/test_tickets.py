"""Ticket-service rules, tested directly (no MCP): authorization, approval binding, idempotency."""
import os

import pytest

psycopg = pytest.importorskip("psycopg")
from dotenv import load_dotenv  # noqa: E402

from MantiClone.mcp_server import tickets  # noqa: E402
from MantiClone.mcp_server.auth import (AuthError, mint_approval_token, mint_auth_token, secret_from_env,  # noqa: E402
                                        sign, verify)

load_dotenv()
SECRET = b"unit-test-secret-0123456789"
EQ = "SAN-LAB-2000"
TITLE, DESC = "Alerte AL-01 sur fabric A", "Chemin FC dégradé sur HBA1, récurrence à vérifier"


def auth(user="tech1", groups=("maintenance",), **kw):
    return mint_auth_token(user, list(groups), SECRET, **kw)


def approval(user="tech1", eq=EQ, title=TITLE, desc=DESC, **kw):
    return mint_approval_token(user, eq, title, desc, SECRET, **kw)


@pytest.fixture
def conn():
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL not set")
    try:
        c = psycopg.connect(os.environ["DATABASE_URL"])
        c.execute("SELECT 1 FROM maint_tickets LIMIT 1")
    except psycopg.OperationalError:
        pytest.skip("database not reachable")
    yield c  # nothing a test writes is ever committed
    c.rollback()
    c.close()


def create(conn, **kw):
    args = dict(auth_token=auth(), equipment_id=EQ, title=TITLE, description=DESC, approval_token=approval())
    args.update(kw)
    return tickets.create_ticket(conn, SECRET, **args)


# ---- reading
def test_history_and_open_tickets_come_from_the_seeded_incident_list(conn):
    history = tickets.get_equipment_history(conn, SECRET, auth(), EQ)
    ids = [t["ticket_id"] for t in history]
    assert {"INC-104", "INC-117", "INC-125", "INC-130"} <= set(ids)
    assert [t["opened_on"] for t in history] == sorted((t["opened_on"] for t in history), reverse=True)
    assert all(t["status"] in ("open", "monitoring") for t in tickets.get_open_tickets(conn, SECRET, auth(), EQ))


def test_every_tool_checks_the_caller_on_every_call(conn):
    for fn in (tickets.get_equipment_history, tickets.get_open_tickets):
        with pytest.raises(tickets.PermissionDenied):
            fn(conn, SECRET, auth(groups=("other",)), EQ)  # right signature, wrong group
        with pytest.raises(AuthError, match="expired"):
            fn(conn, SECRET, auth(ttl=10, now=1000.0), EQ, now=2000.0)
        with pytest.raises(AuthError, match="bad signature"):
            fn(conn, b"another-secret-0123456789", auth(), EQ)
        with pytest.raises(AuthError, match="malformed"):
            fn(conn, SECRET, "garbage", EQ)
    with pytest.raises(tickets.PermissionDenied):
        create(conn, auth_token=auth(groups=()))


# ---- creating
def test_an_approved_ticket_is_created_once_and_attributed_to_the_approver(conn):
    t = create(conn)
    assert t["duplicate"] is False and t["status"] == "open" and t["created_by"] == "tech1"
    assert t["ticket_id"].startswith("INC-") and t["title"] == TITLE
    assert t["ticket_id"] in [x["ticket_id"] for x in tickets.get_open_tickets(conn, SECRET, auth(), EQ)]


def test_replaying_the_same_approval_returns_the_same_ticket_and_creates_no_duplicate(conn):
    token = approval()
    first, second = create(conn, approval_token=token), create(conn, approval_token=token)
    assert first["ticket_id"] == second["ticket_id"] and second["duplicate"] is True
    assert conn.execute("SELECT count(*) FROM maint_tickets WHERE created_by='tech1'").fetchone()[0] == 1


def test_a_second_approval_of_the_same_content_is_a_second_deliberate_ticket(conn):
    assert create(conn)["ticket_id"] != create(conn, approval_token=approval())["ticket_id"]


@pytest.mark.parametrize("edit", [{"title": TITLE + " (modifié)"}, {"description": DESC + "."},
                                  {"equipment_id": "SAN-LAB-2001"}])
def test_any_edit_after_approval_invalidates_it(conn, edit):
    with pytest.raises(AuthError, match="differs from what was approved"):
        create(conn, **edit)


def test_an_approval_cannot_be_used_by_someone_else(conn):
    with pytest.raises(AuthError, match="another user"):
        create(conn, auth_token=auth(user="tech2"), approval_token=approval(user="tech1"))


def test_approvals_expire_and_cannot_be_forged_or_swapped_with_an_auth_token(conn):
    with pytest.raises(AuthError, match="expired"):
        create(conn, approval_token=approval(ttl=10, now=1000.0), now=2000.0, auth_token=auth(now=1000.0))
    with pytest.raises(AuthError, match="bad signature"):
        create(conn, approval_token=mint_approval_token("tech1", EQ, TITLE, DESC, b"another-secret-0123456789"))
    with pytest.raises(AuthError, match="bad signature"):  # a valid AUTH token is not an approval (domain separation)
        create(conn, approval_token=auth())


def test_inputs_are_validated(conn):
    for kw in ({"title": ""}, {"title": "x" * 121}, {"description": " "}, {"description": "x" * 2001}):
        with pytest.raises(ValueError):
            create(conn, approval_token=approval(title=kw.get("title", TITLE), desc=kw.get("description", DESC)), **kw)
    for bad in ("", "san lab", "x'; DROP TABLE maint_tickets;--", "A" * 50):
        with pytest.raises(ValueError, match="equipment_id"):
            tickets.get_equipment_history(conn, SECRET, auth(), bad)


def test_creating_a_ticket_never_touches_the_seeded_history(conn):
    before = conn.execute("SELECT ticket_id, title, status FROM maint_tickets WHERE created_by IS NULL ORDER BY 1").fetchall()
    create(conn)
    assert before == conn.execute("SELECT ticket_id, title, status FROM maint_tickets WHERE created_by IS NULL ORDER BY 1").fetchall()


# ---- tokens
def test_secret_must_be_configured(monkeypatch):
    monkeypatch.delenv("MCP_SECRET", raising=False)
    with pytest.raises(AuthError, match="MCP_SECRET"):
        secret_from_env()
    monkeypatch.setenv("MCP_SECRET", "short")
    with pytest.raises(AuthError, match="too short"):
        secret_from_env()


def test_a_tampered_payload_is_rejected():
    token = sign({"user": "a", "groups": ["maintenance"], "exp": 9e12}, "auth", SECRET)
    body, mac = token.split(".")
    forged = sign({"user": "a", "groups": ["maintenance", "admin"], "exp": 9e12}, "auth", b"x" * 20).split(".")[0]
    with pytest.raises(AuthError, match="bad signature"):
        verify(f"{forged}.{mac}", "auth", SECRET)
