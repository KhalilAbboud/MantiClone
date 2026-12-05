"""Explicit PDF selection and read-only dashboard authorization, independent of Streamlit."""
from contextlib import nullcontext
from datetime import date
from types import SimpleNamespace

import pytest

from MantiClone.agent import app_support as support
from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.mcp_server import tickets
from MantiClone.mcp_server.auth import AuthError, mint_auth_token
from MantiClone.retrieval.evidence import Evidence
from MantiClone.retrieval.scope import PRIMARY, SECONDARY, route_documents, select_manual

USER = {"id": "tech", "groups": ["maintenance"]}
GUEST = {"id": "guest", "groups": ["visitor"]}
SECRET = b"test-secret-0123456789"


class Conn:
    def __init__(self, rows=()):
        self.rows, self.calls = rows, []

    def execute(self, sql, params=()):
        self.calls.append((sql, params))
        return SimpleNamespace(fetchall=lambda: self.rows)


def test_manual_catalog_queries_only_authorized_indexed_revisions_and_orders_primary_first():
    conn = Conn([(SECONDARY, "SAN.pdf"), (PRIMARY, "Brocade.pdf")])
    assert list(support.list_manuals(conn, USER["groups"]).items()) == [(PRIMARY, "Brocade.pdf"), (SECONDARY, "SAN.pdf")]
    sql, params = conn.calls[0]
    assert "e.acl_groups && %s::text[]" in sql and "e.revision=d.revision" in sql
    assert "e.document_id=d.document_id" in sql and "d.document_id = ANY(%s)" in sql
    assert params == ([PRIMARY, SECONDARY], USER["groups"])
    assert support.list_manuals(conn, []) == {} and len(conn.calls) == 1


def test_manual_catalog_returns_only_rows_from_database(monkeypatch):
    conn = Conn([(SECONDARY, "SAN.pdf")])
    monkeypatch.setattr(support, "connect", lambda: nullcontext(conn))
    assert support.manual_catalog(USER) == {SECONDARY: "SAN.pdf"}
    assert support.manual_catalog({"groups": ["maintenance"]}) == {} and len(conn.calls) == 1


@pytest.mark.parametrize("q,eq,obs,selected,expected", [
    ("What are the specifications?", None, None, SECONDARY, (SECONDARY,)),
    ("What are the specifications?", None, None, PRIMARY, (PRIMARY,)),
    ("What does AL-01 mean?", None, None, None, (SECONDARY,)),
    ("What does AL-01 mean?", None, None, SECONDARY, (SECONDARY,)),
    ("What does AL-01 mean?", None, None, PRIMARY, ()),
    ("Brocade G620 ports", None, None, SECONDARY, ()),
    ("Compare G620 and SAN-LAB 2000", None, None, PRIMARY, ()),
    ("Compare G620 and SAN-LAB 2000", None, None, None, (PRIMARY, SECONDARY)),
    ("Specs", "SAN-LAB-2000", None, PRIMARY, ()),
    ("Specs", "BROCADE-G620-01", None, SECONDARY, ()),
    ("Specs", None, {"equipment_model": "G620"}, SECONDARY, ()),
    ("Specs", None, None, "BROCADEG62O", ()),
])
def test_manual_selection_respects_conflicts_and_auto_routing(q, eq, obs, selected, expected):
    route = select_manual(route_documents(q, eq, obs), selected)
    assert route.document_ids == expected and route.conflict == (not expected)


def test_manual_selection_never_overrides_existing_conflict():
    assert select_manual(route_documents("Explain G620", "SAN-LAB-2000"), PRIMARY).conflict


def ev(doc):
    return Evidence("A1", doc, "1", 1, "text", "Technical source", None, None, [], "retrieved")


def test_ui_selected_manual_limits_retrieval_and_citations_without_modifying_question():
    calls = []
    def retrieve(q, groups, *, document_ids):
        calls.append((q, groups, document_ids))
        return [ev(PRIMARY), ev(SECONDARY)]  # deliberately returns an out-of-scope element
    def synth(q, evidence, *_):
        assert q == "What are the specifications?"
        assert [e.document_id for e in evidence] == [SECONDARY]
        return AnswerOut(status="answered", answer="Technical source", citations=[Citation(document_id=SECONDARY, page=1, element_id="A1")])
    graph = build_graph(Deps(retrieve, synth, document_router=route_documents), AgentConfig(max_retries=0))
    out = run_agent(graph, "What are the specifications?", USER, manual_id=SECONDARY)
    assert out["final"].status == "answered" and out["document_ids"] == [SECONDARY]
    assert calls == [("What are the specifications?", USER["groups"], [SECONDARY])]
    assert {c.document_id for c in out["final"].citations} == {SECONDARY}


def test_selected_manual_does_not_fallback_and_safety_still_wins():
    graph = build_graph(Deps(lambda q, g, **kw: [ev(PRIMARY)], lambda *a: pytest.fail("must not synthesize"),
                             document_router=route_documents), AgentConfig(max_retries=0))
    assert run_agent(graph, "Specifications?", USER, manual_id=SECONDARY)["final"].status == "insufficient_evidence"
    assert run_agent(graph, "AL-03", USER, manual_id=PRIMARY)["final"].status == "escalate"
    assert run_agent(graph, "Explain G620", USER, manual_id=SECONDARY)["final"].status == "needs_clarification"


def test_request_forwards_manual_to_graph_without_using_it_as_an_asset(monkeypatch, tmp_path):
    from MantiClone.agent.audit import AuditLog
    out = {"final": AnswerOut(status="insufficient_evidence", answer="x"), "trace": [], "llm_calls": 0, "evidence": []}
    seen = {}
    monkeypatch.setattr(support, "connect", lambda: nullcontext(None))
    monkeypatch.setattr(support, "build_agent", lambda *a, **kw: ("g", {"version": "v4"}, "m"))
    monkeypatch.setattr(support, "run_agent", lambda g, q, u, **kw: seen.update(q=q, **kw) or out)
    support.run_request("Specifications?", USER, AuditLog(tmp_path / "a.jsonl"), manual_id=SECONDARY)
    assert seen == {"q": "Specifications?", "image": None, "equipment_id": None, "manual_id": SECONDARY}


def test_list_tickets_is_read_only_and_returns_all_statuses_and_assets():
    rows = [("INC-200", "BROCADE-G620-01", None, "Title", "Desc", "closed", date(2026, 12, 5), "tech"),
            ("INC-104", "SAN-LAB-2000", "Fabric A", "Title", "Desc", "monitoring", date(2026, 9, 18), None)]
    conn = Conn(rows)
    token = mint_auth_token(USER["id"], USER["groups"], SECRET)
    result = tickets.list_tickets(conn, SECRET, token)
    assert [t["ticket_id"] for t in result] == ["INC-200", "INC-104"]
    assert result[0]["opened_on"] == "2026-12-05" and result[0]["status"] == "closed"
    sql, params = conn.calls[0]
    assert sql.startswith("SELECT ") and "FROM maint_tickets ORDER BY opened_on DESC" in sql and not params
    assert "idempotency_key" not in sql and "content_hash" not in sql


@pytest.mark.parametrize("token,exception", [(mint_auth_token(GUEST["id"], GUEST["groups"], SECRET), tickets.PermissionDenied),
                                             ("garbage", AuthError), (mint_auth_token("tech", ["maintenance"], SECRET, ttl=0, now=0), AuthError)])
def test_ticket_listing_authorizes_before_query(token, exception):
    conn = Conn()
    with pytest.raises(exception):
        tickets.list_tickets(conn, SECRET, token, now=1 if exception is tickets.PermissionDenied else None)
    assert not conn.calls


def test_dashboard_reader_authenticates_user_and_denies_guests_before_connecting(monkeypatch):
    conn = Conn()
    calls = []
    monkeypatch.setattr(support, "secret_from_env", lambda: SECRET)
    monkeypatch.setattr(support, "connect", lambda: calls.append(1) or nullcontext(conn))
    assert support.ticket_catalog(USER) == [] and len(calls) == 1
    for user in (GUEST, {"groups": ["maintenance"]}, {"id": "tech", "groups": "maintenance"}):
        assert not support.may_read_tickets(user)
        with pytest.raises(PermissionError):
            support.ticket_catalog(user)
    assert len(calls) == 1 and len(conn.calls) == 1


def test_dashboard_listing_on_real_ticket_database(ticket_db_url):
    """Read-only test of actual SQL and seeded history, never production DB."""
    import psycopg
    with psycopg.connect(ticket_db_url) as conn:
        token = mint_auth_token(USER["id"], USER["groups"], SECRET)
        rows = tickets.list_tickets(conn, SECRET, token)
        assert {"INC-104", "INC-117", "INC-125", "INC-130"} <= {r["ticket_id"] for r in rows}
        assert [(r["opened_on"], r["ticket_id"]) for r in rows] == sorted(
            ((r["opened_on"], r["ticket_id"]) for r in rows), reverse=True)
        assert all("description" in r and "equipment_id" in r for r in rows)
        with pytest.raises(tickets.PermissionDenied):
            tickets.list_tickets(conn, SECRET, mint_auth_token(GUEST["id"], GUEST["groups"], SECRET))
