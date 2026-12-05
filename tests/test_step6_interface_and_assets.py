"""Interface logic, safe rendering and Brocade MCP targeting without live writes."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from MantiClone.agent import app_support as app
from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.agent.mcp_client import proposal_is_safe
from MantiClone.agent.safe_markdown import markdown_allowed, render_answer
from MantiClone.equipment import asset_id, resolve_asset
from MantiClone.generation.schema import AnswerOut, Citation, ProposedTicket
from MantiClone.retrieval.evidence import Evidence
from MantiClone.retrieval.scope import PRIMARY, SECONDARY, route_documents
from MantiClone.mcp_server.tickets import _check_equipment, _check_text

EQ = "BROCADE-G620-01"
USER = {"id": "tech", "groups": ["maintenance"]}
CITE = Citation(document_id=PRIMARY, page=13, element_id="p13-s1")
EV = Evidence("p13-s1", PRIMARY, "r1", 13, "text", "A test passage", None, None, [], "r")


@pytest.mark.parametrize("text", [
    "| LED | Meaning |\n|---|---|\n| Green | Normal |",
    "**Power:** 1.93 A at 100 VAC",
    "## Installation\n- Rack clearance\n- Airflow",
    "1. Check the ports.\n2. Record the result.",
    "**Température** : 40 °C【p20-tab1-r2】",
])
def test_safe_formats_render(text):
    calls = []
    st = SimpleNamespace(markdown=lambda value, **kw: calls.append((value, kw)), text=lambda value: pytest.fail("safe format lost"))
    assert markdown_allowed(text)
    render_answer(st, text)
    assert calls == [(text, {"unsafe_allow_html": False})]


@pytest.mark.parametrize("payload", [
    "![pixel](https://example.invalid/pixel)",
    "[click](javascript:alert(1))",
    "[click][ref]\n[ref]: https://example.invalid/",
    "<img src='https://example.invalid/pixel'>",
    "**Go** to https://example.invalid",
    "**Go** to www.example.invalid",
    "**Address**: user@example.invalid",
    "**URL**: //example.invalid/a",
    "**URL**: data:text/html;base64,abcd",
    "**Host**: example。invalid",
    "**Host**: 127.0.0.1",
    "**Text**: &#60;img&#62;",
    "**Escape**: \\[link\\](example.invalid)",
    "**Hidden**: \u202eabc",
    "**Fullwidth**: ［link］(evil)",
])
def test_untrusted_links_and_markup_fall_back_to_unchanged_text(payload):
    calls = []
    st = SimpleNamespace(markdown=lambda *a, **kw: pytest.fail("unsafe content reached markdown"), text=calls.append)
    assert not markdown_allowed(payload)
    render_answer(st, payload)
    assert calls == [payload]


def test_brocade_asset_validates_but_model_and_manual_ids_do_not():
    for eq in (EQ, "G620-01", "SW-G620-01", "SAN-LAB-2000"):
        assert ProposedTicket(equipment_id=eq.lower(), title="t", description="d").equipment_id == eq
        _check_equipment(eq)
    for eq in ("G620", "Brocade G620", PRIMARY, SECONDARY, EQ + ";DROP", "G620-" + "A" * 40):
        assert asset_id(eq) is None
        with pytest.raises(ValidationError):
            ProposedTicket(equipment_id=eq, title="t", description="d")


def test_operator_asset_resolution_never_defaults_to_model_or_unverified_photo():
    assert resolve_asset(f"Issue on {EQ}") == EQ
    assert resolve_asset("Question about G620", EQ.lower()) == EQ
    assert resolve_asset("Compare G620", "G620") is None
    assert resolve_asset("Question about G620") is None
    assert resolve_asset(f"Compare {EQ} and BROCADE-G620-02") is None
    assert resolve_asset(f"Issue on {EQ}", "BROCADE-G620-02") is None


def _answer():
    return AnswerOut(status="answered", answer="Supported", citations=[CITE])


def result(eq=EQ, status="answered", docs=None, citations=None):
    cits = [CITE] if citations is None else citations
    if status not in {"answered", "partial"}:
        cits = []
    final = AnswerOut(status=status, answer="draft", citations=cits,
                      uncertainties=["missing"] if status == "partial" else [],
                      clarification_question="Which asset?" if status == "needs_clarification" else None)
    return {"request_id": "request-1", "question": "Issue on G620", "out": {"final": final, "equipment_id": eq,
                   "document_ids": docs or [PRIMARY], "tickets": [], "observations": {"alarm_code": "AL-01"}}}


def test_brocade_mcp_enrichment_uses_explicit_asset_in_primary_scope():
    called = []
    graph = build_graph(Deps(lambda q, g, **kw: [EV], lambda *a: _answer(), document_router=route_documents,
                             fetch_tickets=lambda eq, user: called.append((eq, user)) or []), AgentConfig())
    for question, explicit in ((f"What is the status of {EQ}?", None), ("Explain G620", EQ.lower())):
        out = run_agent(graph, question, USER, equipment_id=explicit)
        assert out["final"].status == "answered" and out["equipment_id"] == EQ and out["document_ids"] == [PRIMARY]
    assert called == [(EQ, USER), (EQ, USER)]


def test_mcp_does_not_pick_one_of_multiple_assets_or_trust_photo_only():
    called = []
    graph = build_graph(Deps(lambda q, g, **kw: [EV], lambda *a: _answer(), document_router=route_documents,
                             fetch_tickets=lambda eq, user: called.append(eq) or []), AgentConfig())
    for q, eq, obs in [("Explain G620", None, {"equipment_id": EQ}),
                       ("Explain G620", "G620", None), (f"Compare {EQ} and G620-02", None, None),
                       (f"Explain {EQ}", "G620-02", None)]:
        out = run_agent(graph, q, USER, observations=obs, equipment_id=eq)
        assert out.get("equipment_id") is None
    assert not called


def test_prefilled_brocade_ticket_is_fact_based_and_not_san_specific():
    draft = app.draft_for(result(), USER)
    assert draft.equipment_id == EQ and "AL-01" not in draft.description and "AL-01" not in draft.title
    assert "p13-s1" in draft.description and PRIMARY in draft.description
    assert not proposal_is_safe(draft, None) and not proposal_is_safe(draft, "G620-02")
    assert proposal_is_safe(draft, EQ)


@pytest.mark.parametrize("status", ["partial", "failed", "refused", "escalate", "needs_clarification", "insufficient_evidence"])
def test_noncomplete_answers_cannot_be_reviewed(status):
    assert app.draft_for(result(status=status), USER) is None
    with pytest.raises(ValueError):
        app.review_ticket(result(status=status), USER, "t", "d")


def test_mixed_document_or_wrong_asset_cannot_be_reviewed():
    assert app.draft_for(result(docs=[PRIMARY, SECONDARY]), USER) is None
    assert app.draft_for(result(eq="SAN-LAB-2000"), USER) is None
    assert app.draft_for(result(eq="G620"), USER) is None
    assert app.draft_for(result(citations=[Citation(document_id=SECONDARY, page=1, element_id="E1")]), USER) is None


class Audit:
    def __init__(self):
        self.events = []

    def log_event(self, name, user, **fields):
        self.events.append((name, fields))


def test_review_snapshot_and_exact_edited_text_bound_to_approval():
    r, audit, calls = result(), Audit(), []
    review = app.review_ticket(r, USER, "New title", "  exact description\nwith a second line  ")
    assert not audit.events and not calls
    reply = app.approve_review(review, r, USER, audit,
                               create=lambda **kw: calls.append(kw) or {"ticket_id": "INC-test"})
    assert reply["ticket_id"] == "INC-test"
    assert calls == [dict(equipment_id=EQ, title=review.title, description=review.description, user_id="tech", groups=["maintenance"])]
    assert [name for name, _ in audit.events] == ["ticket_approved", "ticket_created"]
    assert "exact description" not in str(audit.events)


@pytest.mark.parametrize("change", ["title", "description", "sha", "request", "user", "groups", "asset", "status"])
def test_tampered_or_stale_review_never_calls_service(change):
    r, user, audit = result(), USER.copy(), Audit()
    review = app.review_ticket(r, user, "title", "desc")
    if change in ("title", "description", "sha"):
        review = replace(review, **{change: "modified"})
    elif change == "request":
        r["request_id"] = "request-2"
    elif change == "user":
        user = {**user, "id": "someone-else"}
    elif change == "groups":
        user = {**user, "groups": ["guest"]}
    elif change == "asset":
        r["out"]["equipment_id"] = "G620-02"
    elif change == "status":
        r = result(status="partial")
    with pytest.raises((ValueError, PermissionError)):
        app.approve_review(review, r, user, audit, create=lambda **kw: pytest.fail("creation must be blocked"))
    assert not audit.events


def test_permission_enforced_even_at_direct_approval_boundary():
    r = result()
    user = {"id": "guest", "groups": ["visiteur"]}
    assert app.draft_for(r, user) is None
    draft = app.draft_for(r, USER)
    with pytest.raises(PermissionError):
        app.approve_ticket(draft, app.content_sha(draft), user, Audit(), "request-1", create=lambda **kw: pytest.fail("denied"))


@pytest.mark.parametrize("title,desc", [(" ", "ok"), ("ok", "  "), ("title\u202e", "desc"), ("ok", "hidden\u200btext"), ("ok", "a\x00b")])
def test_edit_rejects_blank_or_hidden_content(title, desc):
    with pytest.raises(ValidationError):
        app.review_ticket(result(), USER, title, desc)
    if title.strip() and desc.strip():
        with pytest.raises(ValueError):
            _check_text(title, desc)


def test_malformed_mcp_response_does_not_claim_ticket_creation():
    r, audit = result(), Audit()
    review = app.review_ticket(r, USER, "title", "desc")
    with pytest.raises(RuntimeError, match="confirm"):
        app.approve_review(review, r, USER, audit, create=lambda **kw: {})
    assert [name for name, _ in audit.events] == ["ticket_approved", "ticket_failed"]


def test_approval_uses_checked_copy_even_if_original_draft_changes_during_audit():
    original = app.draft_for(result(), USER)
    expected = original.description
    calls = []
    class MutatingAudit(Audit):
        def log_event(self, name, user, **fields):
            super().log_event(name, user, **fields)
            if name == "ticket_approved":
                original.description = "changed after validation"
    app.approve_ticket(original, app.content_sha(original), USER, MutatingAudit(), "request-1",
                       create=lambda **kw: calls.append(kw) or {"ticket_id": "INC-test"})
    assert calls[0]["description"] == expected


def test_no_ticket_without_actual_citations_and_group_membership():
    r = result()
    r["out"]["final"].citations = []
    assert app.draft_for(r, USER) is None
    assert not app.may_create_ticket({"id": "guest", "groups": "not-maintenance"})
