"""Assign a physical asset after documentary chat, without changing the audited answer."""
from dataclasses import replace

import pytest

from MantiClone.agent import app_support as support
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.retrieval.scope import PRIMARY, SECONDARY

USER = {"id": "tech", "groups": ["maintenance"]}
GUEST = {"id": "guest", "groups": ["visiteur"]}
EQ = "BROCADE-G620-01"


def result(doc=PRIMARY, *, status="answered", eq=None, question="What are the requirements?"):
    return {"request_id": "r1", "question": question, "out": {
        "equipment_id": eq, "document_ids": [doc], "tickets": [{"ticket_id": "INC-104"}],
        "final": AnswerOut(status=status, answer="Source-based response",
                           citations=[Citation(document_id=doc, page=1, element_id="p1-s1")],
                           uncertainties=["Missing information"] if status == "partial" else [])}}


@pytest.mark.parametrize("doc,eq", [(PRIMARY, EQ), (SECONDARY, "SAN-LAB-2000")])
def test_assign_asset_to_ticket_only_copy(doc, eq):
    r = result(doc)
    assert support.ticket_document(r, USER) == doc
    assert support.draft_for(r, USER) is None
    bound = support.bind_ticket_asset(r, USER, eq.lower())
    assert bound is not r and bound["out"] is not r["out"]
    assert bound["request_id"] == r["request_id"] and bound["out"]["final"] is r["out"]["final"]
    assert r["out"]["equipment_id"] is None and r["out"]["tickets"] == [{"ticket_id": "INC-104"}]
    draft = support.draft_for(bound, USER)
    assert draft.equipment_id == eq and "INC-104" not in draft.description
    assert doc in draft.description


@pytest.mark.parametrize("eq", ["", "G620", PRIMARY, SECONDARY, "SAN-LAB-2000", "SW-123", "BAD!", "BROCADE-G620-01;DROP"])
def test_unbound_brocade_answer_rejects_model_manual_wrong_family_and_invalid_ids(eq):
    assert support.bind_ticket_asset(result(), USER, eq) is None


def test_no_override_of_already_identified_asset_or_conflicting_question():
    r = result(eq=EQ)
    assert support.bind_ticket_asset(r, USER, "BROCADE-G620-02") is None
    assert support.bind_ticket_asset(result(question="Issue on BROCADE-G620-02"), USER, EQ) is None
    assert support.bind_ticket_asset(result(question=f"Compare {EQ} and BROCADE-G620-02"), USER, EQ) is None
    assert "INC-104" in support.draft_for(support.bind_ticket_asset(r, USER, EQ), USER).description


@pytest.mark.parametrize("status", ["partial", "failed", "refused", "escalate", "insufficient_evidence"])
def test_requires_complete_answer(status):
    assert support.ticket_document(result(status=status), USER) is None
    assert support.bind_ticket_asset(result(status=status), USER, EQ) is None


def test_binding_denies_guests_mixed_documents_and_absent_citations():
    r = result()
    assert support.bind_ticket_asset(r, GUEST, EQ) is None
    r["out"]["document_ids"].append(SECONDARY)
    assert support.bind_ticket_asset(r, USER, EQ) is None
    r = result()
    r["out"]["final"].citations = []
    assert support.bind_ticket_asset(r, USER, EQ) is None


def test_review_and_approval_require_exact_bound_asset():
    class Audit:
        def log_event(self, *a, **kw):
            pass

    r = result()
    bound = support.bind_ticket_asset(r, USER, EQ)
    review = support.review_ticket(bound, USER, "Reviewed title", "Reviewed description")
    calls = []
    create = lambda **kw: calls.append(kw) or {"ticket_id": "INC-TEST"}
    for wrong in (r, support.bind_ticket_asset(r, USER, "BROCADE-G620-02")):
        with pytest.raises(ValueError):
            support.approve_review(review, wrong, USER, Audit(), create=create)
    with pytest.raises(ValueError):
        support.approve_review(replace(review, description="changed"), bound, USER, Audit(), create=create)
    assert not calls
    support.approve_review(review, bound, USER, Audit(), create=create)
    assert calls == [{"equipment_id": EQ, "title": review.title, "description": review.description,
                      "user_id": USER["id"], "groups": USER["groups"]}]
