"""Offline policy contracts; no provider, database or LangGraph needed."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
from MantiClone.agent.multiagent_policy import (add_semantic_query, audit_metadata,
    next_after_semantic, route_update, semantic_ticket_intent, semantic_text_request)
from MantiClone.retrieval.scope import PRIMARY as B, SECONDARY as S
from providers.semantic_router import Decision


def state(**kw):
    return {"question": "Je constate une panne", "user": {"id": "tech", "groups": ["maintenance"]},
            "llm_calls": 0, "deadline": 100., "document_ids": [B], "document_route": "primary default", **kw}


def decision(**kw):
    return replace(Decision("routed", "incident", (S,), ("chemin FC",),
                            "validated_classifier_output", "semantic", True, .1, 20, 10), **kw)


def run(d=None, s=None, **kw):
    return route_update(s or state(), lambda *args, **kwargs: d or decision(), clock=lambda: 10., **kw)


def test_valid_route_counts_attempt_and_selects_only_validated_scope():
    out = run()
    assert out["document_ids"] == [S] and out["semantic_intent"] == "incident"
    assert out["llm_calls"] == 1 and out["semantic_attempted"]
    assert out["semantic_input_count"] == 20 and out["semantic_output_count"] == 10
    assert next_after_semantic(out) == "retrieve"
    assert semantic_ticket_intent(out) is True


@pytest.mark.parametrize("status,node", [("clarify","clarify"),("escalate","escalate"),
    ("denied","refuse"),("out_of_scope","abstain"),("failed","abstain")])
def test_nonrouted_decision_stops_before_retrieval(status,node):
    d=decision(status=status,document_ids=(),search_terms=())
    out=run(d)
    assert not out["document_ids"] and not out["semantic_terms"]
    assert next_after_semantic(out)==node and semantic_ticket_intent(out) is False
    if status=="failed": assert out["retrieval_error"]=="semantic_router_failed"
    if status in ("clarify","escalate"): assert out["triage"]["kind"]==status


@pytest.mark.parametrize("docs", [(), (B,S), (S,S), ("UNKNOWN",)])
def test_rejects_invalid_or_widened_scope(docs):
    out=run(decision(document_ids=docs))
    assert out["semantic_status"]=="failed" and out["document_ids"]==[]


def test_explicit_manual_cannot_be_overridden():
    s=state(document_route="operator-selected manual",manual_id=B)
    assert run(s=s)["semantic_status"]=="failed"
    assert run(decision(document_ids=(B,)),s=s)["document_ids"]==[B]


def test_explicit_two_manual_comparison_preserved():
    s=state(document_route="explicit multi-document question",document_ids=[B,S])
    out=run(decision(intent="comparison",document_ids=(B,S)),s=s)
    assert out["document_ids"]==[B,S] and not semantic_ticket_intent(out)


@pytest.mark.parametrize("kw",[{"status":"magic"},{"intent":"other"},{"reason":"private error"},
    {"search_terms":()},{"search_terms":("x\ny",)},{"search_terms":("x"*61,)},{"classifier_attempted":False},
    {"status":"clarify"}])
def test_bad_decision_fails_closed(kw):
    out=run(decision(**kw))
    assert out["semantic_status"]=="failed" and out["semantic_reason"]=="invalid_classifier_output"
    assert not out["document_ids"] and not out["semantic_terms"]


@pytest.mark.parametrize("s,kw",[(state(deadline=0.),{}),(state(),{"budget_error":"limit"}),
    (state(user={"groups":["maintenance"]}),{}),(state(image=b"x"),{}),
    (state(observations={"alarm_code":"AL-01"}),{})])
def test_invalid_or_exhausted_state_makes_no_classifier_call(s,kw):
    def forbidden(*a,**k): pytest.fail("must not call")
    out=route_update(s,forbidden,clock=lambda:10.,**kw)
    assert out["semantic_status"]=="failed" and out["llm_calls"]==0 and not out["semantic_attempted"]


def test_exception_is_sanitized_and_charged():
    def bad(*a,**k): raise RuntimeError("private secret")
    out=route_update(state(),bad,clock=lambda:10.)
    assert out["semantic_status"]=="failed" and out["llm_calls"]==1
    assert "private" not in repr(out)


def test_timeout_after_call_stops_before_retrieval():
    times=iter([10., 101., 102.])
    out=route_update(state(),lambda *a,**k: decision(),clock=lambda:next(times))
    assert out["semantic_status"]=="failed" and out["llm_calls"]==1


def test_passes_original_question_identity_and_locked_inputs():
    s=state(manual_id=S,equipment_id="SAN-LAB-2000",document_route="operator-selected manual",document_ids=[S])
    def classify(q,u,**kw):
        assert q==s["question"] and u==s["user"] and kw=={"manual_id":S,"equipment_id":"SAN-LAB-2000"}
        return decision()
    assert route_update(s,classify,clock=lambda:10.)["document_ids"]==[S]


@pytest.mark.parametrize("intent,expected", [("lookup",False),("comparison",False),("incident",True),("ticket_request",True)])
def test_ticket_intent_advisory_only(intent,expected):
    assert semantic_ticket_intent(run(decision(intent=intent))) is expected


@pytest.mark.parametrize("out", [{},{"semantic_status":"not_applicable"}])
def test_legacy_ticket_path_unchanged(out): assert semantic_ticket_intent(out) is None


def test_search_hint_never_replaces_question():
    s={**state(),**run()}
    assert add_semantic_query(("original",),s,safe_text=lambda _:True)==("chemin FC","original")
    assert add_semantic_query(("facet","original"),s,safe_text=lambda _:True)==("facet","original")
    assert add_semantic_query(("original",),s,safe_text=lambda _:False)==("original",)
    assert add_semantic_query(("chemin FC",),s,safe_text=lambda _:True)==("chemin FC",)


@pytest.mark.parametrize("kw", [{"image":b"a"},{"observations":{"color":"orange"}},{"document_ids":[B,S]},
                                {"semantic_status":"failed"},{"semantic_terms":[]}])
def test_no_extra_query_for_noneligible_request(kw):
    s={**state(),**run(),**kw}
    assert add_semantic_query(("original",),s,safe_text=lambda _:True)==("original",)


def test_audit_contains_no_raw_query_or_terms():
    out=run()
    meta=audit_metadata(out)
    assert meta["router_status"]=="routed" and meta["router_documents"]==[S]
    assert meta["router_input_count"]==20 and "chemin FC" not in repr(meta)
