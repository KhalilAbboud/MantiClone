"""Regression for R08: a proposed semantic scope is not confirmed equipment."""
import json
from types import ModuleType, SimpleNamespace
import sys

import pytest
from providers import semantic_router as router
from MantiClone.retrieval.scope import PRIMARY as B, SECONDARY as S

USER = {"id": "tech-test", "groups": ["maintenance"]}


def classify(question, *, doc=B, intent="incident", action="select", **kwargs):
    reply = SimpleNamespace(
        message=SimpleNamespace(content=json.dumps(dict(intent=intent, action=action,
            document_ids=[doc] if action == "select" else [],
            search_terms=["LED"] if action == "select" else []))),
        finish_reason="stop", usage={"prompt_tokens": 100, "completion_tokens": 20})
    return router.classify(question, USER, catalog=lambda u: {B: "B", S: "S"},
                           stop=lambda q: None, call=lambda *a: reply, **kwargs)


@pytest.mark.parametrize("doc", [B, S])
@pytest.mark.parametrize("intent", ["incident", "lookup", "ticket_request"])
def test_guessed_scope_does_not_count_as_confirmed(doc, intent):
    def clarify(question, scope):
        assert question == "Je vois un voyant orange. Que faire ?"
        assert scope.document_ids == (doc,)
        assert scope.reason == "primary default"
        return {"kind": "clarify"}
    d = classify("Je vois un voyant orange. Que faire ?", doc=doc, intent=intent, led_guard=clarify)
    assert (d.status, d.intent, d.reason) == ("clarify", intent, "led_clarification_required")
    assert not d.document_ids and not d.search_terms and not d.ticket_candidate
    assert d.classifier_attempted and d.prompt_tokens == 100 and d.completion_tokens == 20


@pytest.mark.parametrize("question,doc,kwargs,reason", [
    ("Brocade G620 port LED", B, {}, "named manual"),
    ("port LED", B, {"manual_id": B}, "operator-selected manual"),
    ("AL01 voyant orange", S, {}, "legacy reference"),
    ("port LED", B, {"equipment_id": "G620-01"}, "operator equipment"),
])
def test_confirmed_scope_reason_preserved(question, doc, kwargs, reason):
    def allow(q, scope):
        assert q == question and scope.document_ids == (doc,) and scope.reason == reason
        return None
    d = classify(question, doc=doc, led_guard=allow, **kwargs)
    assert d.status == "routed" and d.document_ids == (doc,)


@pytest.mark.parametrize("action", ["clarify", "out_of_scope"])
def test_classifier_abstention_is_not_overridden(action):
    def forbidden(*args):
        pytest.fail("abstention needs no postflight")
    d = classify("uncertain", action=action, led_guard=forbidden)
    assert d.status == action and not d.document_ids and not d.ticket_candidate


def test_guard_error_never_routes_or_leaks_details():
    def bad(*args):
        raise RuntimeError("private database data")
    d = classify("question", led_guard=bad)
    assert d.status == "failed" and d.reason == "local_postflight_failed"
    assert not d.document_ids and not d.search_terms and not d.ticket_candidate
    assert "private" not in repr(d)


def test_default_calls_existing_policy_not_new_regex(monkeypatch):
    module = ModuleType("MantiClone.agent.safety")
    seen = []
    def guard(question, observations, scope):
        seen.append((question, observations, scope.reason))
        return {"kind":"clarify"}
    module.led_clarification = guard
    monkeypatch.setitem(sys.modules, module.__name__, module)
    d = classify("vague symptom")
    assert d.status == "clarify" and seen == [("vague symptom", None, "primary default")]


@pytest.mark.parametrize("question,doc,intent,expected", [
    ("Je vois un voyant orange. Que faire ?", B, "incident", "clarify"),
    ("My LED is amber. What should I do?", B, "incident", "clarify"),
    ("Je vois un voyant orange. Que faire ?", S, "lookup", "clarify"),
    ("Comparaison des voyants du Brocade G620 : alimentation et état système", B, "comparison", "routed"),
    ("Je vois un voyant orange et le code AL-01 sur le contrôleur A. Que faire ?", S, "incident", "routed"),
    ("Le chemin fibre de HBA1 de la maquette pédagogique est dégradé, on fait quoi ?", S, "incident", "routed"),
])
def test_real_production_led_policy(question, doc, intent, expected):
    # Uses the real safety module in MantiClone, not a model or a mock policy.
    d = classify(question, doc=doc, intent=intent)
    assert d.status == expected
    assert d.document_ids == ((doc,) if expected == "routed" else ())
    if expected == "clarify":
        assert d.reason == "led_clarification_required" and not d.ticket_candidate


def test_probe_case_selection_is_offline(capsys):
    from eval.check_semantic_router import main
    assert main(["--case", "R08", "--case", "R01"]) == 0
    assert "2 synthetic probes" in capsys.readouterr().out
