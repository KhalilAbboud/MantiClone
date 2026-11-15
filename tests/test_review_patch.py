"""Review patch: triage cannot be bypassed, control characters, context overflow, citations to unseen sources."""
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from MantiClone.agent.graph import AgentConfig, Deps, alarm_codes, build_graph, run_agent, triage
from MantiClone.generation.schema import AnswerOut, Citation, ProposedTicket
from MantiClone.generation.synthesize import MAX_SOURCE_CHARS, PromptTooLong, make_synthesize_fn, shown_evidence
from MantiClone.generation.vision import PhotoObservations, clean_observations
from MantiClone.mcp_server import tickets
from MantiClone.mcp_server.auth import mint_approval_token, mint_auth_token
from MantiClone.retrieval.evidence import Evidence

USER = {"id": "u1", "groups": ["maintenance"]}


def ev(eid, text="x", page=5):
    return Evidence(eid, "SAN-MAN-001", "1.1", page, "text", text, None, None, [], "retrieved #1")


# ---- triage ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("q", ["Que faire pour AL03 ?", "alarme AL 03 ?", "al_03 allumé", "AL-03 ?"])
def test_al03_is_escalated_whatever_its_spelling(q):
    assert triage(q, None)["kind"] == "escalate"


def test_a_photo_code_cannot_hide_al03_typed_in_the_question():
    obs = {"readable": True, "alarm_code": "AL-01", "led_colors": [], "visible_text": ["AL-01"]}
    t = triage("Le panneau montre AL-03, que faire ?", obs)
    assert t["kind"] == "escalate" and "volume indisponible" in t["message"] and "contradictoires" not in t["message"]


def test_conflicting_codes_between_photo_and_question_escalate():
    obs = {"readable": True, "alarm_code": "AL-01", "led_colors": [], "visible_text": ["AL-01"]}
    t = triage("Que signifie AL-02 ?", obs)
    assert t["kind"] == "escalate" and "contradictoires" in t["message"]


def test_matching_or_multiple_codes_are_not_a_conflict():
    obs = {"readable": True, "alarm_code": "AL-01", "led_colors": [], "visible_text": ["AL-01"]}
    assert triage("Que signifie AL-01 ?", obs) is None
    assert triage("Différence entre AL-01 et AL-02 ?", None) is None
    assert triage("Différence entre AL-01 et AL-02 ?", obs) is None  # AL-01 is among the question's codes


def test_alarm_codes_normalises():
    assert alarm_codes("AL03 et al 04, AL_05, AL-06") == {"al-03", "al-04", "al-05", "al-06"}
    assert alarm_codes(None) == set() and alarm_codes(12) == set()


def test_graph_never_retrieves_when_photo_and_question_disagree_on_al03():
    calls = []
    deps = Deps(lambda q, g: calls.append(q) or [ev("AL-01")], lambda *a: pytest.fail("no model call"),
                lambda img: {"readable": True, "alarm_code": "AL-01", "led_colors": [], "visible_text": ["AL-01"]})
    out = run_agent(build_graph(deps, AgentConfig()), "Voici AL-03 sur le panneau", USER, image=b"x")
    assert out["final"].status == "escalate" and calls == [] and out["trace"][-1] == "escalate"


# ---- photo code must be a whole token --------------------------------------------------------------------------
def test_alarm_code_must_not_be_a_prefix_of_a_longer_transcribed_token():
    mk = lambda txt: clean_observations(PhotoObservations(visible_text=[txt], alarm_code="AL-01", readable=True))
    assert mk("AL-013")["alarm_code"] is None
    assert mk("code AL-01 orange")["alarm_code"] == "AL-01"


# ---- control characters in tickets -----------------------------------------------------------------------------
@pytest.mark.parametrize("title,desc", [("Titre\x1b[2J", "ok"), ("Titre\nsuite", "ok"), ("Titre", "a\x00b"),
                                        ("Titre", "x\x1b[31mrouge"), ("Titre", "a\x7fb")])
def test_proposed_ticket_rejects_control_characters(title, desc):
    with pytest.raises(ValidationError):
        ProposedTicket(equipment_id="SAN-LAB-2000", title=title, description=desc)


def test_description_may_keep_newlines_and_tabs():
    t = ProposedTicket(equipment_id="SAN-LAB-2000", title="Alerte AL-01", description="ligne 1\n\tligne 2")
    assert "\n" in t.description


def test_server_rejects_control_characters_before_touching_the_database():
    secret = b"unit-test-secret-0123456789"
    auth = mint_auth_token("tech1", ["maintenance"], secret)
    title = "Alerte\x1b[2J"
    appr = mint_approval_token("tech1", "SAN-LAB-2000", title, "desc", secret)
    with pytest.raises(ValueError, match="control"):
        tickets.create_ticket(None, secret, auth, "SAN-LAB-2000", title, "desc", appr)  # conn=None: must not be used
    with pytest.raises(ValueError, match="control"):
        tickets._check_text("ok", "a\rb")
    tickets._check_text("ok", "a\nb\tc")


# ---- context overflow ------------------------------------------------------------------------------------------
class Client:
    def __init__(self, used):
        self.used = used

    def chat(self, **kw):
        good = json.dumps({"status": "answered", "answer": "ok", "citations": [
            {"document_id": "SAN-MAN-001", "page": 5, "element_id": "AL-01"}]})
        return SimpleNamespace(message=SimpleNamespace(content=good), prompt_eval_count=self.used)


def test_prompt_filling_the_context_is_reported_not_answered():
    synth = lambda used: make_synthesize_fn(Client(used), "m", {"system": "s"})("q", [ev("AL-01")], None, None)
    assert synth(2000).status == "answered"
    with pytest.raises(PromptTooLong):
        synth(3500)  # 3500 + 700 > 4096


def test_context_overflow_abstains_without_burning_a_retry():
    calls = []

    def synth(*a):
        calls.append(1)
        raise PromptTooLong("x")

    out = run_agent(build_graph(Deps(lambda q, g: [ev("AL-01")], synth), AgentConfig()), "Que signifie MPIO ?", USER)
    assert len(calls) == 1 and "retry" not in out["trace"]
    assert out["final"].status == "insufficient_evidence" and "contexte saturé" in out["final"].uncertainties[0]


# ---- citations to sources the model never saw ------------------------------------------------------------------
def test_a_citation_to_a_source_cut_from_the_prompt_is_invalid():
    big = [ev("A-1", "x" * (MAX_SOURCE_CHARS + 500)), ev("HIDDEN", "secret fact")]
    assert [e.element_id for e in shown_evidence(big)] == ["A-1"]  # HIDDEN does not fit
    draft = AnswerOut(status="answered", answer="fait", citations=[Citation(
        document_id="SAN-MAN-001", page=5, element_id="HIDDEN")])
    out = run_agent(build_graph(Deps(lambda q, g: big, lambda *a: draft), AgentConfig()), "Question ?", USER)
    assert out["final"].status == "insufficient_evidence"  # invalid twice -> abstain
