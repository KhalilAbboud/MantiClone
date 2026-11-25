"""Photo analysis, clarification on unreadable photos, and hard-stop escalation (all with scripted models)."""
import pytest

from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent, triage
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.retrieval.evidence import Evidence

USER = {"id": "u1", "groups": ["maintenance"]}
EV = [Evidence("AL-01", "SAN-MAN-001", "1.1", 5, "table_row", "AL-01 | Orange | Chemin FC degrade", None, None,
               [], "retrieved #1")]
ANSWER = AnswerOut(status="answered", answer="Chemin FC dégradé.", citations=[
    Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")])
PHOTO = b"fake-image-bytes"


class Fake:
    def __init__(self, observations=None, analyze_error=None, evidence=EV):
        self.observations, self.analyze_error, self.evidence = observations, analyze_error, evidence
        self.analyze_calls, self.queries, self.synth_obs = 0, [], []

    def analyze(self, image):
        self.analyze_calls += 1
        assert image == PHOTO
        if self.analyze_error:
            raise self.analyze_error
        return self.observations

    def retrieve(self, query, groups):
        self.queries.append(query)
        return self.evidence

    def synthesize(self, question, evidence, observations, feedback):
        self.synth_obs.append(observations)
        return ANSWER

    def graph(self, **cfg):
        return build_graph(Deps(self.retrieve, self.synthesize, self.analyze), AgentConfig(**cfg))


READABLE = {"readable": True, "alarm_code": "AL-01", "led_colors": ["orange"], "visible_text": ["AL-01"]}


def test_photo_observations_feed_the_gate_retrieval_and_the_answer():
    f = Fake(READABLE)
    out = run_agent(f.graph(), "Voici une photo du panneau. Que signifie ce voyant orange ?", USER, image=PHOTO)
    assert out["final"].status == "answered"
    assert out["trace"] == ["authz", "analyze_image", "gate", "retrieve", "photo_gate", "synthesize", "verify", "respond"]
    assert out["llm_calls"] == 2  # the photo analysis counts against the budget
    assert f.queries[0].endswith("AL-01")  # the code read on the photo reaches the search
    assert f.synth_obs[0]["alarm_code"] == "AL-01"  # and the answer step, labelled as unverified in its prompt


def test_a_led_in_the_photo_without_a_readable_code_still_asks_for_clarification():
    f = Fake({"readable": True, "alarm_code": None, "led_colors": ["orange"], "visible_text": []})
    out = run_agent(f.graph(), "Que signifie ce voyant orange ?", USER, image=PHOTO)
    assert out["final"].status == "needs_clarification" and f.queries == []
    assert out["trace"] == ["authz", "analyze_image", "gate", "clarify"]


def test_an_image_with_no_readable_text_is_still_searched_for_then_the_user_is_asked():
    f = Fake({"readable": False, "visible_text": [], "led_colors": [], "alarm_code": None})
    out = run_agent(f.graph(), "Que signifie AL-01 ?", USER, image=PHOTO)
    assert out["final"].status == "needs_clarification" and "lire de texte" in out["final"].clarification_question
    assert len(f.queries) == 1 and out["llm_calls"] == 1  # retrieval ran; "unreadable" no longer stops before it
    assert out["trace"][-3:] == ["retrieve", "photo_gate", "clarify"]


def test_a_failed_photo_analysis_is_a_note_and_nothing_is_guessed_from_the_photo():
    out = run_agent(Fake(analyze_error=ConnectionError("ollama down")).graph(), "Que signifie AL-01 ?", USER, image=PHOTO)
    assert out["final"].status == "needs_clarification"  # no text could be read from the picture
    assert any("ConnectionError" in n for n in out["guard_notes"])


def test_without_a_photo_the_vision_model_is_never_called():
    f = Fake(READABLE)
    out = run_agent(f.graph(), "Que signifie AL-01 ?", USER)
    assert f.analyze_calls == 0 and "analyze_image" not in out["trace"] and out["llm_calls"] == 1


def test_the_photo_analysis_cannot_exceed_the_call_budget():
    f = Fake(READABLE)
    out = run_agent(f.graph(max_llm_calls=0), "Que signifie AL-01 ?", USER, image=PHOTO)
    assert f.analyze_calls == 0 and out["final"].status == "needs_clarification" and out["llm_calls"] == 0


@pytest.mark.parametrize("question,obs", [
    ("Que faire pour AL-03 ?", None),
    ("Que signifie ce voyant rouge ?", {"readable": True, "alarm_code": "AL-03", "visible_text": ["AL-03"]}),
    ("Un volume est indisponible, que faire ?", None),
    ("Le volume VOL-DB est devenu indisponible.", None),
    ("Quelle est la cause de l'indisponibilité du volume ?", None),
    ("Nous avons une perte d'accès aux volumes.", None),
    ("Risque pour l'intégrité des données ?", None),
])
def test_hard_stops_escalate_without_retrieval_or_model_calls(question, obs):
    f = Fake(READABLE)
    out = run_agent(f.graph(), question, USER, obs)
    assert out["final"].status == "escalate" and "technicien habilité" in out["final"].answer
    assert f.queries == [] and f.synth_obs == [] and out["llm_calls"] == 0
    assert out["trace"] == ["authz", "gate", "escalate"]


def test_escalation_wins_over_an_unreadable_photo():
    assert triage("Que faire pour AL-03 ?", {"readable": False})["kind"] == "escalate"


def test_ordinary_questions_are_not_escalated():
    for q in ["Quel est le sens de AL-01 ?", "Quelle alerte touche la capacité ?", "Que signifie MPIO ?",
              "Quel volume est le plus proche de la saturation ?", "Le disque B03 a-t-il un antécédent ?"]:
        assert triage(q, None) is None
