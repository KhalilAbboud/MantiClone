import os
import zlib

import numpy as np
import pytest

from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.retrieval.evidence import Evidence

USER = {"id": "u1", "groups": ["maintenance"]}
EV = [Evidence("AL-01", "SAN-MAN-001", "1.1", 5, "table_row", "AL-01 | Orange | Chemin FC degrade", None, None,
               [], "retrieved #1")]


def cite(eid="AL-01", page=5):
    return Citation(document_id="SAN-MAN-001", page=page, element_id=eid)


def answered(*cites):
    return AnswerOut(status="answered", answer="Chemin FC dégradé.", citations=list(cites))


class Fake:
    """Scripted model + retrieval that record how they were called."""

    def __init__(self, drafts=(), evidence=EV, clock=None):
        self.drafts, self.evidence, self.synth_calls, self.retrieve_calls = list(drafts), evidence, [], 0
        self.now = 0.0
        self.clock = clock or (lambda: self.now)

    def retrieve(self, question, groups):
        self.retrieve_calls += 1
        return self.evidence

    def synthesize(self, question, evidence, observations, feedback):
        self.synth_calls.append(feedback)
        d = self.drafts.pop(0)
        if isinstance(d, Exception):
            raise d
        return d

    def graph(self, **cfg):
        return build_graph(Deps(self.retrieve, self.synthesize, clock=self.clock), AgentConfig(**cfg))


def test_normal_answer():
    f = Fake([answered(cite())])
    out = run_agent(f.graph(), "Quel est le sens de AL-01 ?", USER)
    assert out["final"].status == "answered" and out["llm_calls"] == 1
    assert out["trace"] == ["authz", "gate", "retrieve", "synthesize", "verify", "respond"]


def test_led_without_alarm_code_asks_for_clarification_before_any_retrieval_or_model_call():
    f = Fake()
    out = run_agent(f.graph(), "Le voyant orange permet-il un diagnostic certain ?", USER)
    assert out["final"].status == "needs_clarification"
    assert "code d'alarme" in out["final"].clarification_question
    assert (f.retrieve_calls, f.synth_calls, out["llm_calls"]) == (0, [], 0)
    assert out["trace"] == ["authz", "gate", "clarify"]


def test_alarm_code_in_question_or_photo_observations_skips_the_clarification():
    for question, obs in [("Le voyant AL-01 est orange, que faire ?", None),
                          ("Le voyant orange, que signifie-t-il ?", {"alarm_code": "AL-01"})]:
        out = run_agent(Fake([answered(cite())]).graph(), question, USER, obs)
        assert out["final"].status == "answered"


def test_no_evidence_abstains_without_calling_the_model():
    f = Fake(evidence=[])
    out = run_agent(f.graph(), "Question sans source", USER)
    assert out["final"].status == "insufficient_evidence" and f.synth_calls == []
    assert out["trace"] == ["authz", "gate", "retrieve", "abstain"]


def test_invented_citation_gets_one_retry_with_feedback():
    f = Fake([answered(cite("AL-09")), answered(cite())])
    out = run_agent(f.graph(), "Quel est le sens de AL-01 ?", USER)
    assert out["final"].status == "answered" and out["llm_calls"] == 2
    assert f.synth_calls[0] is None and "AL-09" in f.synth_calls[1]
    assert out["trace"].count("retry") == 1


def test_second_failure_abstains():
    f = Fake([answered(cite("AL-09")), answered(cite("AL-08"))])
    out = run_agent(f.graph(), "Quel est le sens de AL-01 ?", USER)
    assert out["final"].status == "insufficient_evidence" and out["llm_calls"] == 2
    assert "AL-08" in out["final"].uncertainties[0]


def test_schema_violation_from_the_model_is_handled_like_a_bad_draft():
    bad = ValueError("an answered response needs at least one citation")
    out = run_agent(Fake([bad, answered(cite())]).graph(), "Quel est le sens de AL-01 ?", USER)
    assert out["final"].status == "answered" and out["llm_calls"] == 2


def test_call_budget_stops_the_retry():
    f = Fake([answered(cite("AL-09")), answered(cite())])
    out = run_agent(f.graph(max_llm_calls=1), "Quel est le sens de AL-01 ?", USER)
    assert out["final"].status == "insufficient_evidence" and out["llm_calls"] == 1 and len(f.synth_calls) == 1


def test_timeout_abstains_without_calling_the_model():
    f = Fake([answered(cite())])
    real_retrieve = f.retrieve

    def slow_retrieve(question, groups):
        f.now += 100  # retrieval used up the whole 60 s budget
        return real_retrieve(question, groups)

    f.retrieve = slow_retrieve
    out = run_agent(f.graph(timeout_s=60), "Quel est le sens de AL-01 ?", USER)
    assert out["final"].status == "insufficient_evidence" and f.synth_calls == []
    assert "délai" in out["final"].uncertainties[0]


def test_user_without_groups_is_refused_before_anything_runs():
    f = Fake()
    out = run_agent(f.graph(), "Quel est le sens de AL-01 ?", {"id": "x", "groups": []})
    assert out["final"].status == "refused" and f.retrieve_calls == 0
    assert out["trace"] == ["authz", "refuse"]


def test_model_clarification_passes_through_verification_unchanged():
    ask = AnswerOut(status="needs_clarification", answer="Modèle ?", clarification_question="Quel modèle ?")
    out = run_agent(Fake([ask]).graph(), "Quel est le sens de AL-01 ?", USER)
    assert out["final"] == ask and out["trace"][-2:] == ["verify", "respond"]


def test_real_retrieval_feeds_the_graph():
    """Graph + real Postgres retrieval + ACL, with a scripted model; always rolled back."""
    psycopg = pytest.importorskip("psycopg")
    from dotenv import load_dotenv

    from MantiClone.agent.deps import make_retrieve_fn
    from MantiClone.ingest.load import connect

    load_dotenv()
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL not set")
    try:
        conn = connect()
    except psycopg.OperationalError:
        pytest.skip("database not reachable")

    def embed(texts):
        return np.array([np.random.default_rng(zlib.crc32(t.encode())).random(384) for t in texts], dtype=np.float32)

    try:
        conn.execute("INSERT INTO documents (document_id, revision, sha256) VALUES ('TEST-DOC', 'X', 'x')")
        pk = conn.execute(
            "INSERT INTO elements (document_id, revision, element_id, page, modality, text, acl_groups) "
            "VALUES ('TEST-DOC','X','ZZ-01',2,'table_row','ZZ-01 | codezzunique | Chemin degrade',%s) RETURNING id",
            (["maintenance"],)).fetchone()[0]
        conn.execute("INSERT INTO text_embeddings (element_pk, embedding) VALUES (%s,%s)", (pk, embed(["x"])[0]))

        def synth(question, evidence, observations, feedback):
            assert [e.element_id for e in evidence][:1] == ["ZZ-01"]
            return AnswerOut(status="answered", answer="ok", citations=[
                Citation(document_id=evidence[0].document_id, page=evidence[0].page, element_id=evidence[0].element_id)])

        g = build_graph(Deps(make_retrieve_fn(conn, embed), synth))
        assert run_agent(g, "codezzunique", USER)["final"].status == "answered"
        # the same question from a user in another group finds nothing and abstains
        assert run_agent(g, "codezzunique", {"id": "o", "groups": ["other"]})["final"].status == "insufficient_evidence"
    finally:
        conn.rollback()
        conn.close()


def test_mcp_enrichment_when_equipment_is_detected():
    fake_tickets = [{"ticket_id": "INC-104", "title": "Erreur FC-01", "status": "open"}]
    called_with = []

    def fake_fetch(eq_id, user):
        called_with.append((eq_id, user))
        return fake_tickets

    f = Fake([answered(cite())])
    deps = Deps(f.retrieve, f.synthesize, clock=f.clock, fetch_tickets=fake_fetch)
    g = build_graph(deps)

    # Question mentioning SAN-LAB-2000
    out = run_agent(g, "Quel est le problème sur SAN-LAB-2000 avec AL-01 ?", USER)
    assert out["final"].status == "answered"
    assert "enrich_mcp" in out["trace"]
    assert out["equipment_id"] == "SAN-LAB-2000"
    assert out["tickets"] == fake_tickets
    assert called_with == [("SAN-LAB-2000", USER)]


def test_mcp_enrichment_with_explicit_equipment_id():
    fake_tickets = [{"ticket_id": "INC-117", "title": "Voyant orange", "status": "open"}]

    def fake_fetch(eq_id, user):
        return fake_tickets

    f = Fake([answered(cite())])
    deps = Deps(f.retrieve, f.synthesize, clock=f.clock, fetch_tickets=fake_fetch)
    g = build_graph(deps)

    out = run_agent(g, "Quel est le problème avec AL-01 ?", USER, equipment_id="SAN-PROD-01")
    assert out["equipment_id"] == "SAN-PROD-01"
    assert out["tickets"] == fake_tickets
    assert "enrich_mcp" in out["trace"]

