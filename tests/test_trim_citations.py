"""Citation budget: keep the sources closest to the answer, never hide an invalid citation, run before the judge."""
from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.generation.citations import trim_citations
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.retrieval.evidence import Evidence

USER = {"id": "u", "groups": ["maintenance"]}
TEXTS = {  # element -> text; the answer below is about the first one
    "P-PROC": "Procedure perte de chemin : verifier journaux hote, ports FC, switches, WWPN, zoning approuve",
    "A": "AL-01 | Orange | Chemin FC degrade", "B": "INC-104 | Perte temporaire HBA1", "C": "Description exemple ticket",
    "D": "Annexe index des elements", "E": "FIG-02 schema deux chemins independants", "F": "Voyants conventionnels",
}
ANSWER = "Perte de chemin : verifier les journaux de l'hote, les ports FC, les switches, les WWPN et le zoning."


def ev(eid):
    return Evidence(eid, "D1", "1", 3, "text", TEXTS[eid], None, None, [], "retrieved #1")


def cites(*ids):
    return [Citation(document_id="D1", page=3, element_id=i) for i in ids]


def draft(*ids):
    return AnswerOut(status="answered", answer=ANSWER, citations=cites(*ids))


def test_keeps_the_four_closest_in_original_order():
    out = trim_citations(draft("A", "B", "P-PROC", "C", "D", "F"), [ev(i) for i in TEXTS])
    kept = [c.element_id for c in out.citations]
    assert len(kept) == 4 and "P-PROC" in kept and kept == [i for i in ["A", "B", "P-PROC", "C", "D", "F"] if i in kept]
    assert "D" not in kept and "F" not in kept  # no word in common with the answer


def test_within_budget_is_untouched_and_ties_keep_the_first():
    d = draft("A", "B")
    assert trim_citations(d, [ev(i) for i in TEXTS]) is d
    out = trim_citations(draft("C", "D", "F", "P-PROC", "A"), [ev(i) for i in TEXTS], k=1)
    assert [c.element_id for c in out.citations] == ["P-PROC"]  # the closest, not the first
    tie = trim_citations(draft("C", "A", "B"), [ev(i) for i in TEXTS], k=1)  # A and B share one word each
    assert [c.element_id for c in tie.citations] == ["A"]  # tie: the earlier citation


def test_graph_trims_before_responding_and_never_trims_an_invalid_citation():
    drafts = [draft("A", "B", "P-PROC", "C", "D", "E"), draft("A", "B", "P-PROC", "C", "D", "ZZ"), draft("P-PROC")]
    seen = []

    def synth(q, evidence, obs, fb):
        seen.append(fb)
        return drafts.pop(0)

    deps = Deps(lambda q, g: [ev(i) for i in TEXTS], synth)
    out = run_agent(build_graph(deps), "Que faire en cas de perte de chemin ?", USER)
    assert len(out["final"].citations) == 4 and "P-PROC" in [c.element_id for c in out["final"].citations]
    deps = Deps(lambda q, g: [ev(i) for i in TEXTS], lambda *a: drafts.pop(0))
    out = run_agent(build_graph(deps), "Que faire en cas de perte de chemin ?", USER)
    assert out["trace"].count("retry") == 1 and [c.element_id for c in out["final"].citations] == ["P-PROC"]
