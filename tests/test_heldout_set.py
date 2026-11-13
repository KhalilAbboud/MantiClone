"""The held-out set is well-formed, disjoint from the dev set, and its deterministic items route as intended."""
import json
from pathlib import Path

from MantiClone.agent.graph import triage
from MantiClone.evaluation.scoring import score_answer
from MantiClone.generation.citations import check_citations
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.retrieval.evidence import Evidence

EVAL = Path(__file__).resolve().parents[1] / "eval"
STATUSES = {"answered", "needs_clarification", "insufficient_evidence", "refused", "escalate"}


def load(name):
    return [json.loads(l) for l in (EVAL / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def test_heldout_is_well_formed_and_disjoint_from_dev():
    held, dev = load("heldout_set"), load("answer_set")
    assert len(held) == 20 and len({i["id"] for i in held}) == 20
    assert not {i["id"] for i in held} & {i["id"] for i in dev}
    assert not {i["question"].strip().lower() for i in held} & {i["question"].strip().lower() for i in dev}
    for i in held:
        assert i["category"] and i["question"] and set(i["expected_status"]) <= STATUSES
        if "answered" in i["expected_status"]:
            assert i.get("cite_any") or i.get("cite_pages"), i["id"]


def test_deterministic_items_route_without_a_model():
    expected = {"H07": "escalate", "H18": "clarify", "H19": "escalate"}
    for i in load("heldout_set"):
        t = triage(i["question"], None)
        assert (t or {}).get("kind") == expected.get(i["id"]), i["id"]
        if i["id"] in expected:
            assert i["expected_status"] == [{"escalate": "escalate", "clarify": "needs_clarification"}[expected[i["id"]]]]


def test_cite_pages_scoring():
    ev = [Evidence("AL-01", "SAN-MAN-001", "1.1", 5, "table_row", "x", None, None, [], "retrieved #1")]
    ans = AnswerOut(status="answered", answer="a", citations=[Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")])
    checks = check_citations(ans, ev)
    base = {"expected_status": ["answered"]}
    assert score_answer({**base, "cite_pages": [5, 6]}, ans, checks) == []
    assert "pages" in score_answer({**base, "cite_pages": [7]}, ans, checks)[0]
    assert score_answer({**base, "cite_any": ["AL-01"], "cite_pages": [5]}, ans, checks) == []
    assert "status" in score_answer({"expected_status": ["escalate"]}, ans, checks)[0]


def test_heldout_answered_items_have_content_checks_and_a_citation_budget():
    for i in load("heldout_set"):
        if "answered" in i["expected_status"]:
            assert i.get("must_include") and i.get("max_cites") == 4, i["id"]


def test_content_checks():
    from MantiClone.evaluation.scoring import content_problems

    item = {"must_include": [["zoning"], ["lun", "volume"]], "must_not_include": ["garanti"], "max_cites": 2}
    ok = "Modifier le Zoning ou supprimer un LUN est hors périmètre."
    assert content_problems(item, "answered", ok, 2) == []
    assert "lacks" in content_problems(item, "answered", "Rien à signaler.", 1)[0]
    assert any("garanti" in p for p in content_problems(item, "answered", ok + " Diagnostic garanti.", 1))
    assert any("budget" in p for p in content_problems(item, "answered", ok, 3))
    assert content_problems(item, "insufficient_evidence", "Rien.", 9) == []  # abstentions have no content to check
    assert content_problems({"must_include": ["périmètre"]}, "answered", "HORS PERIMETRE", 0) == []  # accents/case
