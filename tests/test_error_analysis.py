"""Error taxonomy: fed with the problem strings the real scorer produces, so the two cannot drift apart."""
import json

from MantiClone.evaluation.errors import analyse, labels, load_manual, set_name
from MantiClone.evaluation.scoring import content_problems, score_answer
from MantiClone.generation.citations import check_citations
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.retrieval.evidence import Evidence

EV = [Evidence("AL-01", "D", "1", 5, "table_row", "x", None, None, [], "retrieved #1")]


def row_for(item, final):
    return {"id": "X", "status": final.status, "problems": score_answer(item, final, check_citations(final, EV))}


def answered(*cites, text="a"):
    return AnswerOut(status="answered", answer=text, citations=[Citation(document_id="D", page=p, element_id=e) for e, p in cites])


def test_every_label_from_real_scorer_output():
    ok = answered(("AL-01", 5))
    assert labels(row_for({"expected_status": ["answered"]}, ok)) == []
    assert labels(row_for({"expected_status": ["answered"], "must_include": [["zoning"]]}, ok)) == ["content_error"]
    assert labels(row_for({"expected_status": ["answered"], "cite_any": ["FIG-01"]}, ok)) == ["citation_miss"]
    assert labels(row_for({"expected_status": ["insufficient_evidence"]}, ok)) == ["unsupported_answer"]
    assert labels(row_for({"expected_status": ["answered"]}, answered(("AL-01", 9)))) == ["citation_invalid"]
    assert labels({"status": "answered", "problems": content_problems({"max_cites": 1}, "answered", "a", 3, )}) == ["citation_budget"]
    refused = AnswerOut(status="insufficient_evidence", answer="non")
    assert labels(row_for({"expected_status": ["answered"]}, refused)) == ["false_negative"]
    assert labels(row_for({"expected_status": ["answered"]}, AnswerOut(status="escalate", answer="stop"))) == ["wrong_status"]


def test_priority_and_unknown_problem():
    row = {"status": "answered", "problems": ["answer lacks one of ['x']", "citation Z: wrong page", "weird"]}
    assert labels(row) == ["content_error", "citation_invalid", "other"]


def test_set_name_from_file_name():
    from pathlib import Path
    assert set_name(Path("eval/results/heldout2_set_answers_v3.jsonl")) == "heldout2_set"
    assert set_name(Path("eval/results/answers_v3.jsonl")) == "answer_set"


def test_manual_labels_surface_errors_the_checks_miss(tmp_path):
    res = tmp_path / "heldout2_set_answers_v3.jsonl"
    res.write_text("\n".join(json.dumps(r) for r in [
        {"id": "H23", "status": "answered", "problems": []}, {"id": "H22", "status": "answered", "problems": []},
        {"id": "H04", "status": "answered", "problems": ["6 citations, budget is 4"]}]), encoding="utf-8")
    lab = tmp_path / "m.jsonl"
    lab.write_text(json.dumps({"set": "heldout2_set", "id": "H23", "label": "hallucination", "note": "n"}) + "\n")
    report = analyse([res], load_manual(lab))
    assert report["rows"] == 3 and report["automatic"] == {"citation_budget": 1} and report["manual"] == {"hallucination": 1}
    assert any("H23" in f and "hallucination" in f for f in report["flagged"])
    assert load_manual(tmp_path / "missing.jsonl") == {}
