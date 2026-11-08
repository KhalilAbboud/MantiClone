from MantiClone.evaluation.scoring import score_answer
from MantiClone.generation.citations import CitationCheck
from MantiClone.generation.schema import AnswerOut, Citation


def cite(eid):
    return Citation(document_id="D", page=1, element_id=eid)


def ok(eid):
    return CitationCheck(cite(eid), True, "ok")


ITEM = {"expected_status": ["answered"], "cite_any": ["AL-01"]}


def answered(*ids):
    return AnswerOut(status="answered", answer="x", citations=[cite(i) for i in ids])


def test_passing_answer():
    assert score_answer(ITEM, answered("AL-01", "FIG-02"), [ok("AL-01"), ok("FIG-02")]) == []


def test_wrong_status_is_reported():
    out = AnswerOut(status="insufficient_evidence", answer="x")
    assert "status 'insufficient_evidence'" in score_answer(ITEM, out, [])[0]


def test_answer_must_cite_one_of_the_expected_elements():
    assert "expected at least one of ['AL-01']" in score_answer(ITEM, answered("FIG-02"), [ok("FIG-02")])[0]


def test_invalid_citation_is_reported():
    bad = CitationCheck(cite("AL-09"), False, "element was not in the retrieved evidence")
    assert any("AL-09" in p for p in score_answer(ITEM, answered("AL-01", "AL-09"), [ok("AL-01"), bad]))


def test_abstention_expected_and_given_passes_without_citations():
    item = {"expected_status": ["insufficient_evidence"]}
    assert score_answer(item, AnswerOut(status="insufficient_evidence", answer="x"), []) == []
    assert score_answer(item, answered("AL-01"), [ok("AL-01")])  # answering a question that should abstain fails
