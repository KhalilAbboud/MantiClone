import pytest
from pydantic import ValidationError

from MantiClone.generation.citations import check_citations
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.retrieval.evidence import Evidence


def ev(eid, page, doc="SAN-MAN-001"):
    return Evidence(eid, doc, "1.1", page, "table_row", "t", None, None, [], "retrieved #1")


def answer(*cites):
    return AnswerOut(status="answered", answer="x", citations=[Citation(document_id=d, page=p, element_id=e)
                                                              for d, p, e in cites])


def test_valid_citation_passes():
    (r,) = check_citations(answer(("SAN-MAN-001", 5, "AL-01")), [ev("AL-01", 5)])
    assert r.ok


@pytest.mark.parametrize("cite,reason", [
    (("SAN-MAN-001", 5, "AL-09"), "not in the retrieved"),
    (("SAN-MAN-001", 4, "AL-01"), "wrong page"),
    (("OTHER-DOC-001", 5, "AL-01"), "wrong document"),
])
def test_invented_or_misplaced_citations_are_rejected(cite, reason):
    (r,) = check_citations(answer(cite), [ev("AL-01", 5)])
    assert not r.ok and reason in r.reason


def test_schema_rules():
    with pytest.raises(ValidationError):
        AnswerOut(status="answered", answer="x")  # no citation
    with pytest.raises(ValidationError):
        AnswerOut(status="needs_clarification", answer="x")  # no question
    AnswerOut(status="insufficient_evidence", answer="x")  # allowed without citations


def test_status_is_the_last_field_so_the_model_decides_it_after_writing_the_answer():
    fields = list(AnswerOut.model_json_schema()["properties"])
    assert fields[0] == "answer" and fields[-1] == "status"
