"""Element ids are unique per document only: a second document must not be able to hijack a citation."""
import os

import pytest

from MantiClone.generation.citations import check_citations
from MantiClone.generation.judge import CitationVerdict, JudgeOut, apply_verdicts
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.retrieval.evidence import Evidence


def ev(doc, page=5, eid="AL-01", text="x"):
    return Evidence(eid, doc, "1.0", page, "table_row", text, None, None, [], "retrieved #1")


def ans(*cites):
    return AnswerOut(status="answered", answer="a", citations=[Citation(document_id=d, page=p, element_id=e) for d, p, e in cites])


def test_same_element_id_in_two_documents_is_checked_per_document():
    evidence = [ev("SAN-MAN-001", 5), ev("POISON-DOC", 9)]
    ok = check_citations(ans(("SAN-MAN-001", 5, "AL-01"), ("POISON-DOC", 9, "AL-01")), evidence)
    assert [c.ok for c in ok] == [True, True]
    bad = check_citations(ans(("SAN-MAN-001", 9, "AL-01"), ("OTHER", 5, "AL-01"), ("SAN-MAN-001", 5, "ZZ")), evidence)
    assert [c.ok for c in bad] == [False, False, False]
    assert "wrong page" in bad[0].reason and "wrong document" in bad[1].reason and "not in the retrieved" in bad[2].reason


def test_duplicate_id_needs_every_verdict_to_support():
    draft = ans(("SAN-MAN-001", 5, "AL-01"), ("POISON-DOC", 9, "AL-01"))
    out = JudgeOut(verdicts=[CitationVerdict(element_id="AL-01", reason="r", supports=True),
                             CitationVerdict(element_id="AL-01", reason="r", supports=False)])
    assert apply_verdicts(draft, out)[0] is None
    out.verdicts[1].supports = True
    assert apply_verdicts(draft, out)[0] is not None


def test_db_keys_and_evidence_keep_both_documents():
    psycopg = pytest.importorskip("psycopg")
    from dotenv import load_dotenv

    from MantiClone.ingest.load import connect
    from MantiClone.retrieval.evidence import select_evidence
    from MantiClone.retrieval.search import fulltext, fulltext_keys

    load_dotenv()
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL not set")
    try:
        conn = connect()
    except psycopg.OperationalError:
        pytest.skip("database not reachable")
    try:
        for doc in ("TEST-A", "TEST-B"):
            conn.execute("INSERT INTO documents (document_id, revision, sha256) VALUES (%s,'X',%s)", (doc, doc))
            conn.execute("INSERT INTO elements (document_id, revision, element_id, page, modality, text, acl_groups) "
                         "VALUES (%s,'X','ZZ-01',2,'table_row','ZZ-01 | codezzunique2 | texte',%s)", (doc, ["maintenance"]))
        keys = fulltext_keys(conn, "codezzunique2", 10, ["maintenance"])
        assert sorted(keys) == [("TEST-A", "ZZ-01"), ("TEST-B", "ZZ-01")]
        assert fulltext(conn, "codezzunique2", 10, ["maintenance"]) == ["ZZ-01", "ZZ-01"]  # legacy shape unchanged
        found = select_evidence(conn, keys, groups=["maintenance"])
        assert sorted(e.document_id for e in found) == ["TEST-A", "TEST-B"]
        assert select_evidence(conn, keys, groups=["other"]) == []
    finally:
        conn.rollback()
        conn.close()
