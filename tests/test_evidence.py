import os

import pytest

psycopg = pytest.importorskip("psycopg")
from dotenv import load_dotenv  # noqa: E402

from MantiClone.ingest.load import connect  # noqa: E402
from MantiClone.retrieval.evidence import select_evidence  # noqa: E402

load_dotenv()
G = ["maintenance"]


@pytest.fixture
def conn():
    if not os.environ.get("DATABASE_URL"):
        pytest.skip("DATABASE_URL not set")
    try:
        c = connect()
    except psycopg.OperationalError:
        pytest.skip("database not reachable")
    # a tiny self-contained document, inserted in a transaction that is always rolled back
    c.execute("INSERT INTO documents (document_id, revision, sha256) VALUES ('TEST-DOC', 'X', 'x')")

    def add(eid, page, modality, text, links=(), groups=G, meta="{}"):
        c.execute("INSERT INTO elements (document_id, revision, element_id, page, modality, text, links, "
                  "acl_groups, meta) VALUES ('TEST-DOC','X',%s,%s,%s,%s,%s,%s,%s::jsonb)",
                  (eid, page, modality, text, list(links), groups, meta))

    add("T-ROW", 3, "table_row", "T-ROW | Orange | Chemin degrade", links=["T-FIG-A", "DIAG-T-01"],
        meta='{"header": ["Code", "Etat", "Sens"], "heading": "4. Voyants"}')
    add("T-FIG-A", 5, "figure", "T-FIG-A : schema lie", meta='{"vlm_description": "Texte visible : HBA 1"}')
    add("t-s1", 4, "text", "Procedure DIAG-T-01 : verifier les chemins.")
    add("T-FIG-B", 3, "figure", "T-FIG-B : schema meme page")
    add("T-FIG-C", 3, "figure", "T-FIG-C : autre schema meme page")
    add("T-OTHER", 9, "text", "Sans rapport.")
    add("T-HIDDEN", 3, "figure", "Figure d'un autre groupe", groups=["other"])
    yield c
    c.rollback()
    c.close()


def test_retrieved_first_then_links_then_same_page_figures(conn):
    ev = select_evidence(conn, ["T-ROW", "T-OTHER"], k=1, max_figures=2, groups=G)
    assert [e.element_id for e in ev] == ["T-ROW", "T-FIG-A", "t-s1", "T-FIG-B"]
    assert ev[0].why == "retrieved #1"
    assert ev[1].why.startswith("linked from T-ROW") and ev[2].why.startswith("linked from T-ROW")
    assert "same page" in ev[3].why
    assert (ev[0].header, ev[0].heading) == (["Code", "Etat", "Sens"], "4. Voyants")
    assert ev[1].description == "Texte visible : HBA 1"  # kept apart from .text
    assert ev[1].text == "T-FIG-A : schema lie"


def test_budgets_and_acl(conn):
    ids = [e.element_id for e in select_evidence(conn, ["T-ROW"], k=1, max_figures=1, groups=G)]
    assert sum(i.startswith("T-FIG") for i in ids) == 1  # figure cap
    assert "T-HIDDEN" not in [e.element_id for e in select_evidence(conn, ["T-ROW"], k=1, groups=G)]
    assert len(select_evidence(conn, ["T-ROW"], k=1, max_items=2, groups=G)) == 2  # item cap
    assert select_evidence(conn, ["T-HIDDEN"], k=1, groups=G) == []  # never returned, even if ranked
