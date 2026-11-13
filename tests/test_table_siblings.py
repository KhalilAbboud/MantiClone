"""Whole-table questions: the other rows of a retrieved table row's table join the evidence, last and capped.
Uses an in-memory fake connection, so it runs without a database."""
from MantiClone.retrieval.evidence import select_evidence

DOC, REV = "SAN-MAN-001", "1.1"


def row(eid, modality="table_row", page=6, doc=DOC, links=None, text="t"):
    return (eid, doc, REV, page, modality, text, {}, None, links or [])


class Cur:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class Conn:
    def __init__(self, rows):
        self.rows = rows

    def execute(self, sql, params):
        r = self.rows
        if "element_id = ANY" in sql:
            res = [x for x in r if x[0] in params[0]]
        elif "LIKE" in sql:
            doc, rev, _, like = params
            res = [x for x in r if x[1] == doc and x[2] == rev and x[4] == "table_row" and x[0].startswith(like[:-1])]
        elif "modality='figure'" in sql:
            res = [x for x in r if x[4] == "figure" and x[1] == params[0] and x[3] == params[2]]
        elif "position(" in sql:
            res = []
        else:  # link by element id
            res = [x for x in r if x[1] == params[0] and x[0] == params[-1]]
        return Cur(res)


def table(n, prefix="p6-tab1", doc=DOC):
    return [row(f"{prefix}-r{i}", doc=doc) for i in range(1, n + 1)]


def ids(ev):
    return [e.element_id for e in ev]


def test_other_rows_of_the_table_are_added_after_the_retrieved_one():
    ev = select_evidence(Conn(table(6)), [(DOC, "p6-tab1-r1")])
    assert ids(ev) == [f"p6-tab1-r{i}" for i in range(1, 7)]
    assert ev[0].why == "retrieved #1" and "same table as p6-tab1-r1" in ev[1].why


def test_expansion_is_capped_and_never_displaces_retrieved_items():
    rows = table(6, "p6-tab1") + table(6, "p7-tab3") + [row(f"p5-s{i}", modality="text", page=5) for i in range(1, 4)]
    ranked = [(DOC, "p6-tab1-r3"), (DOC, "p7-tab3-r1")] + [(DOC, f"p5-s{i}") for i in range(1, 4)]
    ev = select_evidence(Conn(rows), ranked)
    assert ids(ev)[:5] == ["p6-tab1-r3", "p7-tab3-r1", "p5-s1", "p5-s2", "p5-s3"]
    assert len(ev) == 8 + 4  # max_items + table_extra


def test_a_big_table_is_a_listing_not_a_whole_table():
    ev = select_evidence(Conn(table(7)), [(DOC, "p6-tab1-r1")])
    assert ids(ev) == ["p6-tab1-r1"]


def test_a_table_row_retrieved_at_a_low_rank_still_expands():  # H09: the authorisation table came 4th
    rows = table(4) + [row(f"p5-s{i}", modality="text", page=5) for i in range(1, 4)]
    ranked = [(DOC, f"p5-s{i}") for i in range(1, 4)] + [(DOC, "p6-tab1-r1")]
    assert "p6-tab1-r4" in ids(select_evidence(Conn(rows), ranked))


def test_a_big_index_table_ranked_first_does_not_starve_a_small_table():
    rows = table(13, "p9-tab1") + table(4, "p6-tab1")
    ev = select_evidence(Conn(rows), [(DOC, "p9-tab1-r9"), (DOC, "p6-tab1-r1")])
    assert ids(ev) == ["p9-tab1-r9", "p6-tab1-r1", "p6-tab1-r2", "p6-tab1-r3", "p6-tab1-r4"]


def test_links_and_figures_come_before_table_rows():
    rows = table(4) + [row("FIG-05", "figure", 6), row("p3-s1", "text", 3)]
    rows[0] = row("p6-tab1-r1", links=["p3-s1"])
    ev = select_evidence(Conn(rows), [(DOC, "p6-tab1-r1")])
    assert ids(ev) == ["p6-tab1-r1", "p3-s1", "FIG-05", "p6-tab1-r2", "p6-tab1-r3", "p6-tab1-r4"]


def test_rows_named_by_code_and_other_documents_do_not_expand():
    rows = [row("AL-01", page=5), row("AL-02", page=5)] + table(3, doc="OTHER")
    assert ids(select_evidence(Conn(rows), [(DOC, "AL-01")])) == ["AL-01"]
    rows = table(3) + table(3, doc="OTHER")
    assert {e.document_id for e in select_evidence(Conn(rows), [(DOC, "p6-tab1-r1")])} == {DOC}


def test_text_elements_do_not_expand_to_tables():
    rows = [row("p6-s1", "text")] + table(3)
    assert ids(select_evidence(Conn(rows), [(DOC, "p6-s1")])) == ["p6-s1"]
