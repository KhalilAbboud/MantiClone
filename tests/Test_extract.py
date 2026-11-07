from pathlib import Path

import pytest

from MantiClone.ingest.extract import extract_pdf

PDF = Path("data/raw/Manuel_Maintenance_SAN_Projet_Integrateur.pdf")
pytestmark = pytest.mark.skipif(not PDF.exists(), reason="manual not in data/raw")


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return extract_pdf(PDF, tmp_path_factory.mktemp("figs"))


def by_id(els, eid):
    return next(e for e in els if e.element_id == eid)


def test_document_identity(result):
    doc_id, rev, _ = result
    assert (doc_id, rev) == ("SAN-MAN-001", "1.1")  # cover revision is the source of truth


def test_five_figures_bound_to_pages_2_to_6(result):
    figs = {e.element_id: e for e in result[2] if e.modality == "figure"}
    assert sorted(figs) == [f"FIG-0{i}" for i in range(1, 6)]
    assert [figs[f"FIG-0{i}"].page for i in range(1, 6)] == [2, 3, 4, 5, 6]
    assert all(Path(f.image_path).exists() for f in figs.values())


def test_alarm_row_is_one_element_with_cross_references(result):
    al01 = by_id(result[2], "AL-01")
    assert al01.modality == "table_row" and al01.page == 5
    assert {"DIAG-FC-01", "FIG-02"} <= set(al01.links)


def test_incident_row(result):
    assert "B03" in by_id(result[2], "INC-117").text


def test_eval_questions_are_not_indexed(result):
    assert not any("Q01" in e.text or "Source attendue" in e.text for e in result[2])


def test_element_ids_unique(result):
    ids = [e.element_id for e in result[2]]
    assert len(ids) == len(set(ids))


def test_wrapped_figure_captions_are_complete(result):
    els = result[2]
    assert "RAID" in by_id(els, "FIG-03").text  # caption continues on a second line
    assert not any(e.modality == "text" and e.text.endswith("n’est prescrit.") and len(e.text) < 80 for e in els)


def test_table_rows_carry_their_section_heading(result):
    els = result[2]
    assert "ticket" in by_id(els, "p7-tab3-r2").meta["heading"].lower()
    assert "Voyants" in by_id(els, "AL-01").meta["heading"]