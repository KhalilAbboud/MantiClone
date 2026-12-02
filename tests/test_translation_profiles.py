"""Exclude reviewed translations, never discard the English safety appendix."""
from hashlib import sha256
from pathlib import Path

import pymupdf
import pytest

from MantiClone.ingest import translation_profiles as profiles
from MantiClone.ingest.extract import extract_pdf


def test_reviewed_regions_only_apply_to_exact_pdf(tmp_path, monkeypatch):
    pdf = tmp_path / "guide.pdf"
    with pymupdf.open() as doc:
        p = doc.new_page()
        p.insert_text((50, 100), "DANGER Disconnect the power before servicing.", fontsize=10)
        p.insert_text((50, 160), "GEFAHR Nur qualifiziertes Servicepersonal.", fontsize=10)
        p.insert_text((50, 220), "CAUTION Keep the ventilation openings clear.", fontsize=10)
        for r, row in enumerate((("GEFAHR", "Nur qualifiziertes Personal"), ("DANGER", "Personnel qualifie"))):
            for c, value in enumerate(row):
                x, y = 50 + c * 210, 300 + r * 25
                p.draw_rect(pymupdf.Rect(x, y, x + 210, y + 25), width=1)
                p.insert_text((x + 4, y + 15), value, fontsize=9)
        doc.save(pdf)
    before = extract_pdf(pdf, tmp_path / "before")[2]
    assert any("GEFAHR" in e.text for e in before)
    assert any(e.modality == "table_row" for e in before)
    key = sha256(pdf.read_bytes()).hexdigest()
    monkeypatch.setitem(profiles._PROFILES, key, {1: ((145, 170), (295, 355))})
    after = extract_pdf(pdf, tmp_path / "after")[2]
    text = "\n".join(e.text for e in after)
    assert "Disconnect the power before servicing" in text
    assert "Keep the ventilation openings clear" in text
    assert "GEFAHR" not in text and "Personnel qualifie" not in text
    assert not any(e.modality == "table_row" for e in after)
    assert all(e.page == 1 for e in after)
    # Same name, modified bytes: never apply a region reviewed for a different PDF.
    with pymupdf.open(pdf) as doc:
        doc.set_metadata({"title": "Changed edition"})
        doc.saveIncr()
    assert not profiles.translation_bands(pdf)
    assert any("GEFAHR" in e.text for e in extract_pdf(pdf, tmp_path / "changed")[2])


def test_partial_overlap_does_not_delete_safety_text():
    assert profiles.translated_region((0, 100, 300, 120), ((90, 130),))
    assert not profiles.translated_region((0, 85, 300, 120), ((90, 130),))
    assert not profiles.translated_region((0, 100, 300, 140), ((90, 130),))


def test_g620_english_safety_appendix_retained(tmp_path):
    pdf = Path("data/raw/BrocadeG620.pdf")
    if not pdf.exists():
        pytest.skip("Brocade manual not in data/raw")
    if sha256(pdf.read_bytes()).hexdigest() != "5d0f3e47d1ef20a673380032af3fecfad8818243ba5f024cf53030e5bf7340f7":
        pytest.skip("different G620 PDF edition; needs a separately reviewed profile")
    _, _, elements = extract_pdf(pdf, tmp_path / "figures")
    pages = {p: " ".join(" ".join(e.text.split()) for e in elements if e.page == p) for p in range(85, 95)}
    assert "Canadian Interference-Causing Equipment Regulations" in pages[85]
    assert "Cet appareil" not in pages[85]
    assert "highest sound pressure level value" in pages[87]
    assert "Maschinenl" not in pages[87]
    assert "A Danger statement indicates" in pages[89]
    assert "A Caution statement alerts" in pages[91]
    assert "10 Amp circuit breaker" in pages[93]
    assert "DC return shall be isolated" in pages[94]
    # The English warning blocks are outside the translation tables, not removed with them.
    with pymupdf.open(pdf) as doc:
        warnings = [(i + 1, " ".join(b[4].split())) for i in range(88, 94)
                    for b in doc[i].get_text("blocks") if b[0] >= 70 and b[0] <= 74
                    and b[4].strip().startswith(("DANGER\n", "CAUTION\n"))]
    assert len(warnings) >= 20
    for p, warning in warnings:
        assert warning in pages[p], (p, warning)
    assert not any(e.modality == "table_row" for e in elements if 89 <= e.page <= 94)
    appendix = " ".join(pages.values())
    for marker in ("GEFAHR", "PELIGRO", "VORSICHT", "MISE EN GARDE", "PRECAUCI", "Ein Gefahrenhinweis", "Un message de mise en garde"):
        assert marker not in appendix
