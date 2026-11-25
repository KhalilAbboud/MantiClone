import importlib.util
from pathlib import Path

import pymupdf
import pytest

spec = importlib.util.spec_from_file_location("probe_pdf", Path(__file__).parent.parent / "scripts" / "probe_pdf.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


def png() -> bytes:
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), "red").save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def english_pdf(tmp_path):
    doc = pymupdf.open()
    for i in range(1, 7):
        page = doc.new_page()
        page.insert_text((50, 40), "Brocade G620 Hardware Guide", fontsize=9)
        page.insert_text((50, 90), f"Chapter {i}. The switch must be mounted with the rails for the rack and the power cord.", fontsize=11)
        page.insert_text((50, 120), "This guide is for the installation of the device and the cables from the rack.", fontsize=11)
        page.insert_text((50, 800), f"Page {i}", fontsize=9)
    doc[1].insert_text((50, 200), "Figure 2-1 Front panel of the switch", fontsize=11)
    doc[1].insert_image(pymupdf.Rect(50, 220, 150, 280), stream=png())
    doc[2].insert_text((50, 200), "Table 4 Port LED states", fontsize=11)
    doc[3].insert_text((50, 200), "Tableau 7 États des voyants", fontsize=11)
    path = tmp_path / "en.pdf"
    doc.save(path)
    return str(path)


def test_an_english_text_manual_is_described(english_pdf):
    r = pp.probe(english_pdf)
    assert r["pages"] == 6 and r["language"] == "en" and r["scanned_pages"] == [] and r["empty_pages"] == []
    assert r["images"] >= 1 and r["captions"] == 3 and r["caption_examples"][0].startswith("Figure 2-1")
    assert ("brocade g# hardware guide", 6) in r["repeated_edges"] and ("page #", 6) in r["repeated_edges"]  # page numbers folded
    assert all(v >= 3 for _, v in r["repeated_edges"])  # a line seen on one or two pages is not a header
    assert not any("figure 2-1" in k or "table #" in k for k, _ in r["repeated_edges"])
    assert 10 <= r["body_font_size"] <= 11 and "Chapter 5" in r["sample"]


def test_a_chinese_manual_is_recognised_as_chinese(tmp_path):
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page().insert_text((50, 100), "本指南说明交换机的硬件安装步骤和电源模块更换方法。", fontname="china-s", fontsize=12)
    doc.save(tmp_path / "zh.pdf")
    assert pp.probe(str(tmp_path / "zh.pdf"))["language"] == "zh"


def test_a_french_manual_is_recognised_as_french(tmp_path):
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page().insert_text((50, 100), "Le commutateur est installé dans la baie avec les rails pour une alimentation et des câbles.", fontsize=11)
    doc.save(tmp_path / "fr.pdf")
    assert pp.probe(str(tmp_path / "fr.pdf"))["language"] == "fr"


def test_scanned_and_empty_pages_are_listed(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 100), "A normal page with enough text for the probe to count it as text.", fontsize=11)
    scanned = doc.new_page()
    scanned.insert_image(pymupdf.Rect(0, 0, 200, 200), stream=png())
    doc.new_page()
    doc.save(tmp_path / "s.pdf")
    r = pp.probe(str(tmp_path / "s.pdf"))
    assert r["scanned_pages"] == [2] and r["empty_pages"] == [3]


def test_the_report_fits_one_screen(english_pdf):
    text = pp.show(pp.probe(english_pdf))
    assert len(text.splitlines()) == 6 and "language en" in text and "Figure 2-1" in text
