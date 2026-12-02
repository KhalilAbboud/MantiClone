"""Regression: vendor footers may be merged from three lines, in alternating orders."""
from pathlib import Path

import pymupdf
import pytest

from MantiClone.ingest.extract import extract_pdf

TITLE = "Vendor ZX-900 Hardware Installation Guide"
PUB = "12-1234567-01"


@pytest.fixture
def mirrored_guide(tmp_path):
    doc = pymupdf.open()
    cover = doc.new_page(width=612, height=792)
    cover.insert_text((50, 100), TITLE, fontsize=16)
    cover.insert_text((50, 130), f"Publication {PUB}, edition May 2024.", fontsize=10)
    # Four even and four odd pages: neither order alone appears on half the document.
    topics = ["Grounding", "Cooling", "Power", "Cabling", "Ports", "Rack", "Fans", "Diagnostics"]
    for n, topic in enumerate(topics, 2):
        p = doc.new_page(width=612, height=792)
        p.insert_text((50, 100), f"{topic} requirements for safe installation.", fontsize=10)
        p.insert_text((50, 150), f"Inspect {topic.lower()} before servicing the device.", fontsize=10)
        p.insert_text((50, 200), f"Consult the approved {topic.lower()} procedure.", fontsize=10)
        if n == 2:
            # Same words as a footer, but legitimate text in the body.
            p.insert_text((50, 400), f"{TITLE} {PUB} 2", fontsize=10)
            p.insert_text((50, 715), "DANGER: disconnect all power sources before servicing.", fontsize=10)
        if n == 9:
            p.insert_text((50, 300), "- Documentation card", fontsize=11, fontname="hebo")
            p.insert_text((50, 325), "- Protective packaging", fontsize=11, fontname="hebo")
        p.insert_text((36, 745), TITLE, fontsize=8)
        if n % 2:
            p.insert_text((36, 754), PUB, fontsize=8)
            p.insert_text((570, 754), str(n), fontsize=8)
        else:
            p.insert_text((36, 754), str(n), fontsize=8)
            p.insert_text((500, 754), PUB, fontsize=8)
    path = tmp_path / "VendorZX.pdf"
    doc.save(path)
    doc.close()
    return path


def test_mirrored_footer_is_removed_without_erasing_body(mirrored_guide, tmp_path):
    _, rev, elements = extract_pdf(mirrored_guide, tmp_path / "figures")
    assert rev == PUB
    pages = {n: "\n".join(e.text for e in elements if e.page == n) for n in range(1, 10)}
    assert all("before servicing the device" in pages[n] for n in range(2, 10))
    assert all(TITLE not in pages[n] and PUB not in pages[n] for n in range(3, 10))
    assert pages[2].count(TITLE) == 1 and pages[2].count(PUB) == 1
    assert "DANGER: disconnect all power sources before servicing." in pages[2]
    assert TITLE in pages[1] and PUB in pages[1]
    assert "Documentation card" in pages[9] and "Protective packaging" in pages[9]


def test_brocade_running_footer_regression(tmp_path):
    manual = Path("data/raw/BrocadeG620.pdf")
    if not manual.exists():
        pytest.skip("Brocade manual not in data/raw")
    doc_id, rev, elements = extract_pdf(manual, tmp_path / "figures")
    assert doc_id == "BROCADEG620" and rev == "53-1003990-07"
    assert any(e.page == 1 and rev in e.text for e in elements)
    assert not any(e.page > 1 and rev in e.text for e in elements)
    assert any(e.page == 79 and e.modality == "table_row" and "Port-to-port latency" in e.text for e in elements)
    assert any(e.modality == "figure" and e.element_id == "FIG-31" for e in elements)
    page23 = "\n".join(e.text for e in elements if e.page == 23)
    assert "Brocade documentation web pointer card" in page23 and "Inner foam" in page23

