"""The extractor on a manual that is not the SAN one: synthetic PDFs built like a vendor guide (running header and footer,
a table of contents with dot leaders, FIGURE/TABLE captions above or below, icons, repeated figure numbers)."""
import io

import pymupdf
import pytest
from PIL import Image

from MantiClone.ingest import extract as ex

HEADER, PUB = "Brocade G620 Hardware Installation Guide", "53-1005193-04"


def png(w, h, color="red") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


def frame(doc, n):
    page = doc.new_page()
    page.insert_text((50, 30), HEADER, fontsize=8)
    page.insert_text((50, 820), PUB, fontsize=8)
    page.insert_text((500, 820), str(n), fontsize=8)
    return page


def body(page, y, text):
    page.insert_text((50, y), text, fontsize=9)


@pytest.fixture
def guide(tmp_path):
    doc = pymupdf.open()
    p1 = frame(doc, 1)
    p1.insert_text((50, 100), "Brocade G620 Switch Hardware Installation Guide", fontsize=18, fontname="hebo")
    body(p1, 140, f"Publication Number {PUB}")
    p2 = frame(doc, 2)  # table of contents
    body(p2, 100, "Time and items required" + "." * 60 + " 75")
    body(p2, 120, "Mounting the device" + "." * 60 + " 12")
    p3 = frame(doc, 3)
    p3.insert_text((50, 80), "Installing the switch", fontsize=14, fontname="hebo")
    body(p3, 100, "Mount the switch in the rack with the two rails, as shown in FIGURE 1 of this guide.")
    p3.insert_image(pymupdf.Rect(100, 150, 400, 350), stream=png(300, 200))  # the figure
    p3.insert_image(pymupdf.Rect(420, 300, 520, 350), stream=png(100, 70, "blue"))  # a smaller picture, same caption, as close
    p3.insert_image(pymupdf.Rect(60, 395, 80, 415), stream=png(20, 20, "green"))  # an icon
    p3.insert_text((100, 372), "FIGURE 1 Port-side view", fontsize=9)
    p4 = frame(doc, 4)
    p4.insert_text((100, 100), "FIGURE 2 Front view", fontsize=9)  # caption above the picture
    p4.insert_image(pymupdf.Rect(100, 112, 400, 300), stream=png(300, 188, "orange"))
    p5 = frame(doc, 5)
    p5.insert_text((50, 90), "TABLE 1 Port LED states", fontsize=9, fontname="hebo")
    x, y, w, h = 50, 100, 150, 25
    cells = [["LED state", "Meaning"], ["Steady green", "Power supplied"], ["Flashing amber", "Fault detected"]]
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            rect = pymupdf.Rect(x + c * w, y + r * h, x + (c + 1) * w, y + (r + 1) * h)
            p5.draw_rect(rect, color=(0, 0, 0), width=1)
            p5.insert_text((rect.x0 + 4, rect.y0 + 16), text, fontsize=9)
    p6 = frame(doc, 6)
    p6.insert_text((100, 300), "FIGURE 1 Rack view", fontsize=9)  # the number restarts: a second FIGURE 1
    p6.insert_image(pymupdf.Rect(100, 100, 400, 290), stream=png(300, 190, "purple"))
    p7 = frame(doc, 7)  # pictures that are not figures: a big image drawn as a 20 pt icon, a 30 px image blown up
    p7.insert_text((100, 300), "FIGURE 3 Not a figure", fontsize=9)
    p7.insert_image(pymupdf.Rect(60, 262, 80, 282), stream=png(200, 200, "pink"))
    p7.insert_image(pymupdf.Rect(100, 100, 300, 290), stream=png(30, 30, "grey"))
    for n in (8,):
        body(frame(doc, n), 100, f"Chapter {n}. Plain paragraph of text for the page number {n}.")
    path = tmp_path / "BrocadeG620.pdf"
    doc.save(path)
    return path


@pytest.fixture
def extracted(guide, tmp_path):
    return ex.extract_pdf(guide, tmp_path / "figs")


def test_identity_comes_from_the_file_name_and_the_publication_number(extracted):
    doc_id, rev, _ = extracted
    assert doc_id == "BROCADEG620" and rev == PUB


def test_the_san_manual_identity_still_wins(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 100), "SAN-MAN-001   Revision 1.1", fontsize=11)
    assert ex.doc_info(doc, "whatever") == ("SAN-MAN-001", "1.1")
    assert ex.doc_info(doc) == ("SAN-MAN-001", "1.1")


def test_without_a_file_name_an_unknown_manual_is_still_refused(guide):
    with pytest.raises(ValueError, match="not found on page 1"):
        ex.doc_info(pymupdf.open(guide))


def test_the_running_header_and_footer_are_dropped_everywhere(extracted):
    texts = [e.text for e in extracted[2] if e.page != 1]  # page 1 is the title page: its publication number is content
    assert not any(HEADER in t or PUB in t for t in texts)
    assert not any(t.strip().isdigit() for t in texts)
    assert next(e.text for e in extracted[2] if e.page == 8).strip() == "Chapter 8. Plain paragraph of text for the page number 8."


def test_a_real_block_is_not_mistaken_for_a_running_line():
    # only blocks made entirely of header/footer words are dropped: a heading sharing a word with the header stays
    doc = pymupdf.open()
    for n, word in enumerate(["mounting", "cabling", "power", "cooling", "ports", "rails"], 1):
        page = frame(doc, n)
        page.insert_text((50, 100), f"Hardware {word}", fontsize=14, fontname="hebo")
        page.insert_text((50, 130), f"Plain content about the {word} that must stay in the index.", fontsize=9)
    els = ex.extract_pdf(_save(doc), "figs_x")[2]
    assert len(els) == 6 and all(e.text.startswith("Hardware ") and "Plain content" in e.text for e in els)


def _save(doc):
    import tempfile
    from pathlib import Path
    path = Path(tempfile.mkdtemp()) / "Other.pdf"
    doc.save(path)
    return path


def test_the_table_of_contents_is_not_indexed(extracted):
    assert not any("Time and items required" in e.text or "...." in e.text for e in extracted[2])


def test_real_content_survives(extracted):
    els = {e.element_id: e for e in extracted[2]}
    texts = [e.text for e in extracted[2] if e.modality == "text"]
    assert any(t.startswith("Installing the switch") and "two rails" in t for t in texts)
    assert any("Plain paragraph" in t for t in texts)
    orphan = els["p7-c1"]  # FIG-03 has no usable picture: its caption is kept as a text element
    assert orphan.modality == "text" and orphan.text == "FIGURE 3 Not a figure" and orphan.meta["caption_without_picture"] == "FIG-03"
    assert "p3-c1" not in els and "p4-c1" not in els  # captions that found their picture are not duplicated as text
    rows = [e for e in els.values() if e.modality == "table_row"]
    assert [e.text for e in rows] == ["Steady green | Power supplied", "Flashing amber | Fault detected"]
    assert rows[0].meta["header"] == ["LED state", "Meaning"] and rows[0].element_id == "p5-tab1-r1"


def test_figures_are_found_above_or_below_with_the_largest_picture_kept_and_icons_ignored(extracted):
    figs = {e.element_id: e for e in extracted[2] if e.modality == "figure"}
    assert set(figs) == {"FIG-01", "FIG-02", "FIG-01b"}  # a repeated number gets a suffix, nothing crashes
    # FIG-03 is absent: its only pictures are a 20 pt icon and a 30 px image
    assert figs["FIG-01"].meta["width"] == 300 and figs["FIG-01"].page == 3  # not the 100 px one, not the icon
    assert figs["FIG-01"].text == "FIGURE 1 Port-side view" and figs["FIG-02"].page == 4  # caption above
    assert figs["FIG-01b"].page == 6 and figs["FIG-01b"].text == "FIGURE 1 Rack view"
    import os
    assert all(os.path.exists(f.image_path) for f in figs.values())


def test_a_reference_to_a_figure_is_a_link(extracted):
    chunk = next(e for e in extracted[2] if e.modality == "text" and "two rails" in e.text)
    assert "FIG-01" in chunk.links


def test_the_figure_number_is_normalised():
    assert ex.caption_id(ex.CAPTION_RE.match("FIGURE 7 Something")) == "FIG-07"
    assert ex.caption_id(ex.CAPTION_RE.match("FIG-02 : legende")) == "FIG-02"
    assert ex.CAPTION_RE.match("Figure 7 text") is None and ex.CAPTION_RE.match("FIGURES are shown") is None


def test_small_documents_have_no_running_lines():
    doc = pymupdf.open()
    for _ in range(3):
        doc.new_page().insert_text((50, 30), "Same line", fontsize=9)
    assert ex.repeated_lines(doc) == set()


def test_the_summary_fits_a_screen(extracted):
    text = ex.summary(*extracted)
    assert "document_id=BROCADEG620" in text and "figure=3" in text and "FIG-02(p4)" in text
    assert "text chunk length" in text and len(text.splitlines()) <= 20
