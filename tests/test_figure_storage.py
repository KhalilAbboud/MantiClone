"""Figure IDs are local to a document; disk paths must not collide."""
import io
from pathlib import Path

import pymupdf
from PIL import Image

from MantiClone.ingest.extract import extract_pdf


def manual(path, doc_id, revision, color):
    buf = io.BytesIO()
    Image.new("RGB", (200, 120), color).save(buf, "PNG")
    with pymupdf.open() as doc:
        p = doc.new_page()
        p.insert_text((50, 100), f"{doc_id} Revision {revision}", fontsize=11)
        p.insert_image(pymupdf.Rect(50, 150, 250, 270), stream=buf.getvalue())
        p.insert_text((50, 290), "FIGURE 1 Front panel", fontsize=10)
        doc.save(path)
    return path


def figure(pdf, root):
    return next(e for e in extract_pdf(pdf, root)[2] if e.modality == "figure")


def test_manuals_with_same_figure_id_do_not_overwrite_each_other_or_legacy(tmp_path):
    root = tmp_path / "figures"
    root.mkdir()
    legacy = root / "FIG-01.png"
    legacy.write_bytes(b"legacy SAN image")
    san = manual(tmp_path / "san.pdf", "SAN-MAN-001", "1.1", "red")
    switch = manual(tmp_path / "switch.pdf", "SW-MAN-002", "1.1", "blue")
    a = figure(san, root)
    a_path = Path(a.image_path)
    original = a_path.read_bytes()
    b = figure(switch, root)
    b_path = Path(b.image_path)
    assert a.element_id == b.element_id == "FIG-01"
    assert a_path != b_path and a_path != legacy and b_path != legacy
    assert a_path.read_bytes() == original and legacy.read_bytes() == b"legacy SAN image"
    with Image.open(a_path) as im:
        assert im.getpixel((0, 0)) == (255, 0, 0)
    with Image.open(b_path) as im:
        assert im.getpixel((0, 0)) == (0, 0, 255)
    assert root in a_path.parents and root in b_path.parents
    assert figure(san, root).image_path == a.image_path


def test_modified_pdf_with_same_document_and_revision_preserves_old_image(tmp_path):
    root = tmp_path / "figures"
    pdf = tmp_path / "guide.pdf"
    manual(pdf, "SW-MAN-002", "1.1", "red")
    old = Path(figure(pdf, root).image_path)
    old_bytes = old.read_bytes()
    pdf.unlink()
    manual(pdf, "SW-MAN-002", "1.1", "blue")
    new = Path(figure(pdf, root).image_path)
    assert new != old and old.read_bytes() == old_bytes
    assert new.read_bytes() != old_bytes
    # The same PDF bytes, even in a different location, are stable for an explicit document ID.
    copy = tmp_path / "copy.pdf"
    copy.write_bytes(pdf.read_bytes())
    assert Path(figure(copy, root).image_path) == new
    pdf.unlink()
    manual(pdf, "SW-MAN-002", "1.2", "green")
    revised = Path(figure(pdf, root).image_path)
    assert revised not in (old, new)
    assert old.read_bytes() == old_bytes


def test_figure_probe_requires_exact_path_when_id_is_ambiguous(tmp_path):
    import importlib.util
    import pytest

    script = Path(__file__).resolve().parents[1] / "scripts" / "describe_figure.py"
    spec = importlib.util.spec_from_file_location("describe_figure", script)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    root = tmp_path / "figures"
    root.mkdir()
    legacy = root / "FIG-01.png"
    legacy.write_bytes(b"legacy")
    assert probe.resolve_figure("FIG-01", root) == legacy
    new = Path(figure(manual(tmp_path / "switch.pdf", "SW-MAN-002", "1.1", "blue"), root).image_path)
    with pytest.raises(ValueError, match="Ambiguous figure") as err:
        probe.resolve_figure("FIG-01", root)
    assert str(legacy) in str(err.value) and str(new) in str(err.value)
    assert probe.resolve_figure(str(new), root) == new
    assert probe.resolve_figure(str(legacy), root) == legacy
    with pytest.raises(FileNotFoundError):
        probe.resolve_figure("FIG-99", root)
