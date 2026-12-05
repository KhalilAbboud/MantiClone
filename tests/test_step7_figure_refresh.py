"""Masked figures must reproduce the appearance of the actual PDF page."""
import hashlib
import io
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from PIL import Image, ImageDraw
from MantiClone.ingest.extract import extract_pdf
from MantiClone.ingest import refresh_figures as rf


def masked_pdf(path):
    im = Image.new("RGBA", (240, 160), (0, 0, 0, 0))
    d = ImageDraw.Draw(im); d.rectangle((30, 40, 210, 120), outline=(0, 0, 0, 255), width=4)
    buf = io.BytesIO(); im.save(buf, "PNG")
    with pymupdf.open() as doc:
        page = doc.new_page(); page.insert_text((40, 50), "SW-MAN-002 Revision 1.1")
        page.insert_image(pymupdf.Rect(50, 100, 290, 260), stream=buf.getvalue())
        page.insert_text((50, 280), "FIGURE 1 Front brackets")
        doc.save(path)
    return path


def test_transparent_pdf_image_renders_on_white_and_keeps_legacy_file(tmp_path):
    pdf = masked_pdf(tmp_path / "test.pdf")
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    old = tmp_path / "figs" / "doc-SW-MAN-002" / "rev-1.1" / digest / "FIG-01.png"
    old.parent.mkdir(parents=True); old.write_bytes(b"old raw figure")
    _, _, elements = extract_pdf(pdf, tmp_path / "figs")
    f = next(e for e in elements if e.modality == "figure")
    assert f.element_id == "FIG-01" and f.text == "FIGURE 1 Front brackets"
    assert Path(f.image_path).parent.name == "render-v2" and old.read_bytes() == b"old raw figure"
    with Image.open(f.image_path) as im:
        assert im.convert("RGB").getpixel((3, 3)) == (255, 255, 255)
        assert f.meta["width"] == im.width and f.meta["height"] == im.height
        assert im.convert("L").getextrema()[0] == 0


class FakeConn:
    def __init__(self, sha, rows):
        self.sha, self.rows, self.calls = sha, rows, []
    def execute(self, sql, params):
        self.calls.append((sql, params))
        return SimpleNamespace(fetchone=lambda: (self.sha,), fetchall=lambda: self.rows)


def setup(tmp_path):
    pdf = masked_pdf(tmp_path / "test.pdf")
    old = tmp_path / "old.png"; old.write_bytes(b"old raw figure")
    rows = [(1, "FIG-01", 1, "FIGURE 1 Front brackets", str(old),
             {"ocr_text": "old", "ocr_key": "old", "vlm_description": "old", "clip_key": "old", "custom": "keep"})]
    return pdf, old, rows


def test_refresh_updates_only_matching_figure_and_clears_stale_indexes(tmp_path, monkeypatch):
    pdf, old, rows = setup(tmp_path)
    conn = FakeConn(hashlib.sha256(pdf.read_bytes()).hexdigest(), rows)
    seen = []
    monkeypatch.setattr(rf, "ocr_run", lambda c, fn, **kw: seen.append(kw) or {"read": 1})
    out = rf.refresh_figures(conn, pdf, embed="embed", ocr_fn="ocr", engine="test", fig_dir=tmp_path / "figs")
    assert out["refreshed"] == 1 and out["document_id"] == "SW-MAN-002"
    assert old.read_bytes() == b"old raw figure"
    updates = [p for s, p in conn.calls if s.startswith("UPDATE elements")]
    path, meta, pk = updates[0]
    assert Path(path).is_file() and Path(path) != old and pk == 1
    assert meta.obj["custom"] == "keep" and not set(meta.obj) & {"ocr_key", "ocr_text", "vlm_description", "clip_key"}
    assert any(s == "DELETE FROM image_embeddings WHERE element_pk=%s" and p == (1,) for s, p in conn.calls)
    assert seen[0]["document_id"] == "SW-MAN-002" and "commit" not in seen[0]
    assert not any(s.startswith("DELETE FROM documents") for s, p in conn.calls)


@pytest.mark.parametrize("failure", ["sha", "identity"])
def test_refresh_refuses_wrong_pdf_or_changed_figure_identity(tmp_path, monkeypatch, failure):
    pdf, old, rows = setup(tmp_path)
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    conn = FakeConn("bad" if failure == "sha" else digest, [] if failure == "identity" else rows)
    monkeypatch.setattr(rf, "ocr_run", lambda *a, **kw: pytest.fail("must not modify"))
    with pytest.raises(ValueError):
        rf.refresh_figures(conn, pdf, embed=None, ocr_fn=None, engine="test", fig_dir=tmp_path / "figs")
    assert old.read_bytes() == b"old raw figure" and all(s.startswith("SELECT") for s,p in conn.calls)


def test_refresh_transaction_in_real_postgres(isolated_index_conn, tmp_path):
    import numpy as np
    from psycopg.types.json import Jsonb
    from MantiClone.ingest.load import load_pdf
    from MantiClone.retrieval.visual_match import make_visual_match_fn
    conn = isolated_index_conn
    pdf = masked_pdf(tmp_path / "test.pdf")
    def embed(texts):
        return np.ones((len(texts), 384), dtype=np.float32)
    assert load_pdf(conn, pdf, embed, tmp_path / "initial") == "loaded"
    pk, correct = conn.execute("SELECT id,image_path FROM elements WHERE modality='figure'").fetchone()
    old = tmp_path / "old.png"
    Image.new("RGB", (240,160), "black").save(old)
    conn.execute("UPDATE elements SET image_path=%s, meta=meta || %s WHERE id=%s",
                 (str(old), Jsonb({"ocr_key":"old", "ocr_text":"stale", "clip_key":"old"}), pk))
    conn.execute("INSERT INTO image_embeddings(element_pk,embedding) VALUES (%s,%s)",
                 (pk, np.ones(512, dtype=np.float32)))
    out = rf.refresh_figures(conn, pdf, embed=embed, ocr_fn=lambda _: "Front brackets", engine="test", fig_dir=tmp_path / "figs", cache_dir=tmp_path / "cache")
    assert out["refreshed"] == 1
    path, meta = conn.execute("SELECT image_path,meta FROM elements WHERE id=%s", (pk,)).fetchone()
    assert Path(path).read_bytes() == Path(correct).read_bytes() and old.exists()
    assert meta["ocr_text"] == "Front brackets" and "clip_key" not in meta
    assert conn.execute("SELECT count(*) FROM image_embeddings WHERE element_pk=%s", (pk,)).fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM text_embeddings WHERE element_pk=%s", (pk,)).fetchone()[0] == 1
    match = make_visual_match_fn(conn)(Path(path).read_bytes(), ["maintenance"], document_ids=["SW-MAN-002"])
    assert match and match.figure.element_id == "FIG-01"
    assert make_visual_match_fn(conn)(Path(path).read_bytes(), ["visitor"], document_ids=["SW-MAN-002"]) is None
    assert rf.refresh_figures(conn, pdf, embed=embed, ocr_fn=lambda _: pytest.fail("already refreshed"), engine="test", fig_dir=tmp_path / "figs", cache_dir=tmp_path / "cache")["refreshed"] == 0
