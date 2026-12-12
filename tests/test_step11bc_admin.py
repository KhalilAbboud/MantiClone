"""Offline tests: local synthetic PDFs, fake SQL transactions, no cloud or model downloads."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

import pymupdf
import pytest
from MantiClone.agent import document_admin as adm
from MantiClone.ingest.embedding_cache import LazyEmbedder
from _installer_fixtures import step11bc as installer
ADMIN = {"id": "admin", "groups": ["admin", "maintenance"]}
TECH = {"id": "tech-1", "groups": ["maintenance"]}
STORE = NS(list_users=lambda: {"admin": ["admin", "maintenance"], "tech-1": ["maintenance"]})


def pdf(*texts, encrypted=False):
    with pymupdf.open() as d:
        for text in texts:
            page = d.new_page()
            if text:
                page.insert_text((70, 72), text, fontsize=10)
        opts = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "owner_pw": "owner-secret", "user_pw": "user-secret"} if encrypted else {}
        return d.tobytes(**opts)


DATA = pdf("Fictional testing document. The inlet connector is type C14.", "", "Another test reference: approved ambient limit is 35 C.")
DOC, SHA = adm.identity(DATA)


@pytest.mark.parametrize("user", [TECH, {"id": "guest", "groups": ["visitor"]}, {"id": "tech-1", "groups": ["admin", "maintenance"]},
    {"id": "admin", "groups": ["admin"]}, {"id": "admin", "groups": "admin,maintenance"}, {}, None])
def test_management_denied_before_io(user):
    def forbid(): pytest.fail("unauthorized database or model access")
    assert not adm.may_manage_documents(user, STORE)
    with pytest.raises(PermissionError): adm.ingest(user, "test.pdf", DATA, store=STORE, connect_fn=forbid)
    with pytest.raises(PermissionError): adm.catalog(user, store=STORE, connect_fn=forbid)


def test_admin_and_revocation():
    assert adm.may_manage_documents(ADMIN, STORE)
    assert not adm.may_manage_documents(ADMIN, NS(list_users=lambda: {"admin": ["maintenance"]}))


@pytest.mark.parametrize("data", [b"", b"not a PDF", b"%PDF-1.7 corrupt", pdf("", ""), pdf("Valid text here but password protected.", encrypted=True)])
def test_invalid_or_unreadable_pdf(data):
    with pytest.raises(adm.DocumentError): adm.extract_text(data)


def test_page_provenance_and_blank_pages():
    pages, text_pages, chunks = adm.extract_text(DATA)
    assert (pages, text_pages) == (3, 2)
    assert [p.element_id for p in chunks] == ["p1-s1", "p3-s1"]
    assert "C14" in chunks[0].text and "35 C" in chunks[1].text
    assert adm.is_uploaded_id(DOC) and not adm.is_uploaded_id("SAN-MAN-001")


def test_chunks_bounded_and_complete():
    text = " ".join(f"word{i:04d}" for i in range(500))
    chunks = list(adm.split_text(text))
    assert all(0 < len(c) <= adm.CHUNK and c in text for c in chunks)
    assert set(text.split()).issubset({w for c in chunks for w in c.split()})


def test_title_never_path_or_markup():
    assert adm.safe_title(r"..\..\NVIDIA DGX.pdf") == "NVIDIA DGX.pdf"
    assert "<" not in adm.safe_title("<script>.pdf")
    with pytest.raises(adm.DocumentError): adm.safe_title("thing.exe")


def test_limits(monkeypatch):
    monkeypatch.setattr(adm, "MAX_BYTES", 10)
    with pytest.raises(adm.DocumentError): adm.identity(DATA)


def test_original_archive_is_digest_addressed(tmp_path):
    path = adm.store_original(DATA, SHA, tmp_path)
    assert path.name == SHA + ".pdf" and path.read_bytes() == DATA
    assert adm.store_original(DATA, SHA, tmp_path) == path
    path.write_bytes(b"wrong")
    with pytest.raises(adm.DocumentError): adm.store_original(DATA, SHA, tmp_path)


class DB:
    def __init__(self, existing=None, conflict=False):
        self.calls = []
        self.existing, self.conflict = existing, conflict
        self.committed = self.rolled_back = False
        self.i = 0
    @contextmanager
    def connect(self):
        try:
            yield self
        except Exception:
            self.rolled_back = True
            raise
        else:
            self.committed = True
    def execute(self, sql, params):
        self.calls.append((sql, params))
        row = None
        if sql.startswith("SELECT document_id FROM documents WHERE sha256"):
            row = (self.existing,) if self.existing else None
        elif sql.startswith("SELECT 1 FROM documents"):
            row = (1,) if self.conflict else None
        elif sql.startswith("INSERT INTO elements"):
            self.i += 1
            row = (self.i,)
        return NS(fetchone=lambda: row, fetchall=lambda: [(DOC, "Test.pdf", "1", 2, 2, 2)])


def embed(texts):
    assert all(t.startswith("passage: ") for t in texts)
    return [[0.0] * 384 for _ in texts]


def ingest(db, tmp_path, fn=embed, store=STORE):
    return adm.ingest(ADMIN, "Test.pdf", DATA, store=store, connect_fn=db.connect,
                      embed=fn, jsonb=lambda d: d, upload_dir=tmp_path)


def test_transaction_and_acl(tmp_path):
    db = DB()
    result = ingest(db, tmp_path)
    assert result.status == "loaded" and result.chunks == 2 and db.committed
    assert (tmp_path / (SHA + ".pdf")).read_bytes() == DATA
    assert db.calls[0][0].startswith("SELECT pg_advisory_xact_lock")
    assert not any(s.startswith("DELETE") for s, _ in db.calls)
    elements = [p for s,p in db.calls if s.startswith("INSERT INTO elements")]
    assert all(p[0] == DOC and p[6] == ["maintenance"] for p in elements)
    assert len([p for s,p in db.calls if s.startswith("INSERT INTO text_embeddings")]) == 2


def test_duplicate_never_embeds_or_writes(tmp_path):
    db = DB(existing="BROCADEG620")
    result = ingest(db, tmp_path, lambda _: pytest.fail("duplicate must not embed"))
    assert result.status == "unchanged" and result.document_id == "BROCADEG620"
    assert not any(s.startswith("INSERT") for s, _ in db.calls)
    assert not list(tmp_path.iterdir())


def test_identifier_conflict_never_replaces(tmp_path):
    db = DB(conflict=True)
    with pytest.raises(adm.DocumentError): ingest(db, tmp_path)
    assert db.rolled_back and not db.committed
    assert not any(s.startswith("INSERT") for s, _ in db.calls)


@pytest.mark.parametrize("bad", [[], [[0.0]], [[float("nan")]*384]*2])
def test_invalid_embeddings_abort_transaction(tmp_path, bad):
    db = DB()
    with pytest.raises(adm.DocumentError): ingest(db, tmp_path, lambda _: bad)
    assert db.rolled_back and not db.committed


def test_revoked_during_embedding_rolls_back(tmp_path):
    db = DB()
    users = {"admin": ["admin", "maintenance"]}
    def revoke(texts):
        users["admin"] = ["maintenance"]
        return embed(texts)
    with pytest.raises(PermissionError): ingest(db, tmp_path, revoke, NS(list_users=lambda: users))
    assert db.rolled_back and not db.committed


def test_catalog_counts_without_writes():
    db = DB()
    assert adm.catalog(ADMIN, store=STORE, connect_fn=db.connect)[0]["Etat"] == "Indexe"
    assert len(db.calls) == 1 and db.calls[0][0].startswith("SELECT")


def test_lazy_singleton_serializes_concurrent_calls():
    builds, calls = [], []
    def factory():
        builds.append(1)
        def encode(texts, **kw):
            calls.append(kw)
            return list(texts)
        return NS(encode=encode)
    lazy = LazyEmbedder(factory)
    assert not builds and lazy([]) == []
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(lazy, [[str(i)] for i in range(12)])) == [[str(i)] for i in range(12)]
    assert len(builds) == 1 and len(calls) == 12
    assert all(x == {"normalize_embeddings": True, "batch_size": 8, "show_progress_bar": False} for x in calls)
    lazy.warmup()
    assert len(builds) == 1


def test_failed_model_load_can_retry():
    attempts = []
    def factory():
        attempts.append(1)
        if len(attempts) == 1: raise RuntimeError("load failed")
        return NS(encode=lambda texts, **kw: texts)
    lazy = LazyEmbedder(factory)
    with pytest.raises(RuntimeError): lazy.warmup()
    assert lazy(["q"]) == ["q"] and len(attempts) == 2


def test_installer_backup_and_idempotence(tmp_path):
    original = b"old"
    p = tmp_path / "a.py"
    p.write_bytes(original)
    installer.apply(tmp_path, {"a.py": (original, b"new")})
    assert p.read_bytes() == b"new"
    import zipfile
    with zipfile.ZipFile(tmp_path / installer.BACKUP) as z:
        assert z.read("a.py") == original
    assert installer.once("new", "old", "new") == "new"
    with pytest.raises(ValueError): installer.once("unknown", "old", "new")
