"""Administrator-only local PDF ingestion. No cloud calls, ticket writes or replacements.
Uploaded documents are text-only, explicitly selected references, not a new equipment family.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

MAX_BYTES = 25 * 1024 * 1024
MAX_PAGES = 300
MAX_CHARS = 1_500_000
MAX_CHUNKS = 2000
CHUNK = 1100
OVERLAP = 120
UPLOAD_KIND = "uploaded_pdf"
UPLOAD_ID = re.compile(r"PDF-[A-F0-9]{24}\Z")
REQUIRED = {"admin", "maintenance"}


class DocumentError(ValueError):
    """Fixed operator-facing validation message; never contains PDF text or credentials."""


@dataclass(frozen=True)
class Passage:
    element_id: str
    page: int
    text: str


@dataclass(frozen=True)
class Imported:
    document_id: str
    status: str
    pages: int
    text_pages: int
    chunks: int
    sha256: str


def is_uploaded_id(value):
    return isinstance(value, str) and UPLOAD_ID.fullmatch(value) is not None


def may_manage_documents(user, store=None):
    # The UI's authenticated session is necessary but not sufficient: re-read
    # the local account before each management operation to reject revocation.
    if not isinstance(user, dict) or not isinstance(user.get("id"), str) or not user["id"]:
        return False
    groups = user.get("groups")
    if not isinstance(groups, (list, tuple)) or not all(isinstance(g, str) for g in groups):
        return False
    if not REQUIRED.issubset(groups):
        return False
    try:
        if store is None:
            from MantiClone.agent.login import UserStore
            store = UserStore()
        current = store.list_users().get(user["id"], [])
        return isinstance(current, list) and REQUIRED.issubset(current) and set(groups) == set(current)
    except Exception:
        return False


def require_admin(user, store=None):
    if not may_manage_documents(user, store):
        raise PermissionError("Document management requires a current administrator account.")


def safe_title(name):
    if not isinstance(name, str):
        raise DocumentError("Invalid PDF filename.")
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    if not name.casefold().endswith(".pdf"):
        raise DocumentError("Only PDF files are accepted.")
    title = " ".join("".join(c if unicodedata.category(c)[0] != "C" else " " for c in name[:-4]).split())
    title = "".join(c if c.isalnum() or c in " ._()-" else "_" for c in title)[:116].strip()
    if not title or title in (".", ".."):
        title = "Document"
    return title + ".pdf"


def identity(data):
    if not isinstance(data, bytes) or not data or len(data) > MAX_BYTES or not data.startswith(b"%PDF-"):
        raise DocumentError("A valid PDF of at most 25 MiB is required.")
    digest = hashlib.sha256(data).hexdigest()
    return "PDF-" + digest[:24].upper(), digest


def split_text(text):
    # Keep exact page-local normalized text, no LLM paraphrasing. The overlap
    # preserves short sentences across chunk boundaries; never cross pages.
    start = 0
    while start < len(text):
        end = min(start + CHUNK, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + CHUNK // 2, end)
            if boundary > start:
                end = boundary
        yield text[start:end].strip()
        if end >= len(text):
            break
        start = max(start + 1, end - OVERLAP)
        boundary = text.find(" ", start, end)
        if boundary >= 0:
            start = boundary + 1


def extract_text(data):
    identity(data)
    import pymupdf
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        raise DocumentError("PDF could not be opened.") from None
    try:
        with doc:
            if not doc.is_pdf or doc.needs_pass:
                raise DocumentError("Encrypted or invalid PDFs are not supported.")
            pages = len(doc)
            if not 1 <= pages <= MAX_PAGES:
                raise DocumentError("PDF must contain 1 to 300 pages.")
            chunks, total, text_pages = [], 0, 0
            for page in doc:
                raw = page.get_text("text", sort=True)
                text = " ".join("".join(c if unicodedata.category(c)[0] != "C" else " " for c in raw).split())
                total += len(text)
                if total > MAX_CHARS:
                    raise DocumentError("PDF text exceeds the local indexing limit.")
                if not text:
                    continue
                text_pages += 1
                for i, part in enumerate(split_text(text), 1):
                    if part:
                        chunks.append(Passage(f"p{page.number+1}-s{i}", page.number+1, part))
                    if len(chunks) > MAX_CHUNKS:
                        raise DocumentError("PDF contains too many text chunks.")
            if not chunks or total < 30:
                raise DocumentError("No usable text found. Scanned PDFs require OCR before upload.")
            return pages, text_pages, chunks
    except DocumentError:
        raise
    except Exception:
        raise DocumentError("PDF text extraction failed.") from None


def store_original(data, digest, directory):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    target = root / (digest + ".pdf")
    if target.exists():
        if not target.is_file() or target.is_symlink() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise DocumentError("Existing PDF archive does not match its checksum.")
        return target
    # All filenames are server-generated. Atomic rename avoids partial files.
    fd, tmp = tempfile.mkstemp(prefix=".pdf-", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return target


def validate_vectors(vectors, count):
    if len(vectors) != count:
        raise DocumentError("Embedding count mismatch.")
    if any(len(v) != 384 or not all(math.isfinite(float(x)) for x in v) for v in vectors):
        raise DocumentError("Invalid local embedding vector.")


def catalog(user, *, store=None, connect_fn=None):
    require_admin(user, store)
    if connect_fn is None:
        from MantiClone.ingest.load import connect as connect_fn
    with connect_fn() as conn:
        rows = conn.execute(
            "SELECT d.document_id,d.title,d.revision,COUNT(e.id),COUNT(t.element_pk),COUNT(DISTINCT e.page) "
            "FROM documents d LEFT JOIN elements e ON e.document_id=d.document_id AND e.revision=d.revision "
            "LEFT JOIN text_embeddings t ON t.element_pk=e.id "
            "WHERE (d.document_id=ANY(%s) OR (d.equipment_type=%s AND d.document_id ~ %s)) "
            "GROUP BY d.document_id,d.title,d.revision ORDER BY d.document_id,d.revision",
            (["BROCADEG620", "SAN-MAN-001"], UPLOAD_KIND, "^PDF-[A-F0-9]{24}$")).fetchall()
    require_admin(user, store)
    return [{"ID": d, "PDF": title or d, "Revision": rev, "Elements": n,
             "Text embeddings": v, "Pages indexees": p, "Etat": "Indexe" if n and n == v else "Incomplet"}
            for d, title, rev, n, v, p in rows]


def ingest(user, name, data, *, store=None, connect_fn=None, embed=None, jsonb=None,
           upload_dir="data/raw/uploads"):
    """All DB writes in a single transaction. Reupload is idempotent; no DELETE.
    The original may remain on disk after a DB failure, available for retry.
    """
    require_admin(user, store)
    title = safe_title(name)
    doc_id, digest = identity(data)
    if connect_fn is None or embed is None:
        from MantiClone.ingest import load
        connect_fn = connect_fn or load.connect
        embed = embed or load.default_embedder()
    if jsonb is None:
        from psycopg.types.json import Jsonb
        jsonb = Jsonb
    # Validate and extract before opening a database transaction.
    pages, text_pages, chunks = extract_text(data)
    require_admin(user, store)
    with connect_fn() as conn:
        # Per-upload transaction lock also protects same-content concurrent uploads.
        lock = int.from_bytes(bytes.fromhex(digest[:16]), "big", signed=True)
        conn.execute("SELECT pg_advisory_xact_lock(%s::bigint)", (lock,))
        existing = conn.execute("SELECT document_id FROM documents WHERE sha256=%s ORDER BY document_id LIMIT 1",
                                (digest,)).fetchone()
        if existing:
            require_admin(user, store)
            return Imported(existing[0], "unchanged", pages, text_pages, 0, digest)
        if conn.execute("SELECT 1 FROM documents WHERE document_id=%s", (doc_id,)).fetchone():
            raise DocumentError("Document identifier conflict; no document was replaced.")
        require_admin(user, store)
        store_original(data, digest, upload_dir)
        conn.execute("INSERT INTO documents (document_id,revision,sha256,title,equipment_type) VALUES (%s,%s,%s,%s,%s)",
                     (doc_id, "1", digest, title, UPLOAD_KIND))
        for start in range(0, len(chunks), 32):
            batch = chunks[start:start+32]
            require_admin(user, store)
            vectors = embed(["passage: " + p.text for p in batch])
            validate_vectors(vectors, len(batch))
            for p, vector in zip(batch, vectors):
                pk = conn.execute("INSERT INTO elements (document_id,revision,element_id,page,modality,text,acl_groups,links,meta) "
                                  "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                                  (doc_id, "1", p.element_id, p.page, "text", p.text, ["maintenance"], [],
                                   jsonb({"embed_model": "intfloat/multilingual-e5-small", "uploaded_pdf": True}))).fetchone()[0]
                conn.execute("INSERT INTO text_embeddings (element_pk,embedding) VALUES (%s,%s)", (pk, vector))
        require_admin(user, store)
    return Imported(doc_id, "loaded", pages, text_pages, len(chunks), digest)


def render_documents(st, user, audit):
    if not may_manage_documents(user):
        st.error("Acces administrateur requis.")
        return
    st.subheader("Gestion des documents PDF")
    st.caption("Les nouveaux PDF sont indexes localement et accessibles aux comptes maintenance. "
               "Choisissez explicitement le document dans Chat. Aucun ticket ni diagnostic visuel n'est cree pour ces references.")
    notice = st.session_state.pop("document_upload_notice", None)
    if notice:
        st.success(notice)
    try:
        rows = catalog(user)
        st.dataframe(rows, hide_index=True, use_container_width=True) if rows else st.info("Aucun document indexe.")
    except Exception:
        st.error("Catalogue indisponible. Verifiez PostgreSQL.")
        return
    with st.expander("+ Ajouter un PDF"):
        st.caption("PDF avec texte, 25 Mio et 300 pages maximum. Les pages sans texte ne sont pas indexees. "
                   "Pas d'OCR ni d'indexation d'images dans cette version.")
        with st.form("admin_pdf_upload", clear_on_submit=True):
            upload = st.file_uploader("Document PDF", type=["pdf"], key="admin_pdf_file")
            confirmed = st.checkbox("Je suis autorise a indexer ce document pour le groupe maintenance.")
            go = st.form_submit_button("Indexer le PDF")
        if not go:
            return
        if upload is None or not confirmed:
            st.warning("Choisissez un PDF et confirmez son autorisation.")
            return
        if upload.size > MAX_BYTES:
            st.error("PDF trop volumineux.")
            return
        try:
            with st.spinner("Extraction et indexation locales..."):
                result = ingest(user, upload.name, upload.getvalue())
        except (DocumentError, PermissionError) as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            audit.log_event("document_index_failed", user, error=type(exc).__name__)
            st.error("Indexation interrompue. Aucun document incomplet n'est publie.")
            return
        audit.log_event("document_indexed" if result.status == "loaded" else "document_duplicate", user,
                        document_id=result.document_id, document_sha256=result.sha256[:16], chunks=result.chunks,
                        pages=result.pages, text_pages=result.text_pages)
        st.session_state["document_upload_notice"] = (
            f"{result.document_id} : deja indexe." if result.status == "unchanged" else
            f"{result.document_id} : {result.chunks} segments, {result.text_pages}/{result.pages} pages avec texte indexees.")
        st.rerun()
