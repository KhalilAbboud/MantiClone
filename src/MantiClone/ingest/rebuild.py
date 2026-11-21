"""Reproducible index rebuild logic for MantiDoc / MantiClone."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import psycopg
import yaml
from dotenv import load_dotenv

from .describe import DEFAULT_VLM_MODEL, PROMPT_FILE, ollama_describer, run as run_describe
from .load import connect, default_embedder, load_pdf
from .clip_index import run as clip_run
from .ocr import run as ocr_run, tesseract_ocr
from MantiClone.retrieval.clip import IMAGE_MODEL, image_encoder

DEFAULT_PDF = Path("data/raw/Manuel_Maintenance_SAN_Projet_Integrateur.pdf")
MIGRATIONS_DIR = Path("db/init")


def describe_target() -> str:
    """Host and database name the rebuild will touch (never the password)."""
    u = urlparse(os.environ.get("DATABASE_URL", ""))
    return f"{u.hostname or '?'}:{u.port or '?'}/{u.path.lstrip('/') or '?'}"


def apply_migrations(conn: psycopg.Connection, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    """Applies SQL migration files from db/init in lexical order."""
    applied = []
    for sql_file in sorted(Path(migrations_dir).glob("*.sql")):
        sql = sql_file.read_text(encoding="utf-8")
        conn.execute(sql)
        applied.append(sql_file.name)
    conn.commit()
    return applied


def drop_index_tables(conn: psycopg.Connection) -> None:
    """Drops existing index tables for a clean rebuild."""
    conn.execute("DROP TABLE IF EXISTS text_embeddings CASCADE")
    conn.execute("DROP TABLE IF EXISTS image_embeddings CASCADE")
    conn.execute("DROP TABLE IF EXISTS elements CASCADE")
    conn.execute("DROP TABLE IF EXISTS documents CASCADE")
    conn.commit()


def pick_document(rows: list[tuple], title: str) -> tuple:
    """rows: (document_id, revision, sha256, title). Matches by title; a lone document is accepted; anything else is
    ambiguous and must not be guessed."""
    for row in rows:
        if row[3] == title:
            return row[:3]
    if len(rows) == 1:
        return rows[0][:3]
    raise RuntimeError(f"cannot tell which document to verify ({len(rows)} documents, none titled {title!r})")


def check_counts(counts: dict[str, int]) -> None:
    """Explicit raises (an assert disappears under python -O)."""
    if counts["documents"] < 1:
        raise RuntimeError("No document found in documents table")
    if counts["elements"] <= 0:
        raise RuntimeError("No elements found in elements table")
    if counts["elements"] != counts["text_embeddings"]:
        raise RuntimeError(f"Embedding count mismatch: elements={counts['elements']} "
                           f"text_embeddings={counts['text_embeddings']}")


def verify_index(conn: psycopg.Connection, doc_id: str) -> dict[str, int]:
    """Verifies counts and integrity of loaded elements and embeddings."""
    counts = {}
    counts["documents"] = conn.execute(
        "SELECT count(*) FROM documents WHERE document_id=%s", (doc_id,)
    ).fetchone()[0]
    counts["elements"] = conn.execute(
        "SELECT count(*) FROM elements WHERE document_id=%s", (doc_id,)
    ).fetchone()[0]
    counts["text_embeddings"] = conn.execute(
        "SELECT count(*) FROM text_embeddings te JOIN elements e ON te.element_pk=e.id "
        "WHERE e.document_id=%s", (doc_id,)
    ).fetchone()[0]
    counts["figures"] = conn.execute(
        "SELECT count(*) FROM elements WHERE document_id=%s AND modality='figure'", (doc_id,)
    ).fetchone()[0]
    counts["described_figures"] = conn.execute(
        "SELECT count(*) FROM elements WHERE document_id=%s AND modality='figure' "
        "AND (meta->>'vlm_generated')::boolean IS TRUE", (doc_id,)
    ).fetchone()[0]
    return counts


def rebuild(
    pdf_path: Path = DEFAULT_PDF,
    drop: bool = False,
    run_vlm: bool = True,
    fig_dir: str = "data/processed/figures",
    embedder=None,
    describer=None,
    run_ocr: bool = False,  # the command line turns it on (--no-ocr to skip); library callers opt in
    ocr_fn=None,
    run_clip: bool = False,  # same convention as run_ocr
    clip_fn=None,
    migrations_dir: Path = MIGRATIONS_DIR,
) -> dict:
    load_dotenv()
    t0 = time.time()
    pdf = Path(pdf_path)
    if not pdf.exists():
        raise FileNotFoundError(f"PDF manual not found: {pdf}")

    with connect() as conn:
        if drop:
            print(f"1. Dropping existing index tables in {describe_target()}...")
            drop_index_tables(conn)

        print("2. Ensuring database schema & migrations...")
        applied = apply_migrations(conn, migrations_dir=migrations_dir)
        print(f"   Applied migrations: {', '.join(applied)}")

        print(f"3. Ingesting manual: {pdf.name}...")
        embed = embedder if embedder is not None else default_embedder()
        status = load_pdf(conn, pdf, embed=embed, fig_dir=fig_dir)
        conn.commit()
        print(f"   Load status: {status}")

        doc_id, revision, sha256 = pick_document(
            conn.execute("SELECT document_id, revision, sha256, title FROM documents").fetchall(), pdf.name)

        vlm_counts = {"described": 0, "cached": 0, "skipped": 0}
        if run_vlm:
            print("4. Describing figures with VLM (cached)...")
            if describer is None:
                from ollama import Client
                prompt = yaml.safe_load(PROMPT_FILE.read_text(encoding="utf-8"))
                model = os.environ.get("VLM_MODEL", DEFAULT_VLM_MODEL)
                client = Client(host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), timeout=1200)
                describe_fn = ollama_describer(client, model, prompt["text"])
                vlm_counts = run_describe(conn, describe_fn, embed=embed, model=model,
                                          prompt_version=prompt.get("version", "v1"), commit=True)
            else:
                vlm_counts = run_describe(conn, describer, embed=embed, commit=True)
            print(f"   VLM counts: {vlm_counts}")
        else:
            print("4. Skipping VLM figure descriptions (--no-vlm).")

        ocr_counts = {"read": 0, "cached": 0, "skipped": 0, "empty": 0}
        if run_ocr:
            print("5. Reading figure text with OCR (cached)...")
            if ocr_fn is None:
                ocr_fn, engine = tesseract_ocr()
            else:
                engine = "custom"
            ocr_counts = ocr_run(conn, ocr_fn, embed=embed, engine=engine, commit=True)
            print(f"   OCR counts: {ocr_counts}")
        else:
            print("5. Skipping figure OCR (--no-ocr).")

        clip_counts = {"encoded": 0, "skipped": 0}
        if run_clip:
            print("6. Encoding figures with CLIP (visual index)...")
            clip_counts = clip_run(conn, clip_fn or image_encoder(), IMAGE_MODEL if clip_fn is None else "custom", commit=True)
            print(f"   CLIP counts: {clip_counts}")
        else:
            print("6. Skipping the CLIP visual index (--no-clip).")

        print("7. Verifying index integrity...")
        counts = verify_index(conn, doc_id)
        check_counts(counts)

        elapsed = time.time() - t0
        print("\n" + "=" * 50)
        print(f"✅ Index Rebuild Complete ({elapsed:.1f}s)")
        print(f"   Document ID     : {doc_id} (rev {revision})")
        print(f"   SHA-256         : {sha256[:16]}...")
        print(f"   Total Elements  : {counts['elements']}")
        print(f"   Text Embeddings : {counts['text_embeddings']}")
        print(f"   Figures         : {counts['figures']} (described: {counts['described_figures']})")
        print("=" * 50)
        return {**counts, "doc_id": doc_id, "revision": revision, "sha256": sha256, "status": status, "vlm": vlm_counts,
                "ocr": ocr_counts, "clip": clip_counts}


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Rebuild and verify vector index for MantiDoc.")
    ap.add_argument("--pdf", default=DEFAULT_PDF, type=Path, help="Path to PDF manual")
    ap.add_argument("--drop", action="store_true", help="Drop index tables before rebuilding")
    ap.add_argument("--yes", action="store_true", help="Confirm that --drop may delete the index tables")
    ap.add_argument("--no-vlm", action="store_true", help="Skip VLM figure description step")
    ap.add_argument("--no-ocr", action="store_true", help="Skip the OCR step on figures")
    ap.add_argument("--no-clip", action="store_true", help="Skip the CLIP image index")
    args = ap.parse_args(argv)
    if args.drop and not args.yes:
        load_dotenv()
        ap.error(f"--drop deletes the index tables of {describe_target()}; add --yes to confirm")
    rebuild(pdf_path=args.pdf, drop=args.drop, run_vlm=not args.no_vlm, run_ocr=not args.no_ocr, run_clip=not args.no_clip)


if __name__ == "__main__":
    main()
