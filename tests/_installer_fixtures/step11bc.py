"""Step 11B/C: lazy local embeddings and admin PDF library. Run from repo root."""
from __future__ import annotations
import argparse
import ast
import os
from pathlib import Path
import zipfile

BACKUP = "data/step11bc_backup.zip"


def once(s, old, new):
    if new in s and s.count(new) == 1:
        return s
    if s.count(old) != 1:
        raise ValueError("Source anchor missing or duplicated; check installed Step 11A.")
    return s.replace(old, new, 1)


def load(s):
    return once(s, '''def default_embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    return lambda texts: model.encode(texts, normalize_embeddings=True, batch_size=8, show_progress_bar=False)
''', '''from .embedding_cache import LazyEmbedder


def _new_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


_EMBEDDER = LazyEmbedder(_new_embedding_model)


def default_embedder():
    """Lazy process-wide CPU model. Auth/safety stops never need to load it."""
    return _EMBEDDER
''')


def scope(s):
    s = once(s, 'SECONDARY = "SAN-MAN-001"\n', '''SECONDARY = "SAN-MAN-001"


def is_uploaded_id(value):
    """Generated IDs only; explicit selection does not grant SQL access."""
    return isinstance(value, str) and re.fullmatch(r"PDF-[A-F0-9]{24}", value) is not None
''')
    return once(s, '    if manual_id not in (PRIMARY, SECONDARY):\n', '    if manual_id not in (PRIMARY, SECONDARY) and not is_uploaded_id(manual_id):\n')


def support(s):
    s = once(s, 'from MantiClone.retrieval.scope import PRIMARY, SECONDARY, equipment_documents\n', 'from MantiClone.retrieval.scope import PRIMARY, SECONDARY, equipment_documents, is_uploaded_id\n')
    s = once(s, '''        "WHERE d.document_id = ANY(%s) AND EXISTS (SELECT 1 FROM elements e "''', '''        "WHERE (d.document_id = ANY(%s) OR (d.equipment_type='uploaded_pdf' AND d.document_id ~ '^PDF-[A-F0-9]{24}$')) "
        "AND EXISTS (SELECT 1 FROM elements e "''')
    s = once(s, '    return {doc: by_id[doc] for doc in (PRIMARY, SECONDARY) if doc in by_id}\n', '''    ordered = {doc: by_id[doc] for doc in (PRIMARY, SECONDARY) if doc in by_id}
    ordered.update({doc: by_id[doc] for doc in sorted(by_id) if is_uploaded_id(doc)})
    return ordered
''')
    # Even direct callers must not create tickets against an uploaded reference.
    s = once(s, '    target = equipment_documents(eq)\n', '''    if docs - {PRIMARY, SECONDARY}:
        return None
    target = equipment_documents(eq)
''')
    return s


def graph(s):
    s = once(s, 'from MantiClone.retrieval.scope import DocumentScope, equipment_documents, route_documents, select_manual\n', 'from MantiClone.retrieval.scope import DocumentScope, equipment_documents, route_documents, select_manual, is_uploaded_id\n')
    s = once(s, '        base = {"trace": ["enrich_mcp"]}\n', '''        base = {"trace": ["enrich_mcp"]}
        if any(is_uploaded_id(d) for d in state.get("document_ids") or []):
            return {**base, "equipment_id": None, "tickets": []}
''')
    s = once(s, '        draft = state["draft"]\n        cloud_reference = state.get("cloud_photo_reference", False)\n', '''        draft = state["draft"]
        if any(is_uploaded_id(d) for d in state.get("document_ids") or []):
            return {"trace": ["respond"], "equipment_id": None,
                    "final": draft.model_copy(update={"proposed_ticket": None})}
        cloud_reference = state.get("cloud_photo_reference", False)
''')
    # Explicitly selected new PDFs use the Groq expert + verifier, but never
    # advertise an equipment family to the text classifier.
    s = once(s, '        if deps.semantic_classifier is not None:\n            if semantic_text_request(state):\n',
             '        if deps.semantic_classifier is not None:\n'
             '            if is_uploaded_id(state.get("manual_id")):\n'
             '                update.update(semantic_status="not_applicable", semantic_reason="uploaded_manual")\n'
             '            elif semantic_text_request(state):\n')
    s = once(s, '            update.update(semantic_status="not_applicable", semantic_reason="photo_or_observations")\n',
             '            else:\n                update.update(semantic_status="not_applicable", semantic_reason="photo_or_observations")\n')
    s = once(s, '        if deps.semantic_classifier is not None and semantic_text_request(state):\n',
             '        if (deps.semantic_classifier is not None and semantic_text_request(state)\n'
             '                and not is_uploaded_id(state.get("manual_id"))):\n')
    # Images are not supported for uploads; keep the existing critical stop
    # above this block, including OCR signals, and never answer from image alone.
    s = once(s, '        obs, notes = filter_observations(dict(raw))\n        router = deps.document_router or route_documents\n', '''        if is_uploaded_id(state.get("manual_id")) and state.get("image"):
            update["triage"] = {"kind": "clarify", "question": (
                "Ask a text-only question about the selected uploaded PDF." if english(state) else
                "Posez une question textuelle sur le PDF importe, sans photo."),
                "uncertainty": "Uploaded PDFs are indexed as text only."}
            return update
        obs, notes = filter_observations(dict(raw))
        router = deps.document_router or route_documents
''')
    return s


def app(s):
    s = once(s, 'from MantiClone.retrieval.scope import PRIMARY\n', 'from MantiClone.retrieval.scope import PRIMARY, is_uploaded_id\nfrom MantiClone.agent.document_admin import may_manage_documents, render_documents\n')
    s = once(s, 'tabs = st.tabs(["Chat", "Tickets"]', 'documents_enabled = may_manage_documents(user)\ntabs = st.tabs(["Chat", "Tickets"]')
    s = once(s, '               + (["MLflow"] if mlflow_demo_enabled else []))\n', '               + (["MLflow"] if mlflow_demo_enabled else [])\n               + (["Documents"] if documents_enabled else []))\n')
    s = once(s, '    with tabs[-1]:\n        try:\n            from eval.mlflow_ui', '    with tabs[2 + int(san_demo_enabled)]:\n        try:\n            from eval.mlflow_ui')
    # Block photos for generic uploads at UI entry rather than sending pixels.
    s = once(s, '        go = st.form_submit_button("Lancer", disabled=not catalog_ok)\n', '''        go = st.form_submit_button("Lancer", disabled=not catalog_ok)
    if go and is_uploaded_id(manual_id) and (upload is not None or DEMO_PHOTOS.get(demo)):
        st.warning("Les PDF importes sont indexes en texte uniquement. Retirez la photo.")
        go = False
''')
    if 'if documents_enabled:\n    with tabs[-1]:' not in s:
        s = s.rstrip() + '\n\n\nif documents_enabled:\n    with tabs[-1]:\n        render_documents(st, user, audit)\n'
    return s


def paired(s):
    return once(s, '            embed = runtime.default_embedder()\n', '            embed = runtime.default_embedder()\n            embed.warmup()  # keep historical benchmark timing semantics\n')


PATCH = {
    "src/MantiClone/ingest/load.py": load,
    "src/MantiClone/retrieval/scope.py": scope,
    "src/MantiClone/agent/app_support.py": support,
    "src/MantiClone/agent/graph.py": graph,
    "app.py": app,
}
OPTIONAL = {"eval/paired_multiagent.py": paired}


def plan(root):
    changes = {}
    for rel, fn in {**PATCH, **OPTIONAL}.items():
        p = root / rel
        if rel in OPTIONAL and not p.exists():
            continue
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError("Missing or unsafe file: " + rel)
        raw = p.read_bytes()
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
        try:
            out = fn(text)
            ast.parse(out)
        except (ValueError, SyntaxError) as exc:
            raise ValueError("Cannot patch " + rel + ": " + type(exc).__name__) from None
        if out != text:
            if b"\r\n" in raw:
                out = out.replace("\n", "\r\n")
            changes[rel] = (raw, (b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b"") + out.encode("utf-8"))
    return changes


def apply(root, changes):
    if not changes:
        return
    backup = root / BACKUP
    if backup.exists():
        raise ValueError("Backup exists; restore or move it before a new installation.")
    backup.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(backup, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for rel, (old, _) in changes.items():
            z.writestr(rel, old)
    touched = []
    try:
        for rel, (old, new) in changes.items():
            p = root / rel
            if p.read_bytes() != old:
                raise ValueError("Source changed since preflight: " + rel)
            tmp = p.with_name(p.name + ".11bc.tmp")
            tmp.write_bytes(new)
            os.replace(tmp, p)
            touched.append(rel)
    except Exception:
        for rel in reversed(touched):
            (root / rel).write_bytes(changes[rel][0])
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = Path.cwd()
    try:
        changes = plan(root)
        for rel in changes:
            print("Update:", rel)
        if a.dry_run:
            print(f"{len(changes)} files to update. Dry run: no existing files changed.")
        else:
            apply(root, changes)
            print(f"Updated {len(changes)} files. Backup: {BACKUP} (if changes were needed).")
        print("No account, database, model or credential changes. No model requests.")
    except (ValueError, OSError) as exc:
        ap.exit(2, f"Installation stopped: {exc}\n")


if __name__ == "__main__":
    main()
