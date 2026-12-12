"""Small UI-only update for the Step 11B/C Streamlit page."""
from __future__ import annotations
import argparse
import ast
import os
from pathlib import Path
import zipfile

BACKUP = 'data/multiagent_layout_backup.zip'
OLD_SELECTOR = '''        manual_choice = st.selectbox("Manuel PDF", ["__auto__", *manuals], key="manual_choice",
                                     format_func=lambda doc: ("Automatique (routage s\u00e9mantique)" if backend == "multiagent" else "Automatique (Brocade par d\u00e9faut)") if doc == "__auto__" else manuals.get(doc, str(doc)),
                                     help="Choisissez un manuel pour limiter la recherche, ou Automatique pour le routage et les comparaisons.",
                                     disabled=not catalog_ok)
        manual_id = None if manual_choice == "__auto__" else manual_choice
'''
NEW_SELECTOR = '''        automatic_manual = backend == "multiagent"
        manual_choice = st.selectbox(
            "Manuel PDF", ["__auto__"] if automatic_manual else ["__auto__", *manuals],
            key="multiagent_manual_choice" if automatic_manual else "manual_choice",
            format_func=lambda doc: ("Automatique (routage s\u00e9mantique)" if automatic_manual else "Automatique (Brocade par d\u00e9faut)") if doc == "__auto__" else manuals.get(doc, str(doc)),
            help=("Le premier agent choisit automatiquement le manuel parmi les deux manuels historiques autoris\u00e9s. Pour un PDF import\u00e9, utilisez un autre backend."
                  if automatic_manual else "Choisissez un manuel pour limiter la recherche, ou Automatique pour le routage et les comparaisons."),
            disabled=automatic_manual or not catalog_ok)
        # Force Auto in the submitted request too, independently of widget state.
        manual_id = None if automatic_manual or manual_choice == "__auto__" else manual_choice
'''
OLD_CAPTION = '''        if backend == "multiagent":
            st.caption("Multi-agent : question et indices du catalogue envoy\u00e9s \u00e0 Cloudflare ; r\u00e9ponse et v\u00e9rification via Groq. Photos : pipeline image Groq existant, sans classificateur texte.")
'''
NEW_CAPTION = '''        if backend == "multiagent":
            st.caption("Pipeline multi-agent (texte) :")
            search_col, answer_col, verify_col = st.columns(3)
            search_col.markdown("**1. Recherche**")
            search_col.caption("Cloudflare : routage s\u00e9mantique, puis recherche RAG locale")
            answer_col.markdown("**2. R\u00e9ponse**")
            answer_col.caption("Groq : synth\u00e8se avec citations")
            verify_col.markdown("**3. V\u00e9rification**")
            verify_col.caption("Groq : contr\u00f4le des affirmations et des sources")
            st.caption("La question et les indices du catalogue sont envoy\u00e9s \u00e0 Cloudflare ; les extraits autoris\u00e9s sont envoy\u00e9s \u00e0 Groq. Les garde-fous peuvent interrompre le pipeline. Photos : pipeline image Groq existant, sans classificateur texte. Pour les PDF import\u00e9s, s\u00e9lectionnez un autre backend.")
'''


def replace_once(text, old, new):
    if text.count(new) == 1:
        return text
    if text.count(old) != 1:
        raise ValueError('Expected current Step 11B/C app.py anchor not found.')
    return text.replace(old, new, 1)


def patch(text):
    if 'documents_enabled = may_manage_documents(user)' not in text:
        raise ValueError('Apply Step 11B/C before the layout update.')
    result = replace_once(text, OLD_SELECTOR, NEW_SELECTOR)
    result = replace_once(result, OLD_CAPTION, NEW_CAPTION)
    ast.parse(result)
    return result


def install(root, dry_run=False):
    root = Path(root).resolve()
    app = root / 'app.py'
    if not app.is_file() or app.is_symlink() or not app.resolve().is_relative_to(root):
        raise ValueError('Run from the repository root with app.py.')
    raw = app.read_bytes()
    original = raw.decode('utf-8-sig').replace('\r\n', '\n')
    updated = patch(original)
    if updated == original:
        return 'Already installed; no changes.'
    if dry_run:
        return 'Verified app.py. Dry run; no changes.'
    backup = root / BACKUP
    if backup.exists():
        raise ValueError('Backup already exists; no changes made.')
    if app.read_bytes() != raw:
        raise ValueError('app.py changed during preflight.')
    backup.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(backup, 'x', zipfile.ZIP_DEFLATED) as z:
        z.writestr('app.py', raw)
    if b'\r\n' in raw:
        updated = updated.replace('\n', '\r\n')
    payload = (b'\xef\xbb\xbf' if raw.startswith(b'\xef\xbb\xbf') else b'') + updated.encode('utf-8')
    tmp = app.with_name('app.py.multiagent-layout.tmp')
    try:
        tmp.write_bytes(payload)
        os.replace(tmp, app)
    finally:
        tmp.unlink(missing_ok=True)
    return f'Updated app.py. Backup: {BACKUP}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        print(install(Path.cwd(), args.dry_run))
    except (ValueError, SyntaxError, OSError) as e:
        parser.exit(2, f'Layout update stopped: {e}\n')


if __name__ == '__main__':
    main()
