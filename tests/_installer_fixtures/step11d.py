"""Final local-release update: extend the existing tab test; preserve user files."""
from __future__ import annotations
import argparse
import ast
from pathlib import Path
import zipfile
import os

BACKUP = 'data/step11d_backup.zip'
TEST = 'tests/test_step8b_mlflow_ui.py'


def once(s, old, new):
    if s.count(new) == 1:
        return s
    if s.count(old) != 1:
        raise ValueError('Expected Step 11B/C tab-test anchor not found.')
    return s.replace(old, new, 1)


def patch_test(text):
    text = once(text, "names = {'san_demo_enabled', 'mlflow_demo_enabled', 'tabs'}",
                "names = {'san_demo_enabled', 'mlflow_demo_enabled', 'documents_enabled', 'tabs'}")
    text = once(text, '    assert len(stmts) == 3\n', '    assert len(stmts) == 4\n')
    old = "        ('0', '1', 'maintenance', '0.0.0.0', ['Chat', 'Tickets']),\n"
    new = old + """        ('1', '1', 'maintenance,admin', '127.0.0.1', ['Chat', 'Tickets', 'Fine-tuning', 'MLflow', 'Documents']),
        ('0', '1', 'maintenance,admin', '127.0.0.1', ['Chat', 'Tickets', 'MLflow', 'Documents']),
        ('0', '0', 'maintenance,admin', '127.0.0.1', ['Chat', 'Tickets', 'Documents']),
        ('0', '1', 'admin', '127.0.0.1', ['Chat', 'Tickets']),
        ('1', '1', 'maintenance,admin', '0.0.0.0', ['Chat', 'Tickets', 'Fine-tuning', 'Documents']),
"""
    text = once(text, old, new)
    old = "        env = {'os': os, 'user': {'groups': [group]}, 'st': SimpleNamespace(get_option=lambda _: addr, tabs=lambda items: items)}\n"
    new = """        env = {'os': os, 'user': {'id': 'test-user', 'groups': group.split(',')},
               'st': SimpleNamespace(get_option=lambda _: addr, tabs=lambda items: items),
               # Only the layout is tested here; current-store role checks are
               # covered by test_step11bc_admin.py.
               'may_manage_documents': lambda u: {'maintenance', 'admin'}.issubset(u['groups'])}
"""
    return once(text, old, new)


def plan(root):
    root = root.resolve()
    for rel in ('app.py', TEST, 'docs/FINAL_HANDOVER.md', 'src/MantiClone/agent/document_admin.py',
                'src/MantiClone/ingest/embedding_cache.py'):
        path = root / rel
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError('Missing or unsafe path: ' + rel)
    app = (root / 'app.py').read_text(encoding='utf-8-sig')
    ast.parse(app)
    if 'documents_enabled = may_manage_documents(user)' not in app or '["Documents"] if documents_enabled' not in app:
        raise ValueError('Apply Step 11B/C before this release patch.')
    changes = {}
    p = root / TEST
    raw = p.read_bytes()
    text = raw.decode('utf-8-sig').replace('\r\n', '\n')
    updated = patch_test(text)
    ast.parse(updated)
    if text != updated:
        if b'\r\n' in raw:
            updated = updated.replace('\n', '\r\n')
        changes[TEST] = (raw, (b'\xef\xbb\xbf' if raw.startswith(b'\xef\xbb\xbf') else b'') + updated.encode('utf-8'))
    return changes


def apply(root, changes):
    if not changes:
        return
    backup = root / BACKUP
    if backup.exists():
        raise ValueError('Existing release backup; no files changed.')
    backup.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(backup, 'x', zipfile.ZIP_DEFLATED) as z:
        for rel, (old, new) in changes.items():
            z.writestr(rel, old)
    done = []
    try:
        for rel, (old, new) in changes.items():
            p = root / rel
            if p.read_bytes() != old:
                raise ValueError('Source changed after preflight.')
            tmp = p.with_suffix(p.suffix + '.11d.tmp')
            tmp.write_bytes(new)
            os.replace(tmp, p)
            done.append(rel)
    except Exception:
        for rel in done:
            (root / rel).write_bytes(changes[rel][0])
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    try:
        root = Path.cwd()
        changes = plan(root)
        for rel in changes:
            print('Update:', rel)
        if args.dry_run:
            print(f'{len(changes)} test files to update. No changes made.')
        else:
            apply(root, changes)
            print(f'Updated {len(changes)} test files. Backup: {BACKUP} if updated.')
        print('No inference, production code, database or credential changes.')
    except (ValueError, OSError, SyntaxError) as e:
        parser.exit(2, f'Release update stopped: {e}\n')


if __name__ == '__main__':
    main()
