"""Read-only MaintiDoc release preflight. No inference or external API requests.
Run from the repository root with PYTHONPATH=src;.
"""
from __future__ import annotations
import argparse
import ast
import os
from pathlib import Path
from urllib.parse import urlsplit

RETAINED = {'ollama', 'groq', 'cloudflare', 'multiagent'}
RETIRED = ('nvidia_provider', 'gemini_provider', 'gemma_provider', 'zai_provider', 'openrouter_provider')
CORE = ('app.py', 'telegram_bot.py', 'telegram_tickets.py', 'providers/cloudflare_backend.py',
        'providers/semantic_router.py', 'src/MantiClone/agent/multiagent_policy.py',
        'src/MantiClone/agent/document_admin.py', 'src/MantiClone/ingest/embedding_cache.py',
        'prompts/answer_v4.yaml', 'prompts/evidence_check_v3.yaml')


def static_checks(root):
    errors = []
    for rel in CORE:
        p = root / rel
        if not p.is_file():
            errors.append('Missing ' + rel)
        elif p.suffix == '.py':
            try:
                ast.parse(p.read_text(encoding='utf-8-sig'))
            except (SyntaxError, UnicodeError):
                errors.append('Invalid Python source: ' + rel)
    for name in RETIRED:
        if (root / name).exists():
            errors.append('Retired provider directory remains: ' + name)
    return errors


def test_db_check(dev, test):
    """Return safe diagnostics only; never display database URLs."""
    if not test:
        return 'skip', 'TEST_DATABASE_URL unset; database-dependent tests may skip.'
    try:
        d, t = urlsplit(dev or ''), urlsplit(test)
        if not t.path.lstrip('/').endswith('_test') or not dev or d.path == t.path or dev == test:
            return 'fail', 'Test database must be distinct and have a *_test name.'
    except ValueError:
        return 'fail', 'Invalid database configuration.'
    return 'ok', 'Dedicated test database name is isolated.'


def config_checks(env):
    findings = []
    raw = env.get('MAINTIDOC_TELEGRAM_BACKENDS')
    if raw is not None:
        allowed = {v.strip().lower() for v in raw.split(',')}
        if not allowed or allowed - RETAINED:
            findings.append(('fail', 'Telegram backend allowlist contains unsupported entries.'))
        elif env.get('MAINTIDOC_TELEGRAM_BACKEND', 'groq').strip().lower() not in allowed:
            findings.append(('fail', 'Telegram default is not in the allowlist.'))
    if env.get('MAINTIDOC_TELEGRAM_BACKEND', 'groq').strip().lower() not in RETAINED:
        findings.append(('fail', 'Unsupported Telegram default.'))
    for label, keys in [('Groq', ('GROQ_API_KEY',)), ('Cloudflare', ('CLOUDFLARE_ACCOUNT_ID', 'CLOUDFLARE_API_TOKEN'))]:
        configured = all(env.get(k, '').strip() for k in keys)
        findings.append(('ok' if configured else 'skip', label + (' credentials present (not tested).' if configured else ' credentials not configured.')))
    findings.append(test_db_check(env.get('DATABASE_URL'), env.get('TEST_DATABASE_URL')))
    return findings


def check_catalog(conn):
    rows = conn.execute(
        "SELECT d.document_id, COUNT(e.id), COUNT(t.element_pk) FROM documents d "
        "LEFT JOIN elements e ON e.document_id=d.document_id AND e.revision=d.revision AND e.acl_groups && %s::text[] "
        "LEFT JOIN text_embeddings t ON t.element_pk=e.id "
        "WHERE d.document_id=ANY(%s) OR (d.equipment_type='uploaded_pdf' AND d.document_id ~ '^PDF-[A-F0-9]{24}$') "
        "GROUP BY d.document_id ORDER BY d.document_id", (['maintenance'], ['BROCADEG620', 'SAN-MAN-001'])).fetchall()
    found = {r[0] for r in rows}
    complete = {'BROCADEG620', 'SAN-MAN-001'}.issubset(found) and all(n > 0 and n == v for _, n, v in rows)
    return rows, complete


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--db', action='store_true', help='Also check local PostgreSQL using a read-only transaction')
    args = p.parse_args(argv)
    root = Path.cwd()
    from dotenv import load_dotenv
    load_dotenv(root / '.env')
    findings = [('fail', e) for e in static_checks(root)]
    if not findings:
        findings.append(('ok', 'Release files and provider cleanup.'))
    findings.extend(config_checks(os.environ))
    try:
        from MantiClone.agent.login import UserStore
        groups = UserStore().list_users().get('admin', [])
        findings.append(('ok' if {'admin', 'maintenance'}.issubset(groups) else 'fail',
                         'Administrator role present.' if {'admin', 'maintenance'}.issubset(groups) else 'Administrator account needs both admin and maintenance groups.'))
    except Exception:
        findings.append(('fail', 'Cannot read local user roles.'))
    if (root / 'eval/mlflow_tracking/tracking.db').is_file():
        findings.append(('ok', 'Local MLflow database present (not opened).'))
    else:
        findings.append(('skip', 'Local MLflow database not found.'))
    if args.db:
        try:
            from MantiClone.ingest.load import connect
            with connect() as conn:
                conn.rollback()
                conn.read_only = True
                rows, complete = check_catalog(conn)
            for doc, n, v in rows:
                print(f'DOCUMENT {doc}: {n} authorized elements, {v} text embeddings')
            findings.append(('ok' if complete else 'fail', 'Corpus and text embedding completeness.' if complete else 'Missing original manual or incomplete authorized embeddings.'))
        except Exception as exc:
            findings.append(('fail', 'Local database check failed (' + type(exc).__name__ + ').'))
    else:
        findings.append(('skip', 'Local database check not requested.'))
    for state, message in findings:
        print(state.upper() + ': ' + message)
    print('No model requests, document writes, ticket writes or credential output.')
    return int(any(state == 'fail' for state, _ in findings))


if __name__ == '__main__':
    raise SystemExit(main())
