"""Offline release-tool tests; no real database or model calls."""
from pathlib import Path
from types import SimpleNamespace
import ast
import sys
import zipfile
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from _installer_fixtures import step11d as installer
from scripts import check_release as check

OLD = '''def test_tab_order_and_opt_in_without_running_app(monkeypatch):
    import os
    tree = ast.parse((Path(__file__).resolve().parents[1] / 'app.py').read_text(encoding='utf-8'))
    names = {'san_demo_enabled', 'mlflow_demo_enabled', 'tabs'}
    stmts = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    assert len(stmts) == 3
    compiled = compile(ast.Module(body=stmts, type_ignores=[]), 'app-tabs', 'exec')
    for san, mlflow, group, addr, expected in [
        ('0', '0', 'maintenance', '127.0.0.1', ['Chat', 'Tickets']),
        ('1', '0', 'maintenance', '127.0.0.1', ['Chat', 'Tickets', 'Fine-tuning']),
        ('0', '1', 'maintenance', '127.0.0.1', ['Chat', 'Tickets', 'MLflow']),
        ('1', '1', 'maintenance', '127.0.0.1', ['Chat', 'Tickets', 'Fine-tuning', 'MLflow']),
        ('1', '1', 'visiteur', '127.0.0.1', ['Chat', 'Tickets', 'Fine-tuning']),
        ('0', '1', 'maintenance', '0.0.0.0', ['Chat', 'Tickets']),
    ]:
        monkeypatch.setenv('MAINTIDOC_SAN_QLORA_DEMO', san)
        monkeypatch.setenv('MAINTIDOC_MLFLOW_UI', mlflow)
        env = {'os': os, 'user': {'groups': [group]}, 'st': SimpleNamespace(get_option=lambda _: addr, tabs=lambda items: items)}
        exec(compiled, env)
        assert env['tabs'] == expected
'''
APP = '''san_demo_enabled = os.environ.get("MAINTIDOC_SAN_QLORA_DEMO") == "1"
mlflow_demo_enabled = (os.environ.get("MAINTIDOC_MLFLOW_UI") == "1"
                       and st.get_option("server.address") in ("127.0.0.1", "localhost")
                       and "maintenance" in user.get("groups", []))
documents_enabled = may_manage_documents(user)
tabs = st.tabs(["Chat", "Tickets"] + (["Fine-tuning"] if san_demo_enabled else [])
               + (["MLflow"] if mlflow_demo_enabled else [])
               + (["Documents"] if documents_enabled else []))
'''

@pytest.fixture
def sample(tmp_path):
    for rel in (*check.CORE, installer.TEST, 'docs/FINAL_HANDOVER.md'):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('# sample\n', encoding='utf-8')
    (tmp_path / 'app.py').write_text(APP, encoding='utf-8')
    (tmp_path / installer.TEST).write_text(OLD, encoding='utf-8')
    return tmp_path


def test_tab_layout_executes_updated_matrix(sample, monkeypatch):
    source = installer.patch_test(OLD)
    ns = {'Path': Path, 'ast': ast, 'SimpleNamespace': SimpleNamespace,
          '__file__': str(sample / installer.TEST)}
    exec(source, ns)
    ns['test_tab_order_and_opt_in_without_running_app'](monkeypatch)
    assert installer.patch_test(source) == source


def test_install_plan_backup_and_idempotence(sample):
    changes = installer.plan(sample)
    assert set(changes) == {installer.TEST}
    assert (sample / installer.TEST).read_text() == OLD
    original_bytes = (sample / installer.TEST).read_bytes()
    installer.apply(sample, changes)
    with zipfile.ZipFile(sample / installer.BACKUP) as z:
        assert z.read(installer.TEST) == original_bytes
        assert z.testzip() is None
    assert installer.plan(sample) == {}


def test_missing_admin_patch_fails_closed(sample):
    (sample / 'app.py').write_text('# old app')
    with pytest.raises(ValueError):
        installer.plan(sample)
    assert not (sample / installer.BACKUP).exists()


def test_unknown_test_source_fails_closed():
    with pytest.raises(ValueError):
        installer.patch_test('def test_new(): pass')


def test_static_checks(sample):
    assert check.static_checks(sample) == []
    (sample / 'gemini_provider').mkdir()
    (sample / 'providers/semantic_router.py').write_text('!invalid')
    assert len(check.static_checks(sample)) == 2


@pytest.mark.parametrize('test,expected', [(None, 'skip'), ('postgresql://host/db_test', 'ok'),
    ('postgresql://host/db', 'fail'), ('postgresql://other/db', 'fail'), ('postgresql://host/another', 'fail')])
def test_dedicated_database_guard(test, expected):
    assert check.test_db_check('postgresql://host/db', test)[0] == expected


def test_config_no_secret_echo_and_rejects_retired():
    findings = check.config_checks({'MAINTIDOC_TELEGRAM_BACKENDS': 'groq,nvidia', 'GROQ_API_KEY': 'private-value'})
    assert any(s == 'fail' for s, _ in findings)
    assert 'private-value' not in repr(findings)


def test_config_rejects_default_outside_allowlist():
    assert any(s == 'fail' for s, _ in check.config_checks({'MAINTIDOC_TELEGRAM_BACKENDS':'ollama'}))


@pytest.mark.parametrize('rows,ok', [([('BROCADEG620',414,414), ('SAN-MAN-001',61,61), ('PDF-'+'A'*24,2,2)],True),
    ([('BROCADEG620',414,414)],False), ([('BROCADEG620',414,414),('SAN-MAN-001',61,60)],False),
    ([('BROCADEG620',414,414),('SAN-MAN-001',61,61),('PDF-'+'A'*24,0,0)],False)])
def test_catalog_check_uses_acl_and_no_writes(rows, ok):
    def execute(sql, params):
        assert sql.startswith('SELECT ')
        assert 'acl_groups && %s::text[]' in sql
        assert params == (['maintenance'], ['BROCADEG620', 'SAN-MAN-001'])
        return SimpleNamespace(fetchall=lambda: rows)
    assert check.check_catalog(SimpleNamespace(execute=execute)) == (rows, ok)
