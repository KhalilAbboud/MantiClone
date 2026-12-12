"""Offline checks of the real selector statements; no Streamlit/DB/model imports."""
import ast
from pathlib import Path
from unittest.mock import Mock
import zipfile
import pytest
from _installer_fixtures import multiagent_layout as installer
ROOT = Path(__file__).resolve().parents[1]
MANUALS = {'BROCADEG620': 'Brocade.pdf', 'SAN-MAN-001': 'SAN.pdf', 'PDF-' + 'A'*24: 'Uploaded.pdf'}


def original_app():
    return ('documents_enabled = may_manage_documents(user)\n'
            'with chat_tab:\n    with st.form("ask"):\n' + installer.OLD_SELECTOR +
            '        question = st.text_area("Question ou sympt\u00f4me", height=100)\n' + installer.OLD_CAPTION)


def selector_code(source):
    tree = ast.parse(source)
    form = next(n for n in ast.walk(tree) if isinstance(n, ast.With) and any(
        isinstance(i.context_expr, ast.Call) and isinstance(i.context_expr.func, ast.Attribute)
        and i.context_expr.func.attr == 'form' and i.context_expr.args
        and isinstance(i.context_expr.args[0], ast.Constant) and i.context_expr.args[0].value == 'ask'
        for i in n.items))
    names = {'automatic_manual', 'manual_choice', 'manual_id'}
    nodes = [n for n in form.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    assert len(nodes) == 3
    return compile(ast.Module(body=nodes, type_ignores=[]), '<selector>', 'exec')


@pytest.fixture
def source():
    path = ROOT / 'app.py'
    return path.read_text(encoding='utf-8-sig') if path.exists() else installer.patch(original_app())


@pytest.mark.parametrize('stale', ['SAN-MAN-001', 'PDF-'+'A'*24, '__auto__'])
def test_multiagent_always_auto_even_with_stale_value(source, stale):
    st = Mock()
    st.selectbox.return_value = stale
    env = dict(st=st, backend='multiagent', manuals=MANUALS, catalog_ok=True)
    exec(selector_code(source), env)
    args, kwargs = st.selectbox.call_args
    assert args == ('Manuel PDF', ['__auto__'])
    assert kwargs['disabled'] is True and kwargs['key'] == 'multiagent_manual_choice'
    assert 'routage' in kwargs['format_func']('__auto__')
    assert env['manual_id'] is None


@pytest.mark.parametrize('backend', ['groq', 'ollama', 'cloudflare'])
def test_other_backends_keep_all_authorized_manuals(source, backend):
    st = Mock()
    selected = 'PDF-' + 'A'*24
    st.selectbox.return_value = selected
    env = dict(st=st, backend=backend, manuals=MANUALS, catalog_ok=True)
    exec(selector_code(source), env)
    args, kwargs = st.selectbox.call_args
    assert args == ('Manuel PDF', ['__auto__', *MANUALS])
    assert kwargs['disabled'] is False and kwargs['key'] == 'manual_choice'
    assert env['manual_id'] == selected


@pytest.mark.parametrize('backend', ['groq', 'multiagent'])
def test_catalog_failure_disables_selection(source, backend):
    st = Mock()
    st.selectbox.return_value = '__auto__'
    env = dict(st=st, backend=backend, manuals={}, catalog_ok=False)
    exec(selector_code(source), env)
    assert st.selectbox.call_args.kwargs['disabled'] is True
    assert env['manual_id'] is None


def test_three_stage_display(source):
    assert installer.NEW_CAPTION in source
    assert 'sans classificateur texte' in source


def test_patch_idempotent_and_missing_anchor():
    updated = installer.patch(original_app())
    assert installer.patch(updated) == updated
    with pytest.raises(ValueError):
        installer.patch(original_app().replace('Manuel PDF', 'Other label'))


def test_dry_run_and_backup(tmp_path):
    app = tmp_path / 'app.py'
    original = original_app().encode('utf-8')
    app.write_bytes(original)
    assert 'Dry run' in installer.install(tmp_path, True)
    assert app.read_bytes() == original
    assert not (tmp_path / installer.BACKUP).exists()
    assert 'Updated app.py' in installer.install(tmp_path)
    with zipfile.ZipFile(tmp_path / installer.BACKUP) as z:
        assert z.read('app.py') == original
    assert installer.install(tmp_path).startswith('Already installed')
    assert installer.NEW_SELECTOR in app.read_text(encoding='utf-8')
