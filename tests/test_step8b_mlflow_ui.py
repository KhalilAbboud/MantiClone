"""Launcher policy and UI contract, using fakes: never start a real process on port 5000."""
import ast
import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from eval import mlflow_ui as ui

USER = {'id': 'tech', 'groups': ['maintenance']}


@pytest.fixture(autouse=True)
def local_store(monkeypatch, tmp_path):
    monkeypatch.setenv('MAINTIDOC_MLFLOW_UI', '1')
    monkeypatch.setattr(ui, 'STORE', tmp_path)
    monkeypatch.setattr(ui, '_PROCESS', None)
    (tmp_path / 'tracking.db').touch()
    monkeypatch.setattr(ui.shutil, 'which', lambda _: '/safe/uv')
    monkeypatch.setattr(ui.subprocess, 'Popen', Mock(return_value=Mock(poll=Mock(return_value=None))))


@pytest.mark.parametrize('address,groups,flag', [
    ('0.0.0.0', ['maintenance'], '1'),
    (None, ['maintenance'], '1'),
    ('127.0.0.1', ['visiteur'], '1'),
    ('127.0.0.1', ['maintenance'], '0'),
])
def test_disabled_and_unauthorized(monkeypatch, address, groups, flag):
    monkeypatch.setenv('MAINTIDOC_MLFLOW_UI', flag)
    user = {'groups': groups}
    assert not ui.enabled(user, address)
    with pytest.raises(PermissionError):
        ui.launch(user, address)
    ui.subprocess.Popen.assert_not_called()


def test_launch_pinned_offline_command_and_no_duplicate(monkeypatch):
    monkeypatch.setattr(ui, 'probe', lambda: 'stopped')
    monkeypatch.setenv('GROQ_API_KEY', 'secret-test-only')
    monkeypatch.setenv('DATABASE_URL', 'secret-test-only')
    monkeypatch.setenv('MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE', 'true')
    assert ui.launch(USER, '127.0.0.1') == 'starting'
    assert ui.launch(USER, '127.0.0.1') == 'starting'
    ui.subprocess.Popen.assert_called_once()
    cmd = ui.subprocess.Popen.call_args.args[0]
    kw = ui.subprocess.Popen.call_args.kwargs
    for key, expected in [('--host', '127.0.0.1'), ('--port', '5000'), ('--workers', '1'),
                          ('--python', '3.12'), ('--backend-store-uri', 'sqlite:///eval/mlflow_tracking/tracking.db')]:
        assert cmd[cmd.index(key) + 1] == expected
    assert all(x in cmd for x in ['--offline', '--no-project', '--no-serve-artifacts', 'mlflow==3.5.1', 'sqlalchemy==2.0.44'])
    assert kw['shell'] is False and kw['cwd'] == ui.ROOT
    assert 'GROQ_API_KEY' not in kw['env'] and 'DATABASE_URL' not in kw['env']
    assert 'MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE' not in kw['env']


@pytest.mark.parametrize('state', ['running', 'occupied'])
def test_existing_listener_never_spawns(monkeypatch, state):
    monkeypatch.setattr(ui, 'probe', lambda: state)
    assert ui.launch(USER, '127.0.0.1') == state
    ui.subprocess.Popen.assert_not_called()


def test_missing_store_fails_before_launch(monkeypatch):
    (ui.STORE / 'tracking.db').unlink()
    monkeypatch.setattr(ui, 'probe', lambda: 'stopped')
    with pytest.raises(FileNotFoundError):
        ui.launch(USER, '127.0.0.1')
    ui.subprocess.Popen.assert_not_called()


def test_missing_uv_fails_before_launch(monkeypatch):
    monkeypatch.setattr(ui, 'probe', lambda: 'stopped')
    monkeypatch.setattr(ui.shutil, 'which', lambda _: None)
    with pytest.raises(FileNotFoundError):
        ui.launch(USER, '127.0.0.1')
    ui.subprocess.Popen.assert_not_called()


def test_retry_exited_process(monkeypatch):
    monkeypatch.setattr(ui, 'probe', lambda: 'stopped')
    assert ui.launch(USER, '127.0.0.1') == 'starting'
    ui._PROCESS.poll.return_value = 1
    assert ui.status() == 'failed'
    assert ui.launch(USER, '127.0.0.1') == 'starting'
    assert ui.subprocess.Popen.call_count == 2


@pytest.mark.parametrize('http_status,body,expected', [(200, b'3.5.1', 'running'), (200, b'3.6.0', 'occupied'),
                                                       (302, b'3.5.1', 'occupied'), (200, b'not mlflow', 'occupied')])
def test_version_probe(monkeypatch, http_status, body, expected):
    conn = Mock()
    conn.getresponse.return_value = SimpleNamespace(status=http_status, read=lambda _: body)
    factory = Mock(return_value=conn)
    monkeypatch.setattr(ui.http.client, 'HTTPConnection', factory)
    assert ui.probe() == expected
    factory.assert_called_once_with('127.0.0.1', 5000, timeout=0.5)
    conn.request.assert_called_once_with('GET', '/version')
    conn.close.assert_called_once()


@pytest.mark.parametrize('error,expected', [(ConnectionRefusedError(), 'stopped'), (TimeoutError(), 'occupied')])
def test_connection_failure(monkeypatch, error, expected):
    conn = Mock()
    conn.connect.side_effect = error
    monkeypatch.setattr(ui.http.client, 'HTTPConnection', lambda *a, **k: conn)
    # A connect timeout is ambiguous; model the unavailable-port case explicitly.
    # Free-port timeouts are covered by test_step8b_mlflow_port_fix.py.
    port_available = Mock(return_value=False)
    monkeypatch.setattr(ui, '_port_available', port_available)
    assert ui.probe() == expected
    if isinstance(error, TimeoutError):
        port_available.assert_called_once_with()
    else:
        port_available.assert_not_called()
    conn.close.assert_called_once()


@pytest.mark.parametrize('state,click', [('running', False), ('stopped', False), ('stopped', True), ('occupied', False)])
def test_render(monkeypatch, state, click):
    st = Mock()
    st.button.side_effect = lambda label, **kwargs: click and kwargs.get('key') == 'mlflow_launch'
    st.spinner.return_value = contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, 'streamlit', st)
    monkeypatch.setattr(ui, 'status', lambda: state)
    launch = Mock(return_value='starting')
    monkeypatch.setattr(ui, 'launch', launch)
    monkeypatch.setattr(ui, 'wait_ready', lambda: 'running')
    ui.render(USER, '127.0.0.1')
    assert launch.call_count == int(click)
    if state == 'running' or click:
        st.link_button.assert_called_once_with('Ouvrir le tableau de bord MLflow', 'http://127.0.0.1:5000')
    else:
        st.link_button.assert_not_called()
    if state == 'occupied':
        st.warning.assert_called_once()


def test_tab_order_and_opt_in_without_running_app(monkeypatch):
    # Execute the actual tab-creation statements from app.py without the RAG/DB/UI dependencies.
    import os
    tree = ast.parse((Path(__file__).resolve().parents[1] / 'app.py').read_text(encoding='utf-8'))
    names = {'san_demo_enabled', 'mlflow_demo_enabled', 'documents_enabled', 'tabs'}
    stmts = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)]
    assert len(stmts) == 4
    compiled = compile(ast.Module(body=stmts, type_ignores=[]), 'app-tabs', 'exec')
    for san, mlflow, group, addr, expected in [
        ('0', '0', 'maintenance', '127.0.0.1', ['Chat', 'Tickets']),
        ('1', '0', 'maintenance', '127.0.0.1', ['Chat', 'Tickets', 'Fine-tuning']),
        ('0', '1', 'maintenance', '127.0.0.1', ['Chat', 'Tickets', 'MLflow']),
        ('1', '1', 'maintenance', '127.0.0.1', ['Chat', 'Tickets', 'Fine-tuning', 'MLflow']),
        ('1', '1', 'visiteur', '127.0.0.1', ['Chat', 'Tickets', 'Fine-tuning']),
        ('0', '1', 'maintenance', '0.0.0.0', ['Chat', 'Tickets']),
        ('1', '1', 'maintenance,admin', '127.0.0.1', ['Chat', 'Tickets', 'Fine-tuning', 'MLflow', 'Documents']),
        ('0', '1', 'maintenance,admin', '127.0.0.1', ['Chat', 'Tickets', 'MLflow', 'Documents']),
        ('0', '0', 'maintenance,admin', '127.0.0.1', ['Chat', 'Tickets', 'Documents']),
        ('0', '1', 'admin', '127.0.0.1', ['Chat', 'Tickets']),
        ('1', '1', 'maintenance,admin', '0.0.0.0', ['Chat', 'Tickets', 'Fine-tuning', 'Documents']),
    ]:
        monkeypatch.setenv('MAINTIDOC_SAN_QLORA_DEMO', san)
        monkeypatch.setenv('MAINTIDOC_MLFLOW_UI', mlflow)
        env = {'os': os, 'user': {'id': 'test-user', 'groups': group.split(',')},
               'st': SimpleNamespace(get_option=lambda _: addr, tabs=lambda items: items),
               # Only the layout is tested here; current-store role checks are
               # covered by test_step11bc_admin.py.
               'may_manage_documents': lambda u: {'maintenance', 'admin'}.issubset(u['groups'])}
        exec(compiled, env)
        assert env['tabs'] == expected
