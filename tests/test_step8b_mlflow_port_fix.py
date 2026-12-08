"""Regression tests for short TCP connect timeouts in the MLflow launcher."""
import importlib.util
from pathlib import Path
import socket
from unittest.mock import Mock

import pytest


path = Path(__file__).resolve().parents[1] / 'eval' / 'mlflow_ui.py'
spec = importlib.util.spec_from_file_location('maintidoc_mlflow_ui_port_fix', path)
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)


@pytest.mark.parametrize('available,expected', [(True, 'stopped'), (False, 'occupied')])
def test_connect_timeout_checks_bind_availability(monkeypatch, available, expected):
    conn = Mock()
    conn.connect.side_effect = TimeoutError('simulated Windows connect timeout')
    monkeypatch.setattr(ui.http.client, 'HTTPConnection', Mock(return_value=conn))
    check = Mock(return_value=available)
    monkeypatch.setattr(ui, '_port_available', check)

    assert ui.probe() == expected
    check.assert_called_once_with()
    conn.request.assert_not_called()
    conn.close.assert_called_once_with()


def test_refused_connection_still_stopped(monkeypatch):
    conn = Mock()
    conn.connect.side_effect = ConnectionRefusedError()
    monkeypatch.setattr(ui.http.client, 'HTTPConnection', Mock(return_value=conn))
    check = Mock()
    monkeypatch.setattr(ui, '_port_available', check)

    assert ui.probe() == 'stopped'
    check.assert_not_called()
    conn.close.assert_called_once_with()


@pytest.mark.parametrize('stage', ['request', 'getresponse'])
def test_http_timeout_after_connect_is_not_free(monkeypatch, stage):
    conn = Mock()
    getattr(conn, stage).side_effect = TimeoutError()
    monkeypatch.setattr(ui.http.client, 'HTTPConnection', Mock(return_value=conn))
    check = Mock(return_value=True)
    monkeypatch.setattr(ui, '_port_available', check)

    assert ui.probe() == 'occupied'
    check.assert_not_called()
    conn.close.assert_called_once_with()


@pytest.mark.parametrize('version,expected', [(b'3.5.1', 'running'), (b'3.4.0', 'occupied')])
def test_version_verification_unchanged(monkeypatch, version, expected):
    conn = Mock()
    conn.getresponse.return_value.status = 200
    conn.getresponse.return_value.read.return_value = version
    monkeypatch.setattr(ui.http.client, 'HTTPConnection', Mock(return_value=conn))
    check = Mock()
    monkeypatch.setattr(ui, '_port_available', check)

    assert ui.probe() == expected
    check.assert_not_called()


def test_real_bind_detects_bound_and_released_port(monkeypatch):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((ui.HOST, 0))
        listener.listen(1)
        monkeypatch.setattr(ui, 'PORT', listener.getsockname()[1])
        assert ui._port_available() is False
    assert ui._port_available() is True


def test_windows_bind_uses_exclusive_address(monkeypatch):
    # Simulate the Windows-specific socket option without changing os.name globally.
    from types import SimpleNamespace
    sock = Mock()
    context = Mock()
    context.__enter__ = Mock(return_value=sock)
    context.__exit__ = Mock(return_value=False)
    fake_socket = SimpleNamespace(
        AF_INET=socket.AF_INET, SOCK_STREAM=socket.SOCK_STREAM,
        SOL_SOCKET=socket.SOL_SOCKET, SO_EXCLUSIVEADDRUSE=-5,
        socket=Mock(return_value=context),
    )
    monkeypatch.setattr(ui, 'os', SimpleNamespace(name='nt'))
    monkeypatch.setattr(ui, 'socket', fake_socket)

    assert ui._port_available() is True
    sock.setsockopt.assert_called_once_with(fake_socket.SOL_SOCKET, -5, 1)
    sock.bind.assert_called_once_with((ui.HOST, ui.PORT))


def test_bind_permission_failure_not_free(monkeypatch):
    factory = Mock(side_effect=PermissionError('bind not permitted'))
    monkeypatch.setattr(ui.socket, 'socket', factory)
    assert ui._port_available() is False
