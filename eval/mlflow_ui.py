"""Opt-in, single-user local MLflow launcher. No model calls or automatic imports."""
from __future__ import annotations

import http.client
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'eval' / 'mlflow_tracking'
HOST = '127.0.0.1'
PORT = 5000
URL = f'http://{HOST}:{PORT}'
VERSION = '3.5.1'
SQLALCHEMY = '2.0.44'
_LOCK = threading.Lock()
_PROCESS = None
# Pass only the OS/user-directory settings needed by the cached uv runtime.
# Do not inherit the application's provider keys, DB credentials or MLflow overrides.
_ENV_KEYS = {k.upper() for k in (
    'PATH', 'PATHEXT', 'SYSTEMROOT', 'WINDIR', 'COMSPEC', 'SYSTEMDRIVE',
    'USERPROFILE', 'HOME', 'HOMEDRIVE', 'HOMEPATH', 'APPDATA', 'LOCALAPPDATA',
    'PROGRAMDATA', 'PROGRAMFILES', 'PROGRAMFILES(X86)', 'PROGRAMW6432',
    'TEMP', 'TMP', 'TMPDIR', 'USER', 'USERNAME', 'LOGNAME', 'LANG', 'LC_ALL',
    'XDG_CACHE_HOME', 'XDG_DATA_HOME', 'XDG_CONFIG_HOME', 'UV_CACHE_DIR',
    'UV_PYTHON_INSTALL_DIR', 'UV_PYTHON_BIN_DIR', 'UV_PYTHON_PREFERENCE',
)}


def enabled(user, address):
    return (os.environ.get('MAINTIDOC_MLFLOW_UI') == '1'
            and address in ('127.0.0.1', 'localhost')
            and 'maintenance' in user.get('groups', []))


def child_env():
    return {k: v for k, v in os.environ.items() if k.upper() in _ENV_KEYS}


def command(uv):
    return [str(uv), 'run', '--offline', '--no-project', '--python', '3.12',
            '--with', f'mlflow=={VERSION}', '--with', f'sqlalchemy=={SQLALCHEMY}',
            'mlflow', 'server', '--backend-store-uri', 'sqlite:///eval/mlflow_tracking/tracking.db',
            '--default-artifact-root', 'eval/mlflow_tracking/artifacts', '--no-serve-artifacts',
            '--host', HOST, '--port', str(PORT), '--workers', '1']


def _port_available():
    """Confirm that the fixed loopback port can be bound without sharing it."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            # Windows permits address sharing in some cases; require exclusive use.
            if os.name == 'nt':
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind((HOST, PORT))
        return True
    except OSError:
        return False


def probe():
    """Check fixed local endpoint without proxies or redirects. Never probe arbitrary URLs."""
    connection = http.client.HTTPConnection(HOST, PORT, timeout=0.5)
    try:
        try:
            connection.connect()
        except ConnectionRefusedError:
            return 'stopped'
        except TimeoutError:
            # Windows may take longer than our HTTP timeout to report a
            # refused connection. A timeout alone cannot prove the port is free.
            return 'stopped' if _port_available() else 'occupied'
        # Any other connection problem is not proof of a free port.
        connection.request('GET', '/version')
        response = connection.getresponse()
        if response.status == 200 and response.read(64).decode('ascii').strip() == VERSION:
            return 'running'
        return 'occupied'
    except (OSError, http.client.HTTPException, UnicodeError):
        return 'occupied'
    finally:
        connection.close()


def _status_locked():
    state = probe()
    if state == 'stopped' and _PROCESS is not None:
        rc = _PROCESS.poll()
        return 'starting' if rc is None else 'failed'
    return state


def status():
    with _LOCK:
        return _status_locked()


def launch(user, address):
    """Start at most one owned process per Streamlit server. Never kill another service."""
    global _PROCESS
    if not enabled(user, address):
        raise PermissionError('Local maintenance demo only')
    with _LOCK:
        state = _status_locked()
        if state not in ('stopped', 'failed'):
            return state
        if not (STORE / 'tracking.db').is_file():
            raise FileNotFoundError('Import experiments before starting MLflow')
        uv = shutil.which('uv')
        if not uv:
            raise FileNotFoundError('uv not found')
        # New Windows console makes errors visible and permits Ctrl+C shutdown.
        # On other platforms the child inherits the local terminal output.
        flags = getattr(subprocess, 'CREATE_NEW_CONSOLE', 0) if os.name == 'nt' else 0
        _PROCESS = subprocess.Popen(command(uv), cwd=ROOT, env=child_env(),
                                    shell=False, creationflags=flags)
        return 'starting'


def wait_ready(timeout=8):
    end = time.monotonic() + timeout
    state = status()
    while state == 'starting' and time.monotonic() < end:
        time.sleep(0.4)
        state = status()
    return state


def render(user, address):
    import streamlit as st
    if not enabled(user, address):
        return
    st.subheader('MLflow — suivi des expériences')
    st.caption('Interface locale : résultats de benchmarks, retrieval et entraînement QLoRA archivés. Aucun appel aux modèles.')
    if not (STORE / 'tracking.db').is_file():
        st.info('Base MLflow absente. Importez les résultats avec eval/import_mlflow.py avant de lancer le tableau de bord.')
        return
    state = status()
    if state in ('stopped', 'failed'):
        if st.button('Lancer MLflow', key='mlflow_launch', type='primary'):
            try:
                with st.spinner('Démarrage de MLflow…'):
                    state = launch(user, address)
                    if state == 'starting':
                        state = wait_ready()
            except (OSError, PermissionError, ValueError) as exc:
                st.error(f'Démarrage impossible ({type(exc).__name__}). Consultez la commande manuelle dans STEP_8B_MLFLOW.md.')
                return
    if state == 'running':
        st.success('MLflow 3.5.1 disponible sur le port 5000.')
        st.link_button('Ouvrir le tableau de bord MLflow', URL)
        st.caption('Vérifiez les expériences MaintiDoc dans le tableau de bord. Si un autre serveur MLflow était déjà lancé sur ce port, vérifiez sa base de suivi.')
    elif state == 'starting':
        st.info('Démarrage en cours. Actualisez l’état pour afficher le lien.')
    elif state == 'occupied':
        st.warning('Le port 5000 est occupé ou ne répond pas comme MLflow 3.5.1. Vérifiez le serveur local ; aucun second serveur ne sera démarré.')
    elif state == 'failed':
        st.error('Le processus MLflow s’est arrêté. Vérifiez sa console et les dépendances en cache, puis relancez-le.')
    else:
        st.info('Serveur arrêté.')
    st.button('Actualiser l’état MLflow', key='mlflow_refresh')
    st.caption('Le serveur est indépendant de Streamlit. Sous Windows, arrêtez-le avec Ctrl+C dans sa propre console. Les nouveaux résultats s’importent toujours explicitement après les benchmarks.')
