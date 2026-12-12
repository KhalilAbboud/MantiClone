"""Offline checks for the cleanup installer. No services, network or model calls."""
import ast
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _installer_fixtures import step11a as c
@pytest.fixture
def legacy(tmp_path):
    def put(rel, text):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding='utf-8')
    put('.gitignore', 'data/\n.env\n')
    put('providers/semantic_router.py', '# router\n')
    put('src/MantiClone/agent/multiagent_policy.py', '# policy\n')
    source = 'from providers.cloudflare_backend import run_request as run_cloudflare_request\n'
    for n, e in zip(c.RETIRED, c.ERRORS):
        source += f'try:\n    from {n}_provider.backend import {e}, run_request as run_{n}_request\nexcept ModuleNotFoundError:\n    run_{n}_request = None\n'
    source += 'choices = ["ollama", "groq"] + (["multiagent"] if enabled else []) + (["cloudflare"] if run_cloudflare_request else [])'
    for n in c.RETIRED:
        source += f' + (["{n}"] if run_{n}_request else [])'
    source += '\nhelp_text = "Groq, Cloudflare, NVIDIA, Google, Z.ai et OpenRouter utilisent leurs propres identifiants dans .env."\n'
    source += 'errors = (ConfigError, CloudflareConfigError' + ''.join(', '+e for e in c.ERRORS) + ')\n'
    source += 'def show(backend):\n    if backend == "cloudflare":\n        pass\n'
    for n in c.RETIRED:
        source += f'    if backend == "{n}":\n        pass\n'
    source += '    runner = {"cloudflare": run_cloudflare_request' + ''.join(f', "{n}": run_{n}_request' for n in c.RETIRED) + '}.get(backend, run_request)\n'
    put('app.py',source)
    names = dict(zip((*c.ACTIVE, *c.RETIRED), (*c.ACTIVE, *c.LABELS)))
    bot = f'BACKEND_NAMES = {names!r}\nBACKEND_KEYS = {dict.fromkeys(names, ())!r}\nBACKEND_MODULES = {dict((n,n+"_provider") for n in ("cloudflare",*c.RETIRED))!r}\n'
    bot += 'BACKEND_BUTTONS = {f"Backend : {label}": name for name, label in BACKEND_NAMES.items()}\n'
    bot += 'class Bot:\n    def handle(self, has_image, label, uid):\n        if not has_image and label in BACKEND_BUTTONS:\n            self.select_backend(uid, BACKEND_BUTTONS[label])\n            return\n'
    put('telegram_bot.py',bot)
    trace = 'def provider_label(budget):\n    return {"nvidia": "NVIDIA", "cloudflare": "Cloudflare", "gemini": "Gemini", "gemma": "Gemma", "zai": "Z.ai", "openrouter": "OpenRouter"}.get(budget.get("backend"), "Groq")\n'
    trace += 'def main(a):\n    choices=["ollama", "groq", "cloudflare", "nvidia", "gemini", "gemma", "zai", "openrouter"]\n'
    for n in c.RETIRED:
        trace += f'    if a.backend == "{n}":\n        from {n}_provider import backend\n'
    trace += '    return choices\n'
    put('scripts/trace_question.py',trace)
    put('src/MantiClone/agent/runtime.py','def make_client(backend: str = "ollama"):\n    return backend\n')
    put('src/MantiClone/agent/app_support.py','def run_request(backend):\n    multiagent = backend == "multiagent"\n    return multiagent\n')
    source = 'def test_the_backend_selector_defaults_to_ollama_and_its_choice_reaches_the_run(env):\n    assert ["ollama", "groq", "cloudflare", "nvidia", "gemini", "gemma", "zai", "openrouter"]\n'
    for n in c.RETIRED:
        source += f'def test_{n}_selector_uses_only_explicit_{n}_runner(env):\n    from {n}_provider import backend\n'
    put('tests/test_app.py',source)
    put('tests/test_step9c_telegram_backends.py', '''def test_example():
    options = ("ollama", "groq", "cloudflare", "nvidia")
    options = ["ollama", "groq", "cloudflare", "nvidia"]
    choices = ["Backend : NVIDIA", tg.BACK_TO_MANUALS]
    env.bot.handle(message("/backend nvidia", 456))
    env.runners["nvidia"]
    options = ("groq", "ollama", "nvidia")
    env = {"GROQ_API_KEY": "a", "NVIDIA_API_KEY": "b"}
''')
    for rel in c.REMOVE:
        if rel.endswith('_provider'):
            put(rel + '/backend.py', '# retired\n')
        else:
            put(rel, '# retired\n')
    put('eval/results/historical.json', '{"provider":"nvidia"}')
    put('.env','GROQ_API_KEY=preserve-this\nNVIDIA_API_KEY=remove-this\nMAINTIDOC_TELEGRAM_BACKENDS=groq,nvidia,multiagent\nNVIDIA_VISIBLE_DEVICES=all\n')
    return tmp_path


def test_dry_plan_preserves_sources_and_results(legacy):
    before = {p.relative_to(legacy):p.read_bytes() for p in legacy.rglob('*') if p.is_file()}
    changes, removed = c.plan(legacy, env=True)
    assert len(changes) == 8
    assert len(removed) == 20
    assert 'eval/results/historical.json' not in removed
    assert all((legacy/p).read_bytes() == raw for p,raw in before.items())
    assert not (legacy/c.BACKUP).exists()


def test_apply_archives_and_preserves_unrelated(legacy):
    changes, removed = c.plan(legacy, env=True)
    before = {rel:(legacy/rel).read_bytes() for rel in changes}
    before.update(removed)
    c.apply(legacy, changes, removed)
    with zipfile.ZipFile(legacy/c.BACKUP) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == set(before)
        assert all(z.read(rel)==raw for rel,raw in before.items())
    assert all(not (legacy/rel).exists() for rel in c.REMOVE)
    assert 'preserve-this' in (legacy/'.env').read_text()
    assert 'remove-this' not in (legacy/'.env').read_text()
    assert 'NVIDIA_VISIBLE_DEVICES=all' in (legacy/'.env').read_text()
    assert (legacy/'eval/results/historical.json').read_text() == '{"provider":"nvidia"}'
    assert c.plan(legacy, env=True) == ({}, {})


def test_unexpected_import_stops_before_writes(legacy):
    (legacy/'src/unexpected.py').write_text('from nvidia_provider import backend\n')
    with pytest.raises(ValueError, match='remaining retired import'):
        c.plan(legacy)
    assert (legacy/'nvidia_provider/backend.py').exists()
    assert not (legacy/c.BACKUP).exists()


def test_incompatible_source_stops(legacy):
    p=legacy/'app.py'
    p.write_text(p.read_text().replace('Groq, Cloudflare, NVIDIA, Google, Z.ai et OpenRouter utilisent leurs propres identifiants dans .env.', 'modified'))
    with pytest.raises(ValueError, match='incompatible source'):
        c.plan(legacy)
    assert not (legacy/c.BACKUP).exists()


def test_existing_backup_refuses_overwrite(legacy):
    changes,removed=c.plan(legacy)
    path=legacy/c.BACKUP
    path.parent.mkdir()
    path.write_bytes(b'previous backup')
    with pytest.raises(ValueError,match='backup already exists'):
        c.apply(legacy,changes,removed)
    assert path.read_bytes()==b'previous backup'
    assert (legacy/'nvidia_provider/backend.py').exists()


def test_rollback_after_failed_write(legacy,monkeypatch):
    changes,removed=c.plan(legacy)
    before={rel:(legacy/rel).read_bytes() for rel in changes}
    real_replace=Path.replace
    calls=0
    def fail_on_second(self,target):
        nonlocal calls
        calls+=1
        if calls==2:
            raise OSError('simulated')
        return real_replace(self,target)
    monkeypatch.setattr(Path,'replace',fail_on_second)
    with pytest.raises(OSError):
        c.apply(legacy,changes,removed)
    assert all((legacy/rel).read_bytes()==raw for rel,raw in before.items())
    assert all((legacy/rel).exists() for rel in removed)


@pytest.mark.parametrize('text', ['MAINTIDOC_TELEGRAM_BACKEND=nvidia\n','MAINTIDOC_TELEGRAM_BACKENDS=gemini,zai\n','MAINTIDOC_TELEGRAM_BACKENDS=groq,unknown\n'])
def test_env_invalid_config_stops(text):
    with pytest.raises(ValueError):
        c.clean_env(text)


def test_env_retained_and_multiline_values():
    s='GROQ_API_KEY="one\ntwo"\nGEMINI_API_KEY="retired\nsecret"\n# keep\nCLOUDFLARE_API_TOKEN=cf\n'
    assert c.clean_env(s)=='GROQ_API_KEY="one\ntwo"\n# keep\nCLOUDFLARE_API_TOKEN=cf\n'


def test_runtime_unknown_backend_fails_closed():
    class ConfigError(Exception): pass
    ns={'ConfigError':ConfigError}
    exec(c.patch_runtime('def make_client(backend: str = "ollama"):\n    return backend\n'),ns)
    for n in (*c.RETIRED,'bogus','cloudflare','multiagent'):
        with pytest.raises(ConfigError): ns['make_client'](n)
    assert ns['make_client']('groq')=='groq'
    assert ns['make_client']()=='ollama'


def test_crlf_preserved():
    raw=b'def make_client(backend: str = "ollama"):\r\n    return backend\r\n'
    result=c.changed_bytes(raw,c.patch_runtime)
    assert b'\r\n' in result and b'\n' not in result.replace(b'\r\n',b'')
    assert c.changed_bytes(result,c.patch_runtime)==result
