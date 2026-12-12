"""Retire five experimental inference backends without deleting historical results.
Run at the repository root, with the application/bot stopped. Dry run first.
"""
from __future__ import annotations

import argparse
import ast
import io
import os
from pathlib import Path
import re
import shutil
import sys
import zipfile

RETIRED = ('nvidia', 'gemini', 'gemma', 'zai', 'openrouter')
ACTIVE = ('ollama', 'groq', 'cloudflare', 'multiagent')
LABELS = ('NVIDIA', 'Gemini', 'Gemma / Flash Lite', 'Z.ai', 'OpenRouter')
ERRORS = ('NvidiaConfigError', 'GeminiConfigError', 'GemmaConfigError', 'ZaiConfigError', 'OpenRouterConfigError')
MODULES = tuple(name + '_provider' for name in RETIRED)
REMOVE = tuple(x for n in RETIRED for x in (
    n + '_provider', f'eval/run_{n}_benchmark.py', f'scripts/smoke_{n}.py', f'tests/test_{n}_backend.py'))
ENV_KEYS = frozenset('''NVIDIA_API_KEY NVIDIA_MODEL NVIDIA_JUDGE_MODEL NVIDIA_PROMPT_TOKENS NVIDIA_MAX_TOKENS NVIDIA_REQUEST_TOKENS NVIDIA_ULTRA_REASONING MAINTIDOC_NVIDIA_VISION
GEMINI_API_KEY GEMINI_MODEL GEMINI_JUDGE_MODEL GEMINI_PROMPT_TOKENS GEMINI_MAX_TOKENS GEMINI_REQUEST_TOKENS GEMINI_HYDROGEN_REASONING MAINTIDOC_GEMINI_VISION GEMMA_REASONING
ZAI_API_KEY ZAI_THINKING MAINTIDOC_ZAI_VISION
OPENROUTER_API_KEY OPENROUTER_MODEL OPENROUTER_JUDGE_MODEL OPENROUTER_VISION_MODEL OPENROUTER_REASONING OPENROUTER_JUDGE_REASONING MAINTIDOC_OPENROUTER_VISION'''.split())
BACKUP = 'data/step11a_backup.zip'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def replace_once(text, old, new, *, optional=False):
    """Require one exact anchor; support already-applied edits."""
    n = text.count(old)
    if n == 1:
        return text.replace(old, new, 1)
    if n == 0 and (optional or (new and text.count(new) == 1)):
        return text
    raise ValueError('missing or duplicate source anchor')


def cut_nodes(text, pred, expected):
    nodes = [n for n in ast.walk(ast.parse(text)) if pred(n)]
    need(len(nodes) in (0, expected), 'partial or unexpected legacy block layout')
    lines = text.splitlines(keepends=True)
    for n in sorted(nodes, key=lambda n: n.lineno, reverse=True):
        start = min([n.lineno, *[d.lineno for d in getattr(n, 'decorator_list', [])]])
        del lines[start-1:n.end_lineno]
    return ''.join(lines)


def backend_if(node, variable):
    if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
        return False
    t = node.test
    return (ast.unparse(t.left) == variable and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)
            and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value in RETIRED)


def retired_try(node):
    return isinstance(node, ast.Try) and any(isinstance(n, ast.ImportFrom) and
        (n.module or '').split('.')[0] in MODULES for n in node.body)


def patch_app(text):
    text = cut_nodes(text, retired_try, 5)
    text = cut_nodes(text, lambda n: backend_if(n, 'backend'), 5)
    for name, err in zip(RETIRED, ERRORS):
        text = replace_once(text, f' + (["{name}"] if run_{name}_request else [])', '', optional=True)
        text = replace_once(text, f', "{name}": run_{name}_request', '', optional=True)
        text = replace_once(text, ', ' + err, '', optional=True)
    text = replace_once(text,
        'Groq, Cloudflare, NVIDIA, Google, Z.ai et OpenRouter utilisent leurs propres identifiants dans .env.',
        'Groq et Cloudflare utilisent leurs propres identifiants dans .env. Multi-agent combine les deux.')
    need('run_cloudflare_request' in text and '"multiagent"' in text, 'Step 10B app integration missing')
    need(not any(f'run_{n}_request' in text for n in RETIRED), 'retired app runner remains')
    ast.parse(text)
    return text


def dict_assignment(text, name, expected, values):
    nodes = [n for n in ast.parse(text).body if isinstance(n, ast.Assign) and
             len(n.targets)==1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name]
    need(len(nodes)==1, 'missing dictionary: ' + name)
    n = nodes[0]
    old = ast.literal_eval(n.value)
    need(isinstance(old, dict) and set(old) in (set(expected), set(values)), 'unexpected keys: ' + name)
    new = {k: old[k] for k in values}
    if old == new:
        return text
    body = name + ' = {\n' + ''.join(f'    {k!r}: {v!r},\n' for k,v in new.items()) + '}\n'
    lines = text.splitlines(keepends=True)
    return ''.join(lines[:n.lineno-1]) + body + ''.join(lines[n.end_lineno:])


def patch_bot(text):
    text = dict_assignment(text, 'BACKEND_NAMES', (*ACTIVE, *RETIRED), ACTIVE)
    text = dict_assignment(text, 'BACKEND_KEYS', (*ACTIVE, *RETIRED), ACTIVE)
    text = dict_assignment(text, 'BACKEND_MODULES', ('cloudflare', *RETIRED), ('cloudflare',))
    anchor = 'BACKEND_BUTTONS = {f"Backend : {label}": name for name, label in BACKEND_NAMES.items()}\n'
    # Retain exact old keyboard labels only as rejected controls, never menu choices.
    text = replace_once(text, anchor, anchor + 'RETIRED_BACKEND_BUTTONS = ' + repr(dict(zip(('Backend : '+s for s in LABELS), RETIRED))) + '\n') if 'RETIRED_BACKEND_BUTTONS = ' not in text else text
    text = replace_once(text,
        '        if not has_image and label in BACKEND_BUTTONS:\n',
        '        if not has_image and label in RETIRED_BACKEND_BUTTONS:\n'
        '            self.select_backend(uid, RETIRED_BACKEND_BUTTONS[label])\n'
        '            return\n'
        '        if not has_image and label in BACKEND_BUTTONS:\n') if 'label in RETIRED_BACKEND_BUTTONS:' not in text else text
    for err in ERRORS:
        text = replace_once(text, f'"{err}", ', '', optional=True)
    ast.parse(text)
    return text


def patch_trace(text):
    text = cut_nodes(text, lambda n: backend_if(n, 'a.backend'), 5)
    text = replace_once(text,
        '["ollama", "groq", "cloudflare", "nvidia", "gemini", "gemma", "zai", "openrouter"]',
        '["ollama", "groq", "cloudflare"]')
    text = replace_once(text,
        '{"nvidia": "NVIDIA", "cloudflare": "Cloudflare", "gemini": "Gemini", "gemma": "Gemma", "zai": "Z.ai", "openrouter": "OpenRouter"}',
        '{"cloudflare": "Cloudflare"}')
    ast.parse(text)
    return text


def patch_runtime(text):
    anchor = 'def make_client(backend: str = "ollama"):\n'
    guard = '    if backend not in ("ollama", "groq"):\n        raise ConfigError("Backend inconnu ou retire.")\n'
    if guard not in text:
        text = replace_once(text, anchor, anchor + guard)
    ast.parse(text)
    return text


def patch_support(text):
    anchor = '    multiagent = backend == "multiagent"\n'
    guard = ('    if backend not in ("ollama", "groq", "multiagent"):\n'
             '        from .runtime import ConfigError\n'
             '        raise ConfigError("Backend inconnu ou retire.")\n')
    if guard not in text:
        text = replace_once(text, anchor, guard + anchor)
    ast.parse(text)
    return text


def patch_app_tests(text):
    removed = {f'test_{n}_selector_uses_only_explicit_{n}_runner' for n in RETIRED}
    text = cut_nodes(text, lambda n: isinstance(n, ast.FunctionDef) and n.name in removed, 5)
    text = replace_once(text,
        '["ollama", "groq", "cloudflare", "nvidia", "gemini", "gemma", "zai", "openrouter"]',
        '["ollama", "groq", "cloudflare"]')
    old = 'def test_the_backend_selector_defaults_to_ollama_and_its_choice_reaches_the_run(env):\n'
    new = old + '    env.monkeypatch.setenv("MAINTIDOC_MULTIAGENT", "0")\n'
    if new not in text:
        text = replace_once(text, old, new)
    if 'def test_multiagent_selector_uses_explicit_profile(env):' not in text:
        text = text.rstrip() + '''\n\n\ndef test_multiagent_selector_uses_explicit_profile(env):
    env.monkeypatch.setenv("MAINTIDOC_MULTIAGENT", "1")
    seen = {}
    env.monkeypatch.setattr(app_support, "run_request", lambda q, user, audit, **k: seen.update(k) or make_result())
    at = login()
    box = next(sb for sb in at.selectbox if sb.label.endswith("Backend mod\\u00e8le"))
    assert set(box.options) == {"ollama", "groq", "cloudflare", "multiagent"}
    box.select("multiagent").run()
    at = ask(at)
    assert seen["backend"] == "multiagent" and not at.exception
'''
    ast.parse(text)
    return text


def patch_bot_tests(text):
    edits = [
        ('("ollama", "groq", "cloudflare", "nvidia")', '("ollama", "groq", "cloudflare", "multiagent")'),
        ('["ollama", "groq", "cloudflare", "nvidia"]', '["ollama", "groq", "cloudflare", "multiagent"]'),
        ('"Backend : NVIDIA", tg.BACK_TO_MANUALS]', '"Backend : Multi-agent (CF + Groq)", tg.BACK_TO_MANUALS]'),
        ('"/backend nvidia", 456', '"/backend multiagent", 456'),
        ('env.runners["nvidia"]', 'env.runners["multiagent"]'),
        ('("groq", "ollama", "nvidia")', '("groq", "ollama", "multiagent")'),
        ('"GROQ_API_KEY": "a", "NVIDIA_API_KEY": "b"', '"GROQ_API_KEY": "a", "CLOUDFLARE_API_TOKEN": "b", "CLOUDFLARE_ACCOUNT_ID": "c"'),
    ]
    for old, new in edits:
        if old not in text and new in text:
            continue
        text = replace_once(text, old, new)
    if 'def test_all_retained_backends_with_multiagent_enabled():' not in text:
        text = text.rstrip() + '''\n\n\ndef test_all_retained_backends_with_multiagent_enabled():
    base, cf = Mock(), Mock()
    env = {"MAINTIDOC_MULTIAGENT": "1", "GROQ_API_KEY": "a",
           "CLOUDFLARE_API_TOKEN": "b", "CLOUDFLARE_ACCOUNT_ID": "c"}
    runners = tg.configured_runners(base, env=env, importer=Mock(return_value=NS(run_request=cf)))
    assert set(runners) == {"ollama", "groq", "cloudflare", "multiagent"}
    assert runners["multiagent"] is base and runners["cloudflare"] is cf


@pytest.mark.parametrize("text", ["/backend nvidia", "Backend : NVIDIA", "Backend : Gemini",
    "Backend : Gemma / Flash Lite", "Backend : Z.ai", "Backend : OpenRouter"])
def test_retired_keyboard_labels_never_dispatch(env, text):
    env.bot.handle(message(text))
    assert "indisponible" in env.api.send.call_args.args[1]
    assert env.bot.active_backend(123) == "groq"
    no_requests(env)
'''
    ast.parse(text)
    return text


PATCHERS = {
    'app.py': patch_app, 'telegram_bot.py': patch_bot, 'scripts/trace_question.py': patch_trace,
    'src/MantiClone/agent/runtime.py': patch_runtime, 'src/MantiClone/agent/app_support.py': patch_support,
    'tests/test_app.py': patch_app_tests, 'tests/test_step9c_telegram_backends.py': patch_bot_tests,
}


def clean_env(text):
    # Parse dotenv assignments, including multiline quoted values, without interpolation.
    from dotenv.parser import parse_stream
    out = []
    for binding in parse_stream(io.StringIO(text)):
        need(not binding.error, 'dotenv syntax error; fix .env or omit --clean-env')
        k, v = binding.key, binding.value
        if k in ENV_KEYS:
            continue
        if k == 'MAINTIDOC_TELEGRAM_BACKEND' and (v or '').strip().lower() in RETIRED:
            raise ValueError('Set MAINTIDOC_TELEGRAM_BACKEND to a retained backend before cleanup')
        if k == 'MAINTIDOC_TELEGRAM_BACKENDS' and v is not None:
            names = [n.strip().lower() for n in v.split(',')]
            need(all(n in (*ACTIVE, *RETIRED) for n in names), 'invalid Telegram backend allowlist')
            kept = [n for n in names if n in ACTIVE]
            need(bool(kept), 'Telegram allowlist would be empty; choose a retained backend')
            if len(kept) != len(names):
                # Preserve all unrelated assignments. This one non-secret setting is rewritten.
                out.append(k + '=' + ','.join(kept) + '\n')
                continue
        out.append(binding.original.string)
    return ''.join(out)


def safe_path(root, rel):
    p = root / rel
    need(p.resolve().is_relative_to(root.resolve()), 'unsafe path: ' + rel)
    need(not p.is_symlink() and not getattr(p, 'is_junction', lambda: False)(), 'linked path: ' + rel)
    return p


def changed_bytes(raw, fn):
    text = raw.decode('utf-8-sig').replace('\r\n', '\n')
    result = fn(text)
    if text == result:
        return raw
    if b'\r\n' in raw:
        result = result.replace('\n', '\r\n')
    return (b'\xef\xbb\xbf' if raw.startswith(b'\xef\xbb\xbf') else b'') + result.encode('utf-8')


def active_import_check(root, changes, removed):
    # AST imports only; historical results and prior installers are not live code.
    dirs = ('src', 'providers', 'scripts', 'eval', 'tests', 'experiments')
    files = [root / n for n in ('app.py', 'telegram_bot.py', 'telegram_tickets.py')]
    files += [p for d in dirs for p in (root/d).rglob('*.py') if not any(
        x in p.parts for x in ('__pycache__', 'results', 'mlflow_tracking', 'artifacts'))]
    for p in files:
        rel = p.relative_to(root).as_posix()
        if rel in removed or not p.is_file():
            continue
        raw = changes.get(rel, p.read_bytes())
        for node in ast.walk(ast.parse(raw.decode('utf-8-sig'), filename=rel)):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or '']
            else:
                continue
            need(not any(m.split('.')[0] in MODULES for m in mods), 'remaining retired import in ' + rel)


def plan(root, *, env=False):
    root = root.resolve()
    need('data/' in (root/'.gitignore').read_text(encoding='utf-8').splitlines(), 'backup directory is not git-ignored')
    need((root/'providers/semantic_router.py').is_file(), 'Step 10A required')
    need((root/'src/MantiClone/agent/multiagent_policy.py').is_file(), 'Step 10B required')
    changes, removed = {}, {}
    for rel, fn in PATCHERS.items():
        p = safe_path(root, rel)
        raw = p.read_bytes()
        try:
            new = changed_bytes(raw, fn)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f'{rel}: incompatible source; do not overwrite manually') from exc
        if raw != new:
            changes[rel] = new
    if env:
        for rel in ('.env.example', '.env'):
            p = safe_path(root, rel)
            if p.is_file():
                raw = p.read_bytes()
                new = changed_bytes(raw, clean_env)
                if raw != new:
                    changes[rel] = new
    for rel in REMOVE:
        p = safe_path(root, rel)
        if p.is_dir():
            for child in p.rglob('*'):
                r = child.relative_to(root).as_posix()
                safe_path(root, r)
                if child.is_file():
                    removed[r] = child.read_bytes()
        elif p.is_file():
            removed[rel] = p.read_bytes()
    active_import_check(root, changes, removed)
    return changes, removed


def apply(root, changes, removed):
    root = root.resolve()
    if not (changes or removed):
        return
    backup = safe_path(root, BACKUP)
    need(not backup.exists(), 'backup already exists; inspect prior installation before applying again')
    backup.parent.mkdir(parents=True, exist_ok=True)
    originals = {rel: (root/rel).read_bytes() for rel in changes}
    originals.update(removed)
    # Private, local rollback archive; no Python test files left in the backup tree.
    with zipfile.ZipFile(backup, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for rel, raw in originals.items():
            z.writestr(rel, raw)
    with zipfile.ZipFile(backup) as z:
        need(z.testzip() is None and set(z.namelist()) == set(originals), 'backup verification failed')
    try:
        for rel, raw in changes.items():
            p = root/rel
            temp = p.with_name(p.name + '.step11a.tmp')
            temp.write_bytes(raw)
            temp.replace(p)
        for rel in REMOVE:
            p = safe_path(root, rel)
            if p.is_dir():
                shutil.rmtree(p)
            elif p.is_file():
                p.unlink()
    except BaseException:
        for rel, raw in originals.items():
            p = root/rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--clean-env', action='store_true', help='Remove known retired provider assignments from local dotenv files; private backup includes original values')
    args = ap.parse_args(argv)
    root = Path(__file__).resolve().parent
    try:
        changes, removed = plan(root, env=args.clean_env)
        for rel in changes:
            print('Update:', rel)
        for rel in REMOVE:
            if rel in removed or any(p.startswith(rel+'/') for p in removed):
                print('Archive:', rel)
        print(f'{len(changes)} files to update; {len(removed)} files to archive.')
        if args.dry_run:
            print('Dry run: no existing files changed.')
        else:
            apply(root, changes, removed)
            print('Cleanup complete. Private rollback archive:', BACKUP if changes or removed else 'no changes needed')
        print('Historical results, databases, Ollama weights and shared dependencies untouched. No model requests.')
        return 0
    except (ValueError, OSError, SyntaxError, ImportError) as exc:
        # Never print .env values or arbitrary OS/SDK exception bodies.
        print('Cleanup stopped:', str(exc) if isinstance(exc, ValueError) and not isinstance(exc, UnicodeError) else type(exc).__name__, file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
