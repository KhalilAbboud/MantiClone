"""Offline regression tests for per-user Telegram backend selection and dispatch."""
import io
from types import SimpleNamespace as NS
from unittest.mock import Mock

from PIL import Image
import pytest
import telegram_bot as tg


def message(text=None, uid=123, chat_type="private", **fields):
    return {"update_id": 1, "message": {"chat": {"id": uid, "type": chat_type},
            "from": {"id": uid, "is_bot": False}, "text": text, **fields}}


def labels(api):
    return [b["text"] for row in api.send.call_args.kwargs["reply_markup"]["keyboard"] for b in row]


@pytest.fixture
def env():
    result = {"out": {"final": NS(status="answered", answer="Grounded answer", citations=[
        NS(document_id="SAN-MAN-001", page=5, element_id="AL-01")], uncertainties=[], clarification_question=None)}}
    runners = {name: Mock(return_value=result) for name in ("ollama", "groq", "cloudflare", "multiagent")}
    api, audit = Mock(), Mock()
    users = {"tech": ["maintenance"], "guest": ["visiteur"]}
    bot = tg.Bot(api, {123: "tech", 456: "guest", 789: "tech"}, lambda: users,
                 tg.dispatch_request(runners), audit, backend="groq", backend_choices=tuple(runners))
    return NS(api=api, audit=audit, users=users, bot=bot, runners=runners)


def no_requests(env):
    for runner in env.runners.values():
        runner.assert_not_called()


def test_menu_entry_and_default(env):
    env.bot.handle(message("/start"))
    assert labels(env.api) == ["✓ Automatique", "Brocade G620", "SAN-MAN-001", tg.BACKEND_MENU]
    assert "Backend actif : Groq" in env.api.send.call_args.args[1]
    no_requests(env)


@pytest.mark.parametrize("opener", ["/backend", tg.BACKEND_MENU])
def test_backend_keyboard_configured_only(env, opener):
    env.bot.handle(message(opener))
    assert labels(env.api) == ["Backend : Ollama", "✓ Backend : Groq", "Backend : Cloudflare", "Backend : Multi-agent (CF + Groq)", tg.BACK_TO_MANUALS]
    assert "photos si sa vision cloud est activée" in env.api.send.call_args.args[1]
    no_requests(env)


@pytest.mark.parametrize("backend", ["ollama", "groq", "cloudflare", "multiagent"])
def test_select_and_dispatch(env, backend):
    env.bot.handle(message("SAN-MAN-001"))
    env.bot.handle(message("Backend : " + tg.BACKEND_NAMES[backend]))
    assert "✓ SAN-MAN-001" in labels(env.api)
    assert "Backend actif : " + tg.BACKEND_NAMES[backend] in env.api.send.call_args.args[1]
    no_requests(env)
    for _ in range(2):
        env.bot.handle(message("What does AL-01 mean?"))
        env.runners[backend].assert_called_with("What does AL-01 mean?", {"id": "tech", "groups": ["maintenance"]}, env.audit,
                                               backend=backend, equipment_id=None, image=None, manual_id="SAN-MAN-001")
        assert tg.BACKEND_NAMES[backend] in env.api.send.call_args_list[-2].args[1]
    assert env.runners[backend].call_count == 2
    for name in set(env.runners) - {backend}:
        env.runners[name].assert_not_called()


def test_manual_and_backend_independent(env):
    env.bot.handle(message("/backend cloudflare"))
    env.bot.handle(message("SAN-MAN-001"))
    env.bot.handle(message("/brocade What ports?"))
    assert env.runners["cloudflare"].call_args.kwargs["manual_id"] == "BROCADEG620"
    env.bot.handle(message("/manual"))
    assert "✓ SAN-MAN-001" in labels(env.api)
    env.bot.handle(message("/backend"))
    assert "✓ Backend : Cloudflare" in labels(env.api)
    env.bot.handle(message(tg.BACK_TO_MANUALS))
    assert "✓ SAN-MAN-001" in labels(env.api)
    env.bot.handle(message("What does the LED mean?"))
    assert env.runners["cloudflare"].call_args.kwargs["manual_id"] == "SAN-MAN-001"


def test_users_isolated_even_same_account(env):
    env.bot.handle(message("/backend cloudflare", 123))
    env.bot.handle(message("/backend multiagent", 456))
    env.bot.handle(message("Question?", 789))
    assert env.runners["groq"].call_args.args[1]["id"] == "tech"
    env.bot.handle(message("Question?", 456))
    assert env.runners["multiagent"].call_args.args[1]["groups"] == ["visiteur"]
    env.bot.handle(message("Question?", 123))
    assert env.runners["cloudflare"].call_args.args[1]["groups"] == ["maintenance"]


def test_restart_resets_to_configured_default(env):
    env.bot.handle(message("/backend cloudflare"))
    fresh = tg.Bot(env.api, env.bot.users, env.bot.list_users, tg.dispatch_request(env.runners), env.audit,
                   backend="groq", backend_choices=tuple(env.runners))
    fresh.handle(message("/backend"))
    assert "✓ Backend : Groq" in labels(env.api)
    fresh.handle(message("Question?"))
    env.runners["groq"].assert_called_once()


@pytest.mark.parametrize("text", ["/backend gemma", "Backend : OpenRouter", "✓ Backend : Z.ai", "/backend arbitrary/path", "/backend groq extra"])
def test_unavailable_backend_never_runs_or_changes_selection(env, text):
    env.bot.handle(message("/backend cloudflare"))
    env.bot.handle(message(text))
    assert "indisponible" in env.api.send.call_args.args[1]
    assert "✓ Backend : Cloudflare" in labels(env.api)
    assert env.bot.active_backend(123) == "cloudflare"
    no_requests(env)


@pytest.mark.parametrize("text", ["/backend", "/backend cloudflare", "Backend : NVIDIA", tg.BACKEND_MENU, tg.BACK_TO_MANUALS])
def test_unmapped_and_group_cannot_switch(env, text):
    env.bot.handle(message(text, 999))
    env.bot.handle(message(text, 123, "group"))
    assert env.bot.backend_by_user == {}
    no_requests(env)


def test_revocation_clears_preference(env):
    env.bot.handle(message("/backend cloudflare"))
    del env.users["tech"]
    env.bot.handle(message("Question?"))
    assert 123 not in env.bot.backend_by_user
    no_requests(env)


def test_identify_mode_no_backend_access(env):
    bot = tg.Bot(env.api, {}, Mock(), Mock(), None, identify=True)
    bot.handle(message("/backend"))
    bot.handle(message("Backend : Groq"))
    bot.list_users.assert_not_called()
    bot.run_request.assert_not_called()
    env.api.send.assert_not_called()


def test_photo_uses_selected_runner(env):
    buf = io.BytesIO()
    Image.new("RGB", (80, 40), "orange").save(buf, format="PNG")
    env.api.download_image.return_value = buf.getvalue()
    env.bot.handle(message("/backend cloudflare"))
    env.bot.handle(message("SAN-MAN-001"))
    env.bot.handle(message(photo=[{"file_id": "abc", "width": 80, "height": 40}], caption="What does this show?"))
    kw = env.runners["cloudflare"].call_args.kwargs
    assert kw["manual_id"] == "SAN-MAN-001" and kw["backend"] == "cloudflare"
    assert kw["image"]
    env.runners["groq"].assert_not_called()


def test_caption_cannot_change_backend(env):
    env.bot.handle(message(photo=[{"file_id": "abc", "width": 80, "height": 40}], caption="/backend cloudflare"))
    assert env.bot.active_backend(123) == "groq"
    env.api.download_image.assert_not_called()
    no_requests(env)


def test_failed_provider_no_fallback_and_safe_console(env, capsys):
    env.bot.handle(message("/backend cloudflare"))
    env.runners["cloudflare"].side_effect = RuntimeError("SECRET_KEY_123")
    env.bot.handle(message("Question?"))
    assert env.api.send.call_args.args == (123, tg.ERROR)
    console = capsys.readouterr().out
    assert "backend=cloudflare" in console and "SECRET_KEY_123" not in console
    assert env.bot.active_backend(123) == "cloudflare"
    for name in ("groq", "ollama", "multiagent"):
        env.runners[name].assert_not_called()


def test_real_question_not_consumed_as_backend_button(env):
    env.bot.handle(message("What is Backend : Groq?"))
    env.runners["groq"].assert_called_once()


def test_configured_runners_with_all_providers():
    base = Mock()
    env = {key: "test-value" for keys in tg.BACKEND_KEYS.values() for key in keys}
    optional = {path: Mock() for path in tg.BACKEND_MODULES.values()}
    importer = Mock(side_effect=lambda path: NS(run_request=optional[path]))
    runners = tg.configured_runners(base, env=env, importer=importer)
    assert list(runners) == [name for name in tg.BACKEND_NAMES if name != "multiagent"]
    assert runners["ollama"] is runners["groq"] is base
    for name, path in tg.BACKEND_MODULES.items():
        assert runners[name] is optional[path]
    base.assert_not_called()
    for run in optional.values():
        run.assert_not_called()


@pytest.mark.parametrize("provider", list(tg.BACKEND_MODULES))
def test_dispatch_each_provider_exactly(provider):
    runners = {name: Mock() for name in tg.BACKEND_NAMES}
    run = tg.dispatch_request(runners)
    audit = Mock()
    user = {"id": "tech", "groups": ["maintenance"]}
    run("Question?", user, audit, backend=provider, image=b"img", equipment_id=None, manual_id="SAN-MAN-001")
    runners[provider].assert_called_once_with("Question?", user, audit, backend=provider, image=b"img", equipment_id=None, manual_id="SAN-MAN-001")
    for other in set(runners) - {provider}:
        runners[other].assert_not_called()


def test_no_credentials_only_local():
    base, importer = Mock(), Mock()
    assert tg.configured_runners(base, env={}, importer=importer) == {"ollama": base}
    importer.assert_not_called()


def test_cloudflare_requires_account_and_token():
    importer = Mock()
    runners = tg.configured_runners(Mock(), env={"CLOUDFLARE_API_TOKEN": "abc", "CLOUDFLARE_ACCOUNT_ID": " "}, importer=importer)
    assert "cloudflare" not in runners
    importer.assert_not_called()


def test_allowlist_narrows_choices():
    base, cf = Mock(), Mock()
    env = {"MAINTIDOC_TELEGRAM_BACKENDS": "groq, Cloudflare", "GROQ_API_KEY": "a", "CLOUDFLARE_API_TOKEN": "b", "CLOUDFLARE_ACCOUNT_ID": "c", "NVIDIA_API_KEY": "d"}
    importer = Mock(return_value=NS(run_request=cf))
    assert tg.configured_runners(base, env=env, importer=importer) == {"groq": base, "cloudflare": cf}
    importer.assert_called_once_with(tg.BACKEND_MODULES["cloudflare"])


@pytest.mark.parametrize("value", ["", "groq,bad", "groq,", "*"])
def test_invalid_allowlist(value):
    with pytest.raises(tg.BotConfigError):
        tg.configured_runners(Mock(), env={"MAINTIDOC_TELEGRAM_BACKENDS": value}, importer=Mock())


def test_optional_import_failure_omitted_and_redacted(capsys):
    base = Mock()
    runners = tg.configured_runners(base, env={"GROQ_API_KEY": "a", "CLOUDFLARE_API_TOKEN": "b", "CLOUDFLARE_ACCOUNT_ID": "c"}, importer=Mock(side_effect=RuntimeError("secret")))
    assert runners == {"ollama": base, "groq": base}
    assert "secret" not in capsys.readouterr().out


def test_default_unavailable_fails_closed():
    with pytest.raises(tg.BotConfigError):
        tg.default_backend({"ollama": Mock()}, {})
    assert tg.default_backend({"ollama": Mock()}, {"MAINTIDOC_TELEGRAM_BACKEND": "ollama"}) == "ollama"


def test_dispatch_rejects_unconfigured():
    base = Mock()
    run = tg.dispatch_request({"groq": base})
    with pytest.raises(tg.BotConfigError):
        run("Q", {}, None, backend="unavailable")
    base.assert_not_called()


def test_all_retained_backends_with_multiagent_enabled():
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
