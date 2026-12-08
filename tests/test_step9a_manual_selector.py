"""Offline tests for the Telegram reply keyboard and per-user manual selection."""
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import telegram_bot as tg


def update(text, uid=123, chat_type="private", **fields):
    return {"update_id": 1, "message": {"chat": {"id": uid, "type": chat_type},
            "from": {"id": uid, "is_bot": False}, "text": text, **fields}}


@pytest.fixture
def env():
    api, run, audit = Mock(), Mock(), Mock()
    final = NS(status="answered", answer="sourced answer", citations=[NS(document_id="SAN-MAN-001", page=5, element_id="AL-01")],
               uncertainties=[], clarification_question=None)
    run.return_value = {"out": {"final": final}}
    users = {"tech": ["maintenance"], "guest": ["visiteur"]}
    bot = tg.Bot(api, {123: "tech", 456: "guest", 789: "tech"}, lambda: users, run, audit)
    return NS(bot=bot, api=api, run=run, audit=audit, users=users)


def labels(markup):
    return [b["text"] for row in markup["keyboard"] for b in row]


@pytest.mark.parametrize("command", ["/start", "/help", "/manual"])
def test_menu_is_native_and_defaults_to_auto(env, command):
    env.bot.handle(update(command))
    env.run.assert_not_called()
    env.api.send.assert_called_once()
    kwargs = env.api.send.call_args.kwargs
    markup = kwargs["reply_markup"]
    assert labels(markup) == ["✓ Automatique", "Brocade G620", "SAN-MAN-001"]
    assert markup["is_persistent"] and markup["resize_keyboard"] and not markup["one_time_keyboard"]
    assert "Manuel actif : Automatique" in env.api.send.call_args.args[1]


@pytest.mark.parametrize("button,manual,active", [
    ("SAN-MAN-001", "SAN-MAN-001", "SAN-MAN-001"),
    ("Brocade G620", "BROCADEG620", "Brocade G620"),
    ("✓ SAN-MAN-001", "SAN-MAN-001", "SAN-MAN-001"),
    ("✓ Brocade G620", "BROCADEG620", "Brocade G620"),
    ("Automatique", None, "Automatique"),
])
def test_button_selection_and_repeated_questions(env, button, manual, active):
    env.bot.handle(update(button))
    env.run.assert_not_called()
    assert labels(env.api.send.call_args.kwargs["reply_markup"]).count("✓ " + active) == 1
    for question in ("What does the orange LED mean?", "What should I check?"):
        env.bot.handle(update(question))
        assert env.run.call_args.args[0] == question
        assert env.run.call_args.kwargs["manual_id"] == manual
        assert env.run.call_args.args[1] == {"id": "tech", "groups": ["maintenance"]}
        assert active in env.api.send.call_args_list[-2].args[1]
    assert env.run.call_count == 2


def test_switch_to_auto(env):
    env.bot.handle(update("SAN-MAN-001"))
    env.bot.handle(update("Automatique"))
    env.bot.handle(update("What does AL-01 mean?"))
    assert env.run.call_args.kwargs["manual_id"] is None  # preserve the graph router


def test_one_off_commands_do_not_change_selection(env):
    env.bot.handle(update("SAN-MAN-001"))
    env.bot.handle(update("/brocade How many ports?"))
    assert env.run.call_args.kwargs["manual_id"] == "BROCADEG620"
    env.bot.handle(update("/auto What does AL-01 mean?"))
    assert env.run.call_args.kwargs["manual_id"] is None
    env.bot.handle(update("What does orange mean?"))
    assert env.run.call_args.kwargs["manual_id"] == "SAN-MAN-001"


@pytest.mark.parametrize("command,manual", [("/san", "SAN-MAN-001"), ("/brocade", "BROCADEG620"), ("/auto", None)])
def test_bare_commands_change_scope(env, command, manual):
    env.bot.handle(update(command))
    env.run.assert_not_called()
    env.bot.handle(update("A question?"))
    assert env.run.call_args.kwargs["manual_id"] == manual


def test_preferences_are_per_telegram_id_not_account(env):
    env.bot.handle(update("SAN-MAN-001", 123))
    env.bot.handle(update("Brocade G620", 456))
    env.bot.handle(update("A question?", 789))  # same MaintiDoc username, different Telegram ID
    assert env.run.call_args.kwargs["manual_id"] is None
    env.bot.handle(update("A question?", 456))
    assert env.run.call_args.kwargs["manual_id"] == "BROCADEG620"
    assert env.run.call_args.args[1]["groups"] == ["visiteur"]
    env.bot.handle(update("A question?", 123))
    assert env.run.call_args.kwargs["manual_id"] == "SAN-MAN-001"


def test_scope_is_not_a_permission_grant(env):
    env.bot.handle(update("SAN-MAN-001", 456))
    env.bot.handle(update("What does AL-01 mean?", 456))
    assert env.run.call_args.args[1] == {"id": "guest", "groups": ["visiteur"]}
    assert env.run.call_args.kwargs["manual_id"] == "SAN-MAN-001"
    del env.users["guest"]
    env.bot.handle(update("What does AL-01 mean?", 456))
    assert env.run.call_count == 1
    assert 456 not in env.bot.manual_by_user


@pytest.mark.parametrize("text", ["SAN-MAN-001", "✓ Brocade G620", "/san", "/auto What does AL-01 mean?"])
def test_unmapped_sender_cannot_change_scope_or_run(env, text):
    env.bot.handle(update(text, 999))
    assert 999 not in env.bot.manual_by_user
    env.run.assert_not_called()
    env.api.send.assert_not_called()


def test_group_selection_ignored(env):
    env.bot.handle(update("SAN-MAN-001", chat_type="group"))
    assert env.bot.manual_by_user == {}
    env.api.send.assert_not_called()


def test_identify_mode_never_opens_menu(env):
    bot = tg.Bot(env.api, {}, Mock(), env.run, env.audit, identify=True)
    bot.handle(update("/manual"))
    bot.handle(update("SAN-MAN-001"))
    bot.handle(update("/start"))
    env.api.send.assert_called_once_with(123, "Votre identifiant Telegram : 123")
    env.run.assert_not_called()
    bot.list_users.assert_not_called()


def test_greeting_does_not_reset_scope(env):
    env.bot.handle(update("SAN-MAN-001"))
    env.bot.handle(update("hi"))
    env.run.assert_not_called()
    env.bot.handle(update("What does orange mean?"))
    assert env.run.call_args.kwargs["manual_id"] == "SAN-MAN-001"


def test_real_questions_containing_button_label_not_swallowed(env):
    env.bot.handle(update("What is SAN-MAN-001?"))
    env.run.assert_called_once()
    assert env.run.call_args.args[0] == "What is SAN-MAN-001?"


def test_menu_reports_current_scope_without_reset(env):
    env.bot.handle(update("SAN-MAN-001"))
    env.bot.handle(update("/start"))
    assert "✓ SAN-MAN-001" in labels(env.api.send.call_args.kwargs["reply_markup"])
    env.bot.handle(update("Question?"))
    assert env.run.call_args.kwargs["manual_id"] == "SAN-MAN-001"


def test_restart_resets_preferences(env):
    env.bot.handle(update("SAN-MAN-001"))
    fresh = tg.Bot(env.api, env.bot.users, env.bot.list_users, env.run, env.audit)
    fresh.handle(update("/manual"))
    assert "✓ Automatique" in labels(env.api.send.call_args.kwargs["reply_markup"])
    fresh.handle(update("Question?"))
    assert env.run.call_args.kwargs["manual_id"] is None


def test_native_keyboard_payload_only_on_first_message():
    conn = Mock()
    conn.getresponse.return_value = NS(status=200, read=lambda n: b'{"ok":true,"result":{}}')
    api = tg.TelegramAPI("123:fake_token", connection_factory=lambda *a, **kw: conn)
    menu = tg.manual_keyboard("SAN-MAN-001")
    api.send(123, "a" * (tg.MAX_RESPONSE_CHUNK + 10), reply_markup=menu)
    payloads = [json.loads(c.kwargs["body"]) for c in conn.request.call_args_list]
    assert len(payloads) == 2
    assert payloads[0]["reply_markup"] == menu and "reply_markup" not in payloads[1]
    assert all(p["protect_content"] and p["link_preview_options"]["is_disabled"] and "parse_mode" not in p for p in payloads)
