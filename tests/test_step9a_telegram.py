"""Offline tests: fake Telegram, user store and agent; no database/network/model calls."""
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

import telegram_bot as tg


def update(uid=123, text="How many ports?", *, chat_type="private", **fields):
    return {"update_id": 20, "message": {"chat": {"id": uid, "type": chat_type},
            "from": {"id": uid, "is_bot": False}, "text": text, **fields}}


def result(status="answered", answer="48 SFP+ ports", citations=True, **kw):
    final = NS(status=status, answer=answer, citations=[NS(document_id="BROCADEG620", page=79, element_id="e1")] if citations else [],
               uncertainties=kw.get("uncertainties", []), clarification_question=kw.get("clarification_question"))
    return {"out": {"final": final, "proposed_ticket": "do not execute"}}


@pytest.fixture
def setup():
    api, run, audit = Mock(), Mock(return_value=result()), Mock()
    users = {"tech1": ["maintenance"], "guest1": ["visiteur"]}
    bot = tg.Bot(api, {123: "tech1", 456: "guest1"}, lambda: users, run, audit)
    return NS(bot=bot, api=api, run=run, audit=audit, users=users)


def test_mapping():
    assert tg.parse_users('{"123":"tech1", "456":"guest1"}') == {123: "tech1", 456: "guest1"}


@pytest.mark.parametrize("value", ["", "{}", "[]", '{"abc":"tech1"}', '{"-1":"tech1"}', '{"0":"tech1"}',
    '{"01":"tech1"}', '{"123":"tech1","123":"guest1"}', '{"123":["maintenance"]}', '{"123":"wrong user"}',
    '{"9007199254740992":"tech1"}'])
def test_bad_mapping(value):
    with pytest.raises(tg.BotConfigError):
        tg.parse_users(value)


def test_private_user_questions_reuse_agent(setup):
    setup.bot.handle(update())
    setup.run.assert_called_once_with("How many ports?", {"id": "tech1", "groups": ["maintenance"]}, setup.audit,
                                      backend="groq", equipment_id=None, image=None, manual_id=None)
    text = setup.api.send.call_args.args[1]
    assert "48 SFP+ ports" in text and "BROCADEG620" in text and "p. 79" in text
    assert "do not execute" not in text


@pytest.mark.parametrize("command,manual", [("/san", "SAN-MAN-001"), ("/brocade", "BROCADEG620")])
def test_manual_commands(setup, command, manual):
    setup.bot.handle(update(text=command+"\n How many ports?"))
    assert setup.run.call_args.kwargs["manual_id"] == manual
    assert setup.run.call_args.args[0] == "How many ports?"


def test_guest_groups_not_escalated(setup):
    setup.bot.handle(update(uid=456))
    assert setup.run.call_args.args[1] == {"id": "guest1", "groups": ["visiteur"]}


def test_unmapped_user_no_lookup_or_agent(setup):
    setup.bot.list_users = Mock(side_effect=AssertionError("must not access store"))
    setup.bot.handle(update(uid=999))
    setup.bot.handle(update(uid=999, text="/start"))
    setup.bot.list_users.assert_not_called()
    setup.run.assert_not_called()
    setup.api.send.assert_called_once_with(999, tg.DENIED)


@pytest.mark.parametrize("msg", [update(chat_type="group"), update(chat_type="supergroup"), update(chat_type="channel"),
    update(**{"from": {"id": 123, "is_bot": True}}), update(**{"from": {"id": 456, "is_bot": False}}),
    update(sender_chat={"id": 123}), {"edited_message": update()["message"]}, {"message": []}, None])
def test_non_private_or_invalid_messages_ignored(setup, msg):
    setup.bot.handle(msg)
    setup.run.assert_not_called()
    setup.api.send.assert_not_called()


@pytest.mark.parametrize("command", ["/id", "/start"])
def test_discovery_isolated(command):
    api = Mock()
    run, store = Mock(), Mock()
    bot = tg.Bot(api, {}, store, run, None, identify=True)
    bot.handle(update(text=command))
    bot.handle(update(text="query"))
    store.assert_not_called()
    run.assert_not_called()
    api.send.assert_called_once_with(123, "Votre identifiant Telegram : 123")


@pytest.mark.parametrize("text", ["/help", "/start", "/id", "/create_ticket", "", "x"*3001, "/san"])
def test_no_model_for_commands_or_invalid_question(setup, text):
    setup.bot.handle(update(text=text))
    setup.run.assert_not_called()
    setup.api.send.assert_called_once()


def test_store_failure_fails_closed(setup):
    setup.bot.list_users = Mock(side_effect=OSError("secret path"))
    setup.bot.handle(update())
    setup.run.assert_not_called()
    setup.api.send.assert_not_called()


def test_revoked_account(setup):
    del setup.users["tech1"]
    setup.bot.handle(update())
    setup.run.assert_not_called()


def test_revocation_after_agent_prevents_disclosure(setup):
    def run(*args, **kwargs):
        setup.users["tech1"] = ["visiteur"]
        return result()
    setup.bot.run_request = run
    setup.bot.handle(update())
    assert setup.api.send.call_args.args == (123, tg.DENIED)


def test_provider_exception_redacted(setup):
    setup.run.side_effect = RuntimeError("secret key xyz")
    setup.bot.handle(update())
    assert setup.api.send.call_args.args == (123, tg.ERROR)
    setup.audit.log_event.assert_called_once_with("telegram_run_failed", {"id": "tech1", "groups": ["maintenance"]}, error="RuntimeError")


def test_partial_includes_limits():
    text = tg.format_answer(result("partial", uncertainties=["not enough evidence for part two"]))
    assert "Réponse partielle" in text and "not enough evidence for part two" in text


@pytest.mark.parametrize("status", ["refused", "insufficient_evidence", "failed", "escalate", "unknown"])
def test_unsafe_or_unavailable_answer_not_echoed(status):
    assert "SECRET" not in tg.format_answer(result(status, answer="SECRET"))


def test_answered_requires_citations():
    assert "SECRET" not in tg.format_answer(result(answer="SECRET", citations=False))


def test_clarification():
    assert "Which device?" in tg.format_answer(result("needs_clarification", clarification_question="Which device?"))


def test_chunks_preserve_unicode():
    text = "🔥"*2500 + "\n" + "a "*2500
    chunks = list(tg.split_text(text))
    assert "".join(chunks) == text
    assert all(len(s.encode("utf-16-le")) // 2 <= 4096 for s in chunks)


def fake_api(status=200, payload=None):
    conn = Mock()
    conn.getresponse.return_value = NS(status=status, read=lambda n: json.dumps(payload if payload is not None else {"ok": True, "result": {}}).encode())
    factory = Mock(return_value=conn)
    return tg.TelegramAPI("123:fake_token", connection_factory=factory), conn, factory


def test_api_uses_fixed_https_host_and_plain_text():
    api, conn, factory = fake_api()
    api.send(123, "<script> *markdown* https://example.com")
    factory.assert_called_once_with("api.telegram.org", timeout=40)
    assert conn.request.call_args.args == ("POST", "/bot123:fake_token/sendMessage")
    body = json.loads(conn.request.call_args.kwargs["body"])
    assert body["protect_content"] and body["link_preview_options"] == {"is_disabled": True}
    assert "parse_mode" not in body and body["chat_id"] == 123
    conn.close.assert_called_once()


def test_api_error_never_leaks_description():
    api, _, _ = fake_api(429, {"ok": False, "error_code": 429, "description": "SECRET", "parameters": {"retry_after": 7}})
    with pytest.raises(tg.BotAPIError) as e:
        api.call("getMe")
    assert e.value.code == 429 and e.value.retry_after == 7 and "SECRET" not in str(e.value)


def test_api_network_error_redacted():
    api, conn, _ = fake_api()
    conn.request.side_effect = OSError("https://api.telegram.org/bot123:fake_token")
    with pytest.raises(tg.BotAPIError) as e:
        api.call("getMe")
    assert "fake_token" not in str(e.value) and e.value.__suppress_context__


def test_poll_discards_backlog_and_deduplicates():
    api, bot = Mock(), Mock()
    current = {"update_id": 12, "message": {}}
    api.updates.side_effect = [[{"update_id": 10}], [current, {"update_id": 10}, current, {"update_id": 11}], KeyboardInterrupt]
    with pytest.raises(KeyboardInterrupt):
        tg.poll(api, bot)
    assert [c.args[0]["update_id"] for c in bot.handle.call_args_list] == [11, 12]
    assert [c.args for c in api.updates.call_args_list] == [(-1, 0), (11, 25), (13, 25)]


def test_poll_uses_backoff_and_stops_on_conflict():
    api, bot, sleep = Mock(), Mock(), Mock()
    api.updates.side_effect = [[], tg.BotAPIError(429, 5), tg.BotAPIError(409)]
    with pytest.raises(tg.BotAPIError) as e:
        tg.poll(api, bot, sleep=sleep)
    assert e.value.code == 409
    sleep.assert_called_once_with(5)
    bot.handle.assert_not_called()
