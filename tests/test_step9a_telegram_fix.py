"""Greeting routing and safe operational diagnostics, with no live dependencies."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

import telegram_bot as tg


def update(text, uid=123):
    return {"update_id": 1, "message": {"chat": {"id": uid, "type": "private"},
            "from": {"id": uid, "is_bot": False}, "text": text}}


def result(status="answered", feedback=None, **out):
    final = NS(status=status, answer="private raw answer", citations=[NS(document_id="BROCADEG620", page=79, element_id="a")],
               uncertainties=["private provider diagnostic"], clarification_question=None)
    return {"out": {"final": final, "feedback": feedback, **out}}


@pytest.fixture
def env():
    api, run, audit = Mock(), Mock(return_value=result()), Mock()
    bot = tg.Bot(api, {123: "tech1"}, lambda: {"tech1": ["maintenance"]}, run, audit)
    return NS(bot=bot, api=api, run=run, audit=audit)


@pytest.mark.parametrize("text", ["hi", " HI!! ", "hello there 👋", "Hey", "Bonjour !", "salut", "salam", "السلام عليكم", "thanks", "merci", "bye"])
def test_social_messages_skip_rag(env, text):
    env.bot.handle(update(text))
    env.run.assert_not_called()
    env.api.send.assert_called_once()
    assert "Recherche" not in env.api.send.call_args.args[1]
    env.audit.log_event.assert_not_called()


@pytest.mark.parametrize("text", ["Hi, how many Fibre Channel ports?", "hello what is AL-01?", "high temperature alarm", "What does SALUT mean?", "/brocade hi"])
def test_real_questions_not_swallowed(env, text):
    env.bot.handle(update(text))
    env.run.assert_called_once()
    assert "Recherche" in env.api.send.call_args_list[0].args[1]


def test_unmapped_greeting_not_authorized(env):
    env.bot.handle(update("hi", uid=999))
    env.run.assert_not_called()
    env.api.send.assert_not_called()


@pytest.mark.parametrize("feedback,extra,expected", [
    (None, {"retrieval_error": "retrieval deadline exceeded"}, "retrieval_timeout"),
    (None, {"retrieval_error": "retrieval failed (OperationalError)"}, "retrieval_failed"),
    ("claim verification failed (RateLimitError)", {}, "review_rate_limit"),
    ("vérification des citations impossible (APITimeoutError)", {}, "review_timeout"),
    ("claim verification failed (invalid claim judge JSON/schema)", {}, "review_invalid"),
    ("claim verification failed (PRIVATE secret string)", {}, "review_failed"),
    ("claim verification failed (unexpected)", {"review_errors": ["SECRET"]}, "review_invalid"),
    ("contexte saturé : PRIVATE", {}, "context_limit"),
    ("sortie tronquée (limite de tokens atteinte, 123 caractères)", {}, "output_truncated"),
    ("réponse invalide : PRIVATE", {}, "invalid_answer"),
    ("citations invalides : PRIVATE", {}, "invalid_citations"),
    ("budget d'appels au modèle atteint", {}, "call_budget"),
    ("délai de traitement dépassé", {}, "deadline"),
    ("PRIVATE", {}, "unknown"),
])
def test_failed_status_safe_diagnostics(env, capsys, feedback, extra, expected):
    env.run.return_value = result("failed", feedback, **extra)
    env.bot.handle(update("How many Fibre Channel ports?"))
    text = env.api.send.call_args.args[1]
    assert "Échec de la requête" in text
    assert tg.FAILURE_MESSAGES[expected] in text
    console = capsys.readouterr().out
    assert f"reason={expected}" in console
    assert all(secret not in text+console for secret in ("PRIVATE", "SECRET", "private raw answer", "private provider diagnostic"))
    env.audit.log_event.assert_called_once_with("telegram_agent_failed", {"id": "tech1", "groups": ["maintenance"]}, reason=expected, backend="groq")


def test_raised_http_error_is_sanitized(env, capsys):
    exc = RuntimeError("SECRET https://api.example/key")
    exc.status_code = 429
    env.run.side_effect = exc
    env.bot.handle(update("Ports?"))
    console = capsys.readouterr().out
    assert "reason=provider_http_429" in console
    assert "SECRET" not in console
    assert env.api.send.call_args.args[1] == tg.ERROR


def test_failure_diagnostic_fallback_to_final_uncertainty():
    r = result("failed")
    r["out"]["final"].uncertainties = ["sortie tronquée (PRIVATE)"]
    assert tg.failure_code(r["out"]) == "output_truncated"
    assert "PRIVATE" not in tg.format_answer(r)
