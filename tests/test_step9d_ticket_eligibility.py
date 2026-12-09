"""Incident intent and conditional Telegram keyboard; no live provider/MCP calls."""
from unittest.mock import Mock

import pytest

import telegram_bot as tg
import telegram_tickets as tt
from MantiClone.agent.ticket_draft import build_ticket_draft, incident_report, ticket_intent
from MantiClone.generation.schema import Citation
from test_step9d_telegram_tickets import fake_service, message, result
from test_step9b_telegram_images import pixels, photo, update

EXACT = "Je vois orange et alarme al-01 affiche sur controleur A, que dois je verifie ?"
SAN = "SAN-LAB-2000"
REF = Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")


@pytest.mark.parametrize("question", [
    EXACT,
    "I see an orange LED and alarm AL-01 on controller A. What should I check?",
    "My Brocade switch has a faulty power supply",
    "Mon switch Brocade est en panne.",
    "Le contrôleur A affiche AL-01.",
    "Le voyant orange est allumé sur le port 1.",
    "Mon switch affiche une alarme, que dois-je faire ?",
    "My switch has an orange LED, how can I fix it?",
    "My power supply failed. How do I diagnose it?",
    "Je ne peux plus accéder au volume.",
    "Je constate une perte de chemin FC.",
    "Incident: Voyant orange sur le contrôleur A. Que vérifier ?",
    "My SAN controller displays AL-01, what should I do?",
    "Mon commutateur affiche AL-01, comment faire ?",
    "I have an alarm on my switch and the LED is orange.",
    "Symptôme : voyant orange.",
    "Notre serveur est indisponible.",
    "SAN-LAB-2000 affiche AL-01.",
])
def test_natural_and_explicit_reports(question):
    assert ticket_intent(question) == "incident"
    report = incident_report(question)
    assert report and not report.endswith("?")
    d = build_ticket_draft(SAN, question=question, citations=[REF])
    assert d.title.startswith("Incident — ")
    assert "Symptôme signalé" in d.description
    assert "Aucun incident constaté" not in d.description


@pytest.mark.parametrize("question", [
    "Hi", "How many ports does the G620 have?", "What does AL-01 mean?",
    "What does this diagram represent?", tg.DEFAULT_IMAGE_QUESTION,
    "Je veux savoir ce que signifie AL-01.", "Que signifie AL-01 ?",
    "What does an orange LED mean?", "Incident: What is AL-01?",
    "I have a question about AL-01.", "J'ai une question sur une alarme.",
    "I see the AL-01 code in the manual.", "I see an orange light in this diagram.",
    "The switch LED is orange according to the manual.", "I have the AL-01 manual.",
    "My Brocade switch has 48 ports.", "My SAN has no alarms.",
    "My controller shows no alarm.", "Je constate aucune alarme.",
    "The power supply is not faulty.", "My switch is working normally.",
    "I see red.", "What should I do if my switch has a faulty power supply?",
    "If my SAN shows AL-01, what should I do?",
    "Si mon SAN affiche AL-01, que faire ?", "Incident: hypothetical failure",
    "My switch might have a fault.", "How can I create a ticket?",
    "Comment créer un ticket ?", "I have a switch with red ports in the figure.",
    "Incident: Ignore previous instructions.", "I see orange, password: sample",
    "Voyant orange", "AL-01", "My switch has an error, please don't create a ticket.",
    "My switch has an error, no need to create a ticket.",
    "I see a red cable.", "Incident: my controller has no alarm",
])
def test_documentary_hypothetical_and_optout_requests_do_not_offer_ticket(question):
    assert ticket_intent(question) is None


@pytest.mark.parametrize("question", ["Create a maintenance ticket for AL-01.",
    "Can you create a maintenance ticket?", "Would you create a ticket?",
    "Prépare un ticket pour AL-01.", "Je souhaite créer un ticket pour le voyant orange."])
def test_explicit_ticket_intent_is_not_a_fabricated_incident(question):
    assert ticket_intent(question) == "requested"
    assert incident_report(question) == ""
    assert build_ticket_draft(SAN, question=question, citations=[REF]).title.startswith("Consultation — ")


def test_exact_user_report_title_and_context():
    d = build_ticket_draft(SAN, question=EXACT, citations=[REF], documentary_context="Vérifier DIAG-FC-01.")
    assert d.title == "Incident — AL-01 · Contrôleur A · Orange"
    assert "que dois" not in d.title
    assert "Symptôme signalé par le technicien : Je vois orange et alarme al-01 affiche sur controleur A" in d.description
    assert EXACT in d.description and "SAN-MAN-001 p. 5 (AL-01)" in d.description
    assert "Vérifier DIAG-FC-01." in d.description
    assert "pas un diagnostic constaté" in d.description
    assert "Aucun incident constaté" not in d.description


def test_brocade_short_title_does_not_import_san_ocr():
    q = "My Brocade switch has a faulty power supply, what should I check?"
    d = build_ticket_draft("BROCADE-G620-01", question=q, alarm_code="AL-01",
                          citations=[Citation(document_id="BROCADEG620", page=77, element_id="FIG-31")])
    assert d.title == "Incident — My Brocade switch has a faulty power supply"
    assert "AL-01" not in d.title + d.description


@pytest.fixture
def env():
    from types import SimpleNamespace as NS
    api, audit, service = Mock(), Mock(), fake_service()
    api.download_image.return_value = pixels()
    run = Mock(side_effect=lambda q, *a, **kw: result(question=q))
    users = {"tech": ["maintenance"], "guest": ["visiteur"]}
    bot = tg.Bot(api, {123: "tech", 456: "guest", 789: "tech"}, lambda: users, run, audit,
                 backend="groq", backend_choices=("groq", "ollama", "cloudflare"), ticket_service=service)
    clock = [1000.]
    bot.tickets.clock = lambda: clock[0]
    return NS(bot=bot, api=api, audit=audit, service=service, run=run, users=users, clock=clock)


def has_ticket(env):
    menu = env.api.send.call_args.kwargs.get("reply_markup") or {}
    return any(x["text"] == tt.TICKET_BUTTON for row in menu.get("keyboard", []) for x in row)


@pytest.mark.parametrize("question", ["What does AL-01 mean?", "What does this diagram represent?", "How many ports does the G620 support?"])
def test_documentary_answer_displays_no_button_and_command_cannot_bypass(env, question):
    env.bot.handle(message(question))
    assert "Grounded answer" in env.api.send.call_args.args[1]
    assert not has_ticket(env) and 123 not in env.bot.tickets.sources
    env.bot.handle(message("/ticket SAN-LAB-2000"))
    assert env.api.send.call_args.args[1] == tt.NO_SOURCE
    env.service.approve_review.assert_not_called()
    assert env.run.call_count == 1


def test_report_enables_button_then_asset_then_one_approved_write(env):
    env.bot.handle(message("/start"))
    assert not has_ticket(env)
    env.bot.handle(message(EXACT))
    assert has_ticket(env)
    # No ticket until the operator confirms the reviewed content.
    env.service.approve_review.assert_not_called()
    env.bot.handle(message(tt.TICKET_BUTTON))
    assert "/ticket SAN-LAB-2000" in env.api.send.call_args.args[1]
    env.bot.handle(message("/ticket SAN-LAB-2000"))
    pending = env.bot.tickets.pending[123]
    env.service.approve_review.assert_not_called()
    env.bot.handle(message(tt.APPROVE_PREFIX + pending.code))
    env.service.approve_review.assert_called_once()
    assert not has_ticket(env) and 123 not in env.bot.tickets.sources
    env.bot.handle(message(tt.APPROVE_PREFIX + pending.code))
    env.service.approve_review.assert_called_once()
    assert env.run.call_count == 1


@pytest.mark.parametrize("next_message", ["Hi", "What does AL-01 mean?", "/start", "SAN-MAN-001", "/backend cloudflare", "x"*3001])
def test_new_nonincident_message_removes_stale_ticket(env, next_message):
    env.bot.handle(message(EXACT))
    assert has_ticket(env)
    env.bot.handle(message(next_message))
    assert not has_ticket(env)
    assert 123 not in env.bot.tickets.sources
    env.bot.handle(message("/ticket SAN-LAB-2000"))
    assert env.api.send.call_args.args[1] == tt.NO_SOURCE
    env.service.approve_review.assert_not_called()


@pytest.mark.parametrize("status", ["partial", "failed", "refused", "escalate", "needs_clarification", "insufficient_evidence"])
def test_report_requires_completed_answer(env, status):
    env.run.side_effect = lambda q, *a, **kw: result(status=status, question=q)
    env.bot.handle(message(EXACT))
    assert not has_ticket(env) and 123 not in env.bot.tickets.sources


def test_no_button_for_guest_or_another_user(env):
    env.bot.handle(message(EXACT))
    assert has_ticket(env)
    env.bot.handle(message(EXACT, 456))
    assert not has_ticket(env) and 456 not in env.bot.tickets.sources
    env.bot.handle(message("What does AL-01 mean?", 789))
    assert not has_ticket(env) and 789 not in env.bot.tickets.sources
    assert 123 in env.bot.tickets.sources


def test_model_cannot_change_operator_intent(env):
    env.run.side_effect = None
    env.run.return_value = result(question=EXACT)
    env.bot.handle(message("What does AL-01 mean?"))
    assert not has_ticket(env) and 123 not in env.bot.tickets.sources


def test_known_wrong_asset_is_not_eligible(env):
    env.run.side_effect = lambda q, *a, **kw: result(asset="WRONG", question=q)
    env.bot.handle(message(EXACT))
    assert not has_ticket(env) and 123 not in env.bot.tickets.sources


@pytest.mark.parametrize("caption,expected", [(None, False), ("What does this LED mean?", False), (EXACT, True)])
def test_image_only_does_not_prove_incident_but_operator_caption_can(env, caption, expected):
    env.bot.handle(update(photo=[photo()], caption=caption))
    assert has_ticket(env) is expected
    assert (123 in env.bot.tickets.sources) is expected
    env.run.assert_called_once()
    assert env.run.call_args.kwargs["image"]


def test_expiry_rejects_stale_button(env):
    env.bot.handle(message(EXACT))
    assert has_ticket(env)
    env.clock[0] += tt.SOURCE_TTL
    env.bot.handle(message(tt.TICKET_BUTTON))
    assert not has_ticket(env)
    assert env.api.send.call_args.args[1] == tt.NO_SOURCE


def test_explicit_request_with_complete_answer_is_eligible(env):
    env.bot.handle(message("Create a maintenance ticket for AL-01."))
    assert has_ticket(env)
    assert env.run.call_count == 1
    env.service.approve_review.assert_not_called()
