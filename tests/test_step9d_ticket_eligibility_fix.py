"""Regression: natural French follow-up questions must not mask a report."""
import pytest
from MantiClone.agent.ticket_draft import incident_report, ticket_intent, build_ticket_draft
from test_step9d_ticket_eligibility import env, has_ticket, SAN, REF
from test_step9d_telegram_tickets import message, result
import telegram_tickets as tt

REPORT = "Je vois orange et alarme al-01 affiche sur controleur A"
EXACT = REPORT + ", que je dois faire ?"

@pytest.mark.parametrize("tail", [", que je dois faire ?", ", que je dois vérifier ?", ", que dois-je faire ?", ", que nous devons faire ?", ", que on doit faire ?", ", que je peux faire ?", ", que faut-il vérifier ?", ". Que devrais-je faire ?"])
def test_report_followup_variants(tail):
    q = REPORT + tail
    assert incident_report(q) == REPORT
    assert ticket_intent(q) == "incident"
    assert build_ticket_draft(SAN, question=q, citations=[REF]).title == "Incident — AL-01 · Contrôleur A · Orange"

@pytest.mark.parametrize("q", ["whats is AL-01 ?", "What is AL-01?", "Que je dois faire si AL-01 apparaît ?", "Je vois AL-01 dans le manuel, que je dois faire ?", "Si je vois AL-01, que je dois faire ?", "Je ne vois aucune alarme, que je dois faire ?", "I have a question about AL-01, what should I check?"])
def test_does_not_invent_incident(q):
    assert ticket_intent(q) is None


def test_exact_user_message_offers_ticket(env):
    env.bot.handle(message("/san"))
    env.bot.handle(message(EXACT))
    assert has_ticket(env)
    assert 123 in env.bot.tickets.sources
    env.service.approve_review.assert_not_called()
    env.bot.handle(message(tt.TICKET_BUTTON))
    assert "/ticket SAN-LAB-2000" in env.api.send.call_args.args[1]
    env.bot.handle(message("/ticket SAN-LAB-2000"))
    assert 123 in env.bot.tickets.pending
    env.service.approve_review.assert_not_called()

@pytest.mark.parametrize("status", ["partial", "failed", "needs_clarification", "escalate", "refused", "insufficient_evidence"])
def test_exact_report_still_needs_eligible_answer(env, status):
    env.run.side_effect = lambda q, *a, **kw: result(status=status, question=q)
    env.bot.handle(message(EXACT))
    assert not has_ticket(env)
    assert 123 not in env.bot.tickets.sources
    env.service.approve_review.assert_not_called()


def test_typo_question_reaches_answer_pipeline_unmodified(env):
    q = "whats is AL-01 ?"
    env.bot.handle(message(q))
    assert env.run.call_args.args[0] == q
    assert "Grounded answer" in env.api.send.call_args.args[1]
    assert not has_ticket(env)
