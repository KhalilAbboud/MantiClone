"""Offline UI/approval tests, plus an optional shared-helper contract test.
No Telegram, provider, database or MCP network calls are made.
"""
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

import telegram_bot as tg
import telegram_tickets as tt


def message(text, uid=123, chat_type="private", **fields):
    return {"update_id": 1, "message": {"chat": {"id": uid, "type": chat_type},
            "from": {"id": uid, "is_bot": False}, "text": text, **fields}}


REPORT = "I see an orange LED and alarm AL-01 on controller A. What should I check?"


def result(status="answered", doc="SAN-MAN-001", asset=None, citations=True, question=REPORT):
    refs = [NS(document_id=doc, page=5, element_id="AL-01")] if citations else []
    return {"request_id": "abc123", "question": question, "out": {
        "document_ids": [doc], "equipment_id": asset, "observations": {"alarm_code": "AL-01"},
        "tickets": [{"ticket_id": "INC-104", "title": "PRIVATE_HISTORY"}], "image": b"PRIVATE_IMAGE",
        "final": NS(status=status, answer="Grounded answer", citations=refs, uncertainties=[],
                    clarification_question=None, proposed_ticket="UNTRUSTED_MODEL_DRAFT")}}


@dataclass(frozen=True)
class Review:
    equipment_id: str
    title: str
    description: str
    request_id: str
    user_id: str
    groups: tuple


def fake_service():
    """Model the checked contract, not the actual database or shared implementation."""
    service = Mock()
    service.may_create_ticket.side_effect = lambda u: bool(u.get("id") and "maintenance" in u.get("groups", []))
    def document(res, user):
        if not res or not res.get("request_id") or not service.may_create_ticket(user):
            return None
        out = res["out"]
        final = out["final"]
        docs = set(out.get("document_ids") or ()) | {c.document_id for c in final.citations}
        return next(iter(docs)) if final.status == "answered" and final.citations and len(docs) == 1 else None
    def draft(res, user):
        if not document(res, user):
            return None
        eq = res["out"].get("equipment_id")
        if eq not in {"SAN-LAB-2000", "BROCADE-G620-01"}:
            return None
        return NS(equipment_id=eq, title="Alerte maintenance", description="Source AL-01\nApprobation requise.")
    def bind(res, user, asset):
        doc = document(res, user)
        valid = {"SAN-MAN-001": "SAN-LAB-2000", "BROCADEG620": "BROCADE-G620-01"}
        if valid.get(doc) != asset or res["out"].get("equipment_id") not in {None, asset}:
            return None
        return {**res, "out": {**res["out"], "equipment_id": asset}}
    def review(res, user, title, description):
        assert draft(res, user)
        return Review(res["out"]["equipment_id"], title, description, res["request_id"], user["id"], tuple(user["groups"]))
    service.ticket_document.side_effect = document
    service.ticket_answer_context.return_value = "Grounded answer"
    service.bind_ticket_asset.side_effect = bind
    service.draft_for.side_effect = draft
    service.review_ticket.side_effect = review
    service.approve_review.return_value = {"ticket_id": "INC-1001", "status": "open"}
    return service


@pytest.fixture
def env():
    api, audit, run = Mock(), Mock(), Mock(return_value=result())
    users = {"tech": ["maintenance"], "guest": ["visiteur"]}
    service = fake_service()
    bot = tg.Bot(api, {123: "tech", 456: "guest", 789: "tech"}, lambda: users, run, audit,
                 backend="groq", backend_choices=("groq", "ollama"), ticket_service=service)
    clock = [1000.]
    bot.tickets.clock = lambda: clock[0]
    return NS(bot=bot, service=service, api=api, audit=audit, run=run, users=users, clock=clock)


def ask(env, uid=123):
    env.bot.handle(message(REPORT, uid))


def prepare(env, uid=123, asset="SAN-LAB-2000"):
    env.bot.handle(message("/ticket " + asset, uid))
    return env.bot.tickets.pending[uid]


def pending(env, uid=123):
    ask(env, uid)
    return prepare(env, uid)


def approve(env, p, uid=123):
    env.bot.handle(message(tt.APPROVE_PREFIX + p.code, uid))


def last(env):
    return env.api.send.call_args.args[1]


def buttons(env):
    return [x["text"] for row in env.api.send.call_args.kwargs["reply_markup"]["keyboard"] for x in row]


def test_opt_in_only():
    api = Mock()
    bot = tg.Bot(api, {123: "tech"}, lambda: {"tech": ["maintenance"]}, Mock(), Mock())
    bot.handle(message("/start"))
    assert tt.TICKET_BUTTON not in [b["text"] for row in api.send.call_args.kwargs["reply_markup"]["keyboard"] for b in row]
    bot.handle(message("/ticket SAN-LAB-2000"))
    assert api.send.call_args.args[1] == tt.DISABLED
    bot.run_request.assert_not_called()


def test_only_maintenance_sees_button(env):
    env.bot.handle(message("/start"))
    assert tt.TICKET_BUTTON not in buttons(env)
    env.bot.handle(message("/start", 456))
    assert tt.TICKET_BUTTON not in buttons(env)
    env.bot.handle(message("/ticket SAN-LAB-2000", 456))
    assert last(env) == tt.DENIED
    env.run.assert_not_called()
    env.service.approve_review.assert_not_called()


def test_no_source_no_ticket(env):
    env.bot.handle(message(tt.TICKET_BUTTON))
    assert last(env) == tt.NO_SOURCE
    env.run.assert_not_called()
    env.service.approve_review.assert_not_called()


def test_source_minimized_no_model_draft_or_image(env):
    ask(env)
    source = env.bot.tickets.sources[123].result
    assert set(source) == {"request_id", "question", "out"}
    assert not hasattr(source["out"]["final"], "answer")
    assert source["out"]["ticket_context"] == "Grounded answer"
    assert not hasattr(source["out"]["final"], "proposed_ticket")
    assert "PRIVATE_HISTORY" not in repr(source) and "PRIVATE_IMAGE" not in repr(source)
    env.service.approve_review.assert_not_called()


def test_asset_prompt_and_exact_review(env):
    ask(env)
    env.bot.handle(message(tt.TICKET_BUTTON))
    assert "/ticket SAN-LAB-2000" in last(env)
    assert 123 not in env.bot.tickets.pending
    p = prepare(env)
    preview = env.api.send.call_args_list[-2].args[1]
    assert p.review.equipment_id in preview and p.review.title in preview and p.review.description in preview
    assert "UNTRUSTED_MODEL_DRAFT" not in preview
    assert buttons(env) == [tt.APPROVE_PREFIX + p.code, tt.CANCEL_PREFIX + p.code]
    env.service.approve_review.assert_not_called()
    assert env.run.call_count == 1


def test_known_operator_asset_no_rebinding_needed(env):
    env.run.return_value = result(asset="SAN-LAB-2000")
    ask(env)
    env.bot.handle(message(tt.TICKET_BUTTON))
    assert env.bot.tickets.pending[123].review.equipment_id == "SAN-LAB-2000"
    env.service.bind_ticket_asset.assert_not_called()
    env.service.approve_review.assert_not_called()


@pytest.mark.parametrize("asset", ["BROCADE-G620-01", "SAN-MAN-001", "bad", "X"*41, "SAN-LAB-2000 extra"])
def test_invalid_or_wrong_family_asset(env, asset):
    ask(env)
    env.bot.handle(message("/ticket " + asset))
    assert last(env) == tt.INVALID_ASSET
    assert 123 not in env.bot.tickets.pending
    env.service.approve_review.assert_not_called()


@pytest.mark.parametrize("status", ["partial", "failed", "refused", "needs_clarification", "insufficient_evidence", "escalate"])
def test_non_answered_never_eligible(env, status):
    env.run.return_value = result(status=status)
    ask(env)
    env.bot.handle(message("/ticket SAN-LAB-2000"))
    assert last(env) == tt.NO_SOURCE
    env.service.approve_review.assert_not_called()


def test_multidocument_never_eligible(env):
    env.run.return_value["out"]["document_ids"].append("BROCADEG620")
    ask(env)
    assert 123 not in env.bot.tickets.sources


def test_no_citations_never_eligible(env):
    env.run.return_value = result(citations=False)
    ask(env)
    assert 123 not in env.bot.tickets.sources


def test_confirm_one_write_and_no_replay(env):
    p = pending(env)
    approve(env, p)
    env.service.approve_review.assert_called_once_with(p.review, p.result, {"id": "tech", "groups": ["maintenance"]}, env.audit)
    assert "INC-1001" in last(env)
    assert 123 not in env.bot.tickets.sources and 123 not in env.bot.tickets.pending
    approve(env, p)
    assert last(env) == tt.INVALID_REVIEW
    env.bot.handle(message("/ticket SAN-LAB-2000"))
    assert last(env) == tt.NO_SOURCE
    env.service.approve_review.assert_called_once()
    assert env.run.call_count == 1


@pytest.mark.parametrize("text", ["/cancel", tt.CANCEL_BUTTON, "code"])
def test_cancel_is_not_approval(env, text):
    p = pending(env)
    env.bot.handle(message(tt.CANCEL_PREFIX + p.code if text == "code" else text))
    assert "Aucun ticket créé" in last(env)
    approve(env, p)
    env.service.approve_review.assert_not_called()


def test_old_code_cannot_confirm_or_cancel_new_preview(env):
    old = pending(env)
    new = prepare(env)
    assert new.code != old.code
    approve(env, old)
    env.bot.handle(message(tt.CANCEL_PREFIX + old.code))
    assert env.bot.tickets.pending[123] is new
    env.service.approve_review.assert_not_called()
    approve(env, new)
    env.service.approve_review.assert_called_once()


@pytest.mark.parametrize("seconds", [300, 901])
def test_expired_review(env, seconds):
    p = pending(env)
    env.clock[0] += seconds
    approve(env, p)
    assert last(env) == tt.INVALID_REVIEW
    env.service.approve_review.assert_not_called()


def test_expired_source(env):
    ask(env)
    env.clock[0] += tt.SOURCE_TTL
    env.bot.handle(message("/ticket SAN-LAB-2000"))
    assert last(env) == tt.NO_SOURCE


@pytest.mark.parametrize("uid", [456, 789, 999])
def test_other_telegram_id_cannot_confirm(env, uid):
    p = pending(env)
    approve(env, p, uid)
    env.service.approve_review.assert_not_called()
    assert env.bot.tickets.pending[123] is p


def test_group_and_edited_messages_cannot_confirm(env):
    p = pending(env)
    msg = message(tt.APPROVE_PREFIX + p.code)
    env.bot.handle(message(tt.APPROVE_PREFIX + p.code, chat_type="group"))
    env.bot.handle({"edited_message": msg["message"]})
    env.service.approve_review.assert_not_called()


def test_image_caption_cannot_confirm_or_call_model(env):
    p = pending(env)
    env.bot.handle(message("", photo=[], caption=tt.APPROVE_PREFIX+p.code))
    env.service.approve_review.assert_not_called()
    assert env.run.call_count == 1
    env.api.download_image.assert_not_called()


@pytest.mark.parametrize("groups", [None, ["visiteur"], ["maintenance", "new-group"]])
def test_permissions_rechecked_on_approval(env, groups):
    p = pending(env)
    if groups is None:
        del env.users["tech"]
    else:
        env.users["tech"] = groups
    approve(env, p)
    env.service.approve_review.assert_not_called()
    assert 123 not in env.bot.tickets.pending


@pytest.mark.parametrize("command", ["/backend ollama", "SAN-MAN-001", "/auto", "/manual", "/start", "New technical question?"])
def test_changes_invalidate_review(env, command):
    p = pending(env)
    env.bot.handle(message(command))
    approve(env, p)
    env.service.approve_review.assert_not_called()


def test_timeout_consumes_review_and_source(env):
    p = pending(env)
    env.service.approve_review.side_effect = TimeoutError("PRIVATE_TOKEN")
    approve(env, p)
    assert last(env) == tt.UNCERTAIN and "PRIVATE_TOKEN" not in last(env)
    approve(env, p)
    env.bot.handle(message("/ticket SAN-LAB-2000"))
    env.service.approve_review.assert_called_once()


@pytest.mark.parametrize("response", [{}, None, {"ticket_id": ""}, {"ticket_id": "bad\nSECRET"}])
def test_no_false_success_without_valid_id(env, response):
    p = pending(env)
    env.service.approve_review.return_value = response
    approve(env, p)
    assert last(env) == tt.UNCERTAIN
    assert 123 not in env.bot.tickets.pending


def test_preview_delivery_failure_does_not_arm_approval(env):
    ask(env)
    env.api.send.side_effect = [None, tg.BotAPIError(500)]
    with pytest.raises(tg.BotAPIError):
        prepare(env)
    assert 123 not in env.bot.tickets.pending
    env.service.approve_review.assert_not_called()


def test_confirmation_delivery_failure_does_not_repeat_write(env):
    p = pending(env)
    env.api.send.side_effect = tg.BotAPIError(500)
    with pytest.raises(tg.BotAPIError):
        approve(env, p)
    env.api.send.side_effect = None
    approve(env, p)
    env.service.approve_review.assert_called_once()


def test_answer_delivery_failure_does_not_save_source(env):
    env.api.send.side_effect = [None, tg.BotAPIError(500)]
    with pytest.raises(tg.BotAPIError):
        ask(env)
    assert 123 not in env.bot.tickets.sources


def test_restart_discards_pending(env):
    p = pending(env)
    fresh = tg.Bot(env.api, env.bot.users, env.bot.list_users, env.run, env.audit, ticket_service=env.service)
    fresh.handle(message(tt.APPROVE_PREFIX+p.code))
    env.service.approve_review.assert_not_called()


def test_actual_shared_helpers_contract(monkeypatch):
    # Runs on the real repo, skips in an isolated sandbox lacking MantiClone.
    helpers = pytest.importorskip("MantiClone.agent.app_support")
    service_create = Mock(return_value={"ticket_id": "INC-1001", "status": "open"})
    monkeypatch.setattr(helpers, "approve_and_create_ticket", service_create)
    api, audit, run = Mock(), Mock(), Mock(return_value=result())
    bot = tg.Bot(api, {123: "tech"}, lambda: {"tech": ["maintenance"]}, run, audit, ticket_service=helpers)
    bot.handle(message(REPORT))
    bot.handle(message("/ticket SAN-LAB-2000"))
    p = bot.tickets.pending[123]
    service_create.assert_not_called()
    assert p.review.equipment_id == "SAN-LAB-2000" and "AL-01" in p.review.title
    bot.handle(message(tt.APPROVE_PREFIX+p.code))
    service_create.assert_called_once_with(equipment_id=p.review.equipment_id, title=p.review.title,
                                            description=p.review.description, user_id="tech", groups=["maintenance"])
    assert "INC-1001" in api.send.call_args.args[1]
