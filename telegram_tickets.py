"""Private Telegram ticket review. The existing app_support helpers own ACL,
asset binding, draft construction, exact-content validation and MCP writes.
Only an explicit one-time operator confirmation can invoke approve_review.
Only a filtered, bounded documentary excerpt may be retained; model ticket proposals are never used.
"""
from __future__ import annotations

import copy
import re
import secrets
import time
from dataclasses import dataclass
from types import SimpleNamespace

TICKET_BUTTON = "Préparer un ticket"
APPROVE_PREFIX = "Approuver et créer · "
CANCEL_PREFIX = "Annuler · "
CANCEL_BUTTON = "Annuler le ticket"
SOURCE_TTL = 900
REVIEW_TTL = 300
CODE = re.compile(r"[0-9a-f]{16}")
TICKET_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}")
DISABLED = "La création de tickets est désactivée sur ce bot."
DENIED = "La création de tickets est réservée au groupe maintenance."
NO_SOURCE = "Signalez un incident ou demandez explicitement un ticket. Une réponse sourcée complète sur un seul manuel est nécessaire."
INVALID_ASSET = "Identifiant invalide ou incompatible avec le manuel ou la demande source."
INVALID_REVIEW = "Confirmation absente, périmée ou non valide. Préparez un nouveau brouillon."
UNCERTAIN = "Création non confirmée. Consultez l'onglet Tickets dans Streamlit avant toute nouvelle demande. Aucun nouvel essai automatique."


def ticket_control(text: str) -> bool:
    if text in {TICKET_BUTTON, CANCEL_BUTTON} or text.startswith((APPROVE_PREFIX, CANCEL_PREFIX)):
        return True
    return text.split(maxsplit=1)[0].lower() in {"/ticket", "/approve", "/cancel"} if text else False


def _identity_key(user: dict) -> tuple:
    return user.get("id"), tuple(sorted(user.get("groups") or []))


def _keyboard(*rows):
    return {"keyboard": [[{"text": label} for label in row] for row in rows],
            "resize_keyboard": True, "is_persistent": True, "one_time_keyboard": False}


def _snapshot(result: dict, context: str = "") -> dict:
    """Retain minimal inputs and a bounded, filtered documentary excerpt; never
    retain images, prompts, model ticket proposals or full evidence.
    """
    out = result["out"]
    final = out["final"]
    return {"request_id": result["request_id"], "question": result["question"],
            "out": {"final": SimpleNamespace(status=final.status, citations=copy.deepcopy(final.citations)),
                    "equipment_id": out.get("equipment_id"),
                    "ticket_context": context,
                    **{k: out[k] for k in ("semantic_status", "semantic_intent") if k in out},
                    "document_ids": tuple(out.get("document_ids") or ()),
                    "observations": {"alarm_code": (out.get("observations") or {}).get("alarm_code")},
                    "tickets": [{"ticket_id": t.get("ticket_id")} for t in out.get("tickets") or []]}}


@dataclass(frozen=True)
class Source:
    identity: tuple
    result: dict
    document: str
    expires: float


@dataclass(frozen=True)
class Pending:
    source: Source
    result: dict
    review: object
    code: str
    expires: float


class TicketFlow:
    def __init__(self, service, api, audit, identity, menu, *, clock=time.monotonic):
        self.service, self.api, self.audit = service, api, audit
        self.identity, self.menu, self.clock = identity, menu, clock
        self.sources: dict[int, Source] = {}
        self.pending: dict[int, Pending] = {}

    def allowed(self, user: dict | None) -> bool:
        try:
            return user is not None and bool(self.service.may_create_ticket(user))
        except Exception:
            return False

    def forget(self, uid: int):
        self.sources.pop(uid, None)
        self.pending.pop(uid, None)

    def candidate(self, user: dict, result: dict, question: str) -> Source | None:
        """Compute eligibility without arming a ticket before answer delivery."""
        if not self.allowed(user):
            return None
        try:
            from MantiClone.agent.ticket_draft import ticket_intent
            from MantiClone.agent.multiagent_policy import semantic_ticket_intent
            semantic = semantic_ticket_intent(result["out"])
            # The semantic hint is derived from the operator request only, never
            # the answer or OCR. Explicit refusal and all approval checks remain.
            if result.get("question") != question:
                return None
            if semantic is None:
                if not ticket_intent(question):
                    return None
            else:
                from MantiClone.agent.ticket_draft import ticket_declined
                if not semantic or ticket_declined(question):
                    return None
            doc = self.service.ticket_document(result, user)
            if not doc or not isinstance(result.get("request_id"), str) or not result["request_id"]:
                return None
            context = self.service.ticket_answer_context(result)
            context = context if isinstance(context, str) and len(context) <= 900 else ""
            snapshot = _snapshot(result, context)
            if self.service.ticket_document(snapshot, user) != doc:
                return None
            if snapshot["out"].get("equipment_id") is not None and self.service.draft_for(snapshot, user) is None:
                return None
        except Exception:
            return None  # malformed/ineligible result: fail closed
        return Source(_identity_key(user), snapshot, doc, self.clock() + SOURCE_TTL)

    def remember(self, uid: int, user: dict, source: Source | None):
        """Arm only a successfully delivered answer for the still-current user."""
        self.forget(uid)
        if (source is not None and self.identity(uid) == user and self.allowed(user)
                and source.identity == _identity_key(user) and self.clock() < source.expires):
            self.sources[uid] = source

    def available(self, uid: int, user: dict | None) -> bool:
        if user is None:
            self.forget(uid)
            return False
        return self._source(uid, user) is not None

    def prune(self):
        now = self.clock()
        for uid, source in list(self.sources.items()):
            if now >= source.expires:
                self.forget(uid)
        for uid, pending in list(self.pending.items()):
            if now >= pending.expires:
                self.pending.pop(uid, None)

    def _source(self, uid: int, user: dict) -> Source | None:
        source = self.sources.get(uid)
        if (source is None or source.identity != _identity_key(user)
                or self.clock() >= source.expires or not self.allowed(user)):
            self.forget(uid)
            return None
        return source

    def _send_menu(self, uid: int, text: str):
        self.api.send(uid, text, reply_markup=self.menu(uid))

    def handle(self, uid: int, user: dict, text: str):
        """Only called on a validated private text message from an authorized ID."""
        if not self.allowed(user):
            self.forget(uid)
            self.api.send(uid, DENIED, reply_markup=self.menu(uid))
            return
        if text == CANCEL_BUTTON or text.lower() == "/cancel":
            self.pending.pop(uid, None)
            self._send_menu(uid, "Brouillon annulé. Aucun ticket créé.")
            return
        parts = text.split(maxsplit=1)
        command, arg = parts[0].lower(), parts[1].strip() if len(parts) == 2 else ""
        if text.startswith(CANCEL_PREFIX) or command == "/cancel":
            code = text[len(CANCEL_PREFIX):] if text.startswith(CANCEL_PREFIX) else arg
            p = self.pending.get(uid)
            if p is None or not CODE.fullmatch(code) or not secrets.compare_digest(p.code, code):
                self.api.send(uid, INVALID_REVIEW)
                return
            self.pending.pop(uid, None)
            self._send_menu(uid, "Brouillon annulé. Aucun ticket créé.")
            return
        if text.startswith(APPROVE_PREFIX) or command == "/approve":
            code = text[len(APPROVE_PREFIX):] if text.startswith(APPROVE_PREFIX) else arg
            self._approve(uid, user, code)
            return
        asset = "" if text == TICKET_BUTTON else arg
        self._prepare(uid, user, asset)

    def _prepare(self, uid: int, user: dict, asset: str):
        # Preparing again invalidates the previous approval, even on bad input.
        self.pending.pop(uid, None)
        source = self._source(uid, user)
        if source is None:
            self._send_menu(uid, NO_SOURCE)
            return
        if len(asset) > 40:
            self._send_menu(uid, INVALID_ASSET)
            return
        try:
            # The shared helpers reject wrong manuals, conflicting assets and
            # unverified answers. An asset must be named by the operator, not inferred.
            result = source.result
            if asset:
                result = self.service.bind_ticket_asset(result, user, asset)
            base = self.service.draft_for(result, user) if result is not None else None
            review = self.service.review_ticket(result, user, base.title, base.description) if base is not None else None
        except Exception:
            self._send_menu(uid, "Impossible de préparer un brouillon valide. Aucun ticket créé.")
            return
        if review is None:
            if asset or result is None or result["out"].get("equipment_id") is not None:
                self._send_menu(uid, INVALID_ASSET)
            else:
                example = "SAN-LAB-2000" if source.document == "SAN-MAN-001" else "BROCADE-G620-01"
                self.api.send(uid, "Indiquez l'identifiant de l'actif réel concerné, pas le nom du manuel.\n"
                              f"Exemple : /ticket {example}\n"
                              "Remplacez cet exemple par votre identifiant réel.",
                              reply_markup=_keyboard([CANCEL_BUTTON]))
            return
        # Recheck before displaying any ticket content. The complete snapshot is
        # delivered first; the confirmation keyboard is sent in a separate message.
        if self.identity(uid) != user or self._source(uid, user) is not source:
            self.forget(uid)
            self._send_menu(uid, DENIED)
            return
        code = secrets.token_hex(8)
        self.api.send(uid, "Brouillon — contenu exact à approuver\n\n"
                      f"Équipement : {review.equipment_id}\nTitre : {review.title}\n\n{review.description}")
        if self.identity(uid) != user or self._source(uid, user) is not source:
            self.forget(uid)
            self._send_menu(uid, DENIED)
            return
        self.api.send(uid, "Vérifiez le contenu ci-dessus. Confirmer crée un ticket dans la base. "
                      "Confirmation valable au maximum 5 minutes.",
                      reply_markup=_keyboard([APPROVE_PREFIX + code], [CANCEL_PREFIX + code]))
        self.pending[uid] = Pending(source, result, review, code,
                                    min(source.expires, self.clock() + REVIEW_TTL))

    def _approve(self, uid: int, user: dict, code: str):
        source = self._source(uid, user)
        pending = self.pending.get(uid)
        if pending is None or source is None or pending.source is not source or self.clock() >= pending.expires:
            self.pending.pop(uid, None)
            self._send_menu(uid, INVALID_REVIEW)
            return
        if not CODE.fullmatch(code) or not secrets.compare_digest(pending.code, code):
            self.api.send(uid, INVALID_REVIEW)
            return
        if self.identity(uid) != user:
            self.forget(uid)
            self._send_menu(uid, DENIED)
            return
        # Consume before any write, including uncertain outcomes or failed delivery.
        # Never mint a fresh approval from the same source after an attempted write.
        self.forget(uid)
        try:
            saved = self.service.approve_review(pending.review, pending.result, user, self.audit)
            ticket_id = saved.get("ticket_id") if isinstance(saved, dict) else None
            if not isinstance(ticket_id, str) or not TICKET_ID.fullmatch(ticket_id):
                raise ValueError("invalid ticket confirmation")
        except Exception:
            if self.identity(uid) == user:
                self._send_menu(uid, UNCERTAIN)
            return
        if self.identity(uid) != user:
            self._send_menu(uid, DENIED)
            return
        self._send_menu(uid, f"Ticket enregistré : {ticket_id}.\nConsultez l'onglet Tickets dans Streamlit.")
