"""MaintiDoc text-only Telegram client. Local long polling; no public listener or ticket writes."""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import time
from collections.abc import Callable, Mapping


HOST = "api.telegram.org"
POLL_SECONDS = 25
MAX_QUESTION = 3000
MAX_RESPONSE_CHUNK = 2000  # <= 4000 UTF-16 code units, below Telegram's 4096 limit
USERNAME = re.compile(r"[A-Za-z0-9_.-]{1,40}")
TOKEN = re.compile(r"[0-9]+:[A-Za-z0-9_-]+")
MANUALS = {"/san": "SAN-MAN-001", "/brocade": "BROCADEG620", "/auto": None}
MANUAL_BUTTONS = {
    "Automatique": None,
    "Brocade G620": "BROCADEG620",
    "SAN-MAN-001": "SAN-MAN-001",
}
MANUAL_NAMES = {manual: label for label, manual in MANUAL_BUTTONS.items()}


def manual_keyboard(selected: str | None) -> dict:
    """Native private-chat keyboard; the checkmark denotes the user's current scope."""
    def button(label):
        return {"text": ("✓ " if MANUAL_BUTTONS[label] == selected else "") + label}
    return {
        "keyboard": [[button("Automatique")], [button("Brocade G620"), button("SAN-MAN-001")]],
        "resize_keyboard": True,
        "is_persistent": True,
        "one_time_keyboard": False,
    }


def button_label(text: str) -> str:
    # Accept older keyboards too, after selection changes or a bot restart.
    return text.removeprefix("✓ ")

HELP = (
    "MaintiDoc — assistant de maintenance (démo privée).\n"
    "Choisissez un manuel avec les boutons, puis envoyez vos questions en texte.\n"
    "/manual : afficher le sélecteur de manuel\n"
    "/san, /brocade, /auto : changer le manuel pour les prochaines questions\n"
    "/san <question>, /brocade <question>, /auto <question> : choix ponctuel\n"
    "/id : votre identifiant Telegram\n/help : aide\n"
    "Photos et création de tickets non disponibles sur ce client. "
    "N'envoyez pas de données confidentielles ni de mots de passe."
)
DENIED = "Accès refusé. Contactez l'administrateur MaintiDoc."
ERROR = "La requête n'a pas pu être traitée. Réessayez ultérieurement."


class BotConfigError(ValueError):
    """Safe configuration error; messages must not contain secrets."""


class BotAPIError(RuntimeError):
    def __init__(self, code=0, retry_after=0):
        self.code = code
        self.retry_after = retry_after
        super().__init__(f"Telegram API error ({code})")


def parse_users(value: str) -> dict[int, str]:
    """Local administrator-managed mapping: Telegram numeric ID -> existing account."""
    def unique(pairs):
        result = {}
        for key, val in pairs:
            if key in result:
                raise ValueError
            result[key] = val
        return result
    try:
        data = json.loads(value, object_pairs_hook=unique)
        if not isinstance(data, dict) or not data:
            raise ValueError
        result = {}
        for key, user in data.items():
            if not re.fullmatch(r"[1-9][0-9]{0,15}", key) or not isinstance(user, str) or not USERNAME.fullmatch(user):
                raise ValueError
            number = int(key)
            if number >= 2**52:
                raise ValueError
            result[number] = user
        return result
    except (ValueError, TypeError):
        raise BotConfigError("MAINTIDOC_TELEGRAM_USERS must map numeric Telegram IDs to existing MaintiDoc usernames.") from None


class TelegramAPI:
    """Fixed HTTPS origin, JSON POST, no URL/token logging or redirects."""
    def __init__(self, token: str, connection_factory=http.client.HTTPSConnection):
        if not TOKEN.fullmatch(token):
            raise BotConfigError("TELEGRAM_BOT_TOKEN missing or invalid.")
        self._token = token
        self._connect = connection_factory

    def call(self, method: str, **payload):
        if method not in {"getMe", "getUpdates", "sendMessage"}:
            raise ValueError("Unsupported Telegram method")
        conn = None
        try:
            conn = self._connect(HOST, timeout=40)
            conn.request("POST", f"/bot{self._token}/{method}",
                         body=json.dumps(payload, ensure_ascii=True).encode("utf-8"),
                         headers={"Content-Type": "application/json"})
            response = conn.getresponse()
            obj = json.loads(response.read(2_000_000))
            if not isinstance(obj, dict):
                raise ValueError
            if response.status != 200 or obj.get("ok") is not True:
                code = obj.get("error_code", response.status)
                code = code if type(code) is int else response.status
                params = obj.get("parameters") or {}
                retry = params.get("retry_after", 0) if isinstance(params, dict) else 0
                raise BotAPIError(code, min(300, max(0, retry)) if type(retry) is int else 0)
            return obj["result"]
        except BotAPIError:
            raise
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            # Never expose exceptions containing URLs, tokens or remote response bodies.
            raise BotAPIError() from None
        finally:
            if conn is not None:
                conn.close()

    def updates(self, offset: int, timeout: int):
        result = self.call("getUpdates", offset=offset, timeout=timeout,
                           allowed_updates=["message"], limit=20)
        if not isinstance(result, list):
            raise BotAPIError()
        return result

    def send(self, chat_id: int, text: str, *, reply_markup: dict | None = None):
        for index, chunk in enumerate(split_text(text)):
            options = {"reply_markup": reply_markup} if index == 0 and reply_markup is not None else {}
            self.call("sendMessage", chat_id=chat_id, text=chunk,
                      protect_content=True, link_preview_options={"is_disabled": True}, **options)


def split_text(text: str):
    """Plain text; preserve content across messages and keep within Telegram's limit."""
    while text:
        n = min(len(text), MAX_RESPONSE_CHUNK)
        if n < len(text):
            cut = text.rfind("\n", 0, n)
            if cut < n // 2:
                cut = text.rfind(" ", 0, n)
            if cut >= n // 2:
                n = cut + 1
        yield text[:n]
        text = text[n:]


def private_message(update):
    """Ignore groups, channels, other update types, bots and impersonation via sender_chat."""
    if not isinstance(update, dict):
        return None
    message = update.get("message")
    if not isinstance(message, dict) or message.get("sender_chat") or message.get("is_automatic_forward"):
        return None
    chat, sender = message.get("chat"), message.get("from")
    if not isinstance(chat, dict) or not isinstance(sender, dict):
        return None
    uid = sender.get("id")
    if chat.get("type") != "private" or sender.get("is_bot") is not False:
        return None
    if type(uid) is not int or uid <= 0 or type(chat.get("id")) is not int or chat["id"] != uid:
        return None
    return uid, message


# Exact standalone greetings only. A technical question beginning with "Hi" still goes to RAG.
SOCIAL_REPLIES = {
    **dict.fromkeys(("hi", "hey", "hello", "hi there", "hello there", "hey there", "good morning", "good afternoon", "good evening"),
                    "Hi! I'm MaintiDoc. How can I help you with maintenance today?"),
    **dict.fromkeys(("bonjour", "salut", "bonsoir", "coucou"),
                    "Bonjour ! Je suis MaintiDoc. Comment puis-je vous aider ?"),
    **dict.fromkeys(("salam", "salam alaykum", "salam alaikum", "assalamu alaykum", "السلام عليكم", "سلام"),
                    "وعليكم السلام ! Comment puis-je vous aider ?"),
    **dict.fromkeys(("thanks", "thank you", "thanks a lot"), "You're welcome!"),
    **dict.fromkeys(("merci", "merci beaucoup"), "Avec plaisir !"),
    **dict.fromkeys(("bye", "goodbye", "see you"), "Goodbye!"),
    **dict.fromkeys(("au revoir", "a bientot", "à bientôt"), "À bientôt !"),
}


def social_reply(text: str) -> str | None:
    normalized = " ".join(text.casefold().strip(" \t\r\n!?.,;:…👋").split())
    return SOCIAL_REPLIES.get(normalized)


FAILURE_MESSAGES = {
    "retrieval_timeout": "Délai de recherche dépassé.",
    "retrieval_failed": "Erreur technique de recherche.",
    "review_rate_limit": "Limite du fournisseur atteinte pendant la vérification.",
    "review_timeout": "Délai du fournisseur dépassé pendant la vérification.",
    "review_invalid": "Le modèle de vérification a retourné un résultat invalide.",
    "review_failed": "La vérification de la réponse a échoué.",
    "context_limit": "Limite de contexte atteinte.",
    "output_truncated": "La sortie du modèle a été tronquée.",
    "invalid_answer": "Le modèle a retourné une réponse invalide.",
    "invalid_citations": "Les citations n'ont pas pu être validées.",
    "call_budget": "Budget d'appels au modèle atteint.",
    "deadline": "Délai de traitement dépassé.",
    "unknown": "Échec technique de production ou de validation de la réponse.",
}


def failure_code(out: dict) -> str:
    """Classify graph diagnostics using fixed labels, never relay raw model/provider text."""
    retrieval_error = out.get("retrieval_error")
    if retrieval_error:
        return "retrieval_timeout" if retrieval_error == "retrieval deadline exceeded" else "retrieval_failed"
    feedback = out.get("feedback")
    if not isinstance(feedback, str) or not feedback:
        final = out.get("final")
        notes = getattr(final, "uncertainties", None)
        feedback = notes[0] if isinstance(notes, list) and notes and isinstance(notes[0], str) else ""
    f = feedback.casefold()
    if f.startswith("retrieval deadline exceeded"):
        return "retrieval_timeout"
    if f.startswith("retrieval failed ("):
        return "retrieval_failed"
    if f.startswith(("claim verification failed (", "vérification des citations impossible (")):
        # Exception type comes from the graph; never return its raw message.
        if f.endswith("(ratelimiterror)"):
            return "review_rate_limit"
        if f.endswith(("(apitimeouterror)", "(timeouterror)")):
            return "review_timeout"
        if (out.get("review_errors") or "invalid claim judge json/schema" in f or
                "sortie du juge invalide" in f or "claim judge output truncated" in f):
            return "review_invalid"
        return "review_failed"
    for prefix, code in (
        ("contexte saturé", "context_limit"), ("sortie tronquée", "output_truncated"),
        ("réponse invalide", "invalid_answer"), ("citations invalides", "invalid_citations"),
        ("budget d'appels au modèle atteint", "call_budget"), ("délai de traitement dépassé", "deadline"),
    ):
        if f.startswith(prefix):
            return code
    return "unknown"


def exception_code(exc: Exception) -> str:
    """Safe operational categories for raised exceptions, without messages or stack traces."""
    status = getattr(exc, "status_code", None)
    if type(status) is int and status in {400, 401, 403, 404, 413, 429, 500, 502, 503, 504}:
        return f"provider_http_{status}"
    name = type(exc).__name__
    if name in {"ConfigError", "OperationalError", "InterfaceError", "APIConnectionError", "APITimeoutError", "TimeoutError", "ConnectionError", "RateLimitError", "AuthenticationError", "PermissionError"}:
        return name
    return "unexpected_exception"


def format_answer(result: dict) -> str:
    final = result["out"]["final"]
    status = final.status
    labels = {
        "answered": "Réponse sourcée", "partial": "Réponse partielle",
        "needs_clarification": "Clarification nécessaire",
        "insufficient_evidence": "Informations insuffisantes", "escalate": "Escalade nécessaire",
        "refused": "Accès ou demande refusé", "failed": "Échec de la requête",
    }
    if status not in labels:
        return ERROR
    parts = [labels[status]]
    if status in {"answered", "partial"}:
        if not final.citations:
            return "Informations insuffisantes. Aucune source validée."
        parts.append(final.answer)
        parts.append("Sources :\n" + "\n".join(
            f"• {c.document_id} — p. {c.page} — {c.element_id}" for c in final.citations))
        if final.uncertainties:
            parts.append("Limites :\n" + "\n".join(f"• {x}" for x in final.uncertainties))
    elif status == "needs_clarification" and final.clarification_question:
        parts.append(final.clarification_question)
    elif status == "failed":
        parts.append(FAILURE_MESSAGES[failure_code(result["out"])])
        parts.append("Réessayez ou consultez le diagnostic dans la console du bot.")
    return "\n\n".join(parts)


class Bot:
    def __init__(self, api, users: Mapping[int, str], list_users: Callable, run_request: Callable,
                 audit, *, backend="groq", identify=False):
        self.api = api
        self.users = dict(users)
        self.list_users = list_users
        self.run_request = run_request
        self.audit = audit
        self.backend = backend
        self.identify = identify
        # Session preferences only. Never store credentials, ACLs or document content here.
        self.manual_by_user: dict[int, str | None] = {}

    def show_manual(self, uid: int, *, help_text=False):
        selected = self.manual_by_user.get(uid)
        message = (HELP + "\n\n" if help_text else "") + (
            f"Manuel actif : {MANUAL_NAMES[selected]}.\n"
            "Ce choix s'applique aux prochaines questions. Choisissez un autre manuel pour le modifier.")
        self.api.send(uid, message, reply_markup=manual_keyboard(selected))

    def identity(self, uid: int):
        account = self.users.get(uid)
        if not account:
            return None
        try:
            groups = self.list_users().get(account)
            if not isinstance(groups, list) or not groups or not all(isinstance(g, str) and USERNAME.fullmatch(g) for g in groups):
                return None
            return {"id": account, "groups": sorted(set(groups))}
        except Exception:
            return None  # fail closed if the local user store cannot be read

    def handle(self, update):
        incoming = private_message(update)
        if incoming is None:
            return
        uid, msg = incoming
        text = msg.get("text")
        text = text.strip() if isinstance(text, str) else ""
        parts = text.split(maxsplit=1)
        head = parts[0] if parts else ""
        body = parts[1] if len(parts) == 2 else ""
        command = head.lower() if head.startswith("/") else ""
        if command == "/id" or (self.identify and command == "/start"):
            self.api.send(uid, f"Votre identifiant Telegram : {uid}")
            return
        if self.identify:
            return  # bootstrap mode is completely independent of the RAG pipeline
        user = self.identity(uid)
        if user is None:
            # No model calls, identity lookup or manual access for unmapped senders.
            self.manual_by_user.pop(uid, None)
            if command in {"/start", "/help", "/manual"}:
                self.api.send(uid, DENIED)
            return
        if command in {"/start", "/help", "/manual"}:
            self.show_manual(uid, help_text=command != "/manual")
            return
        label = button_label(text)
        if label in MANUAL_BUTTONS:
            self.manual_by_user[uid] = MANUAL_BUTTONS[label]
            self.show_manual(uid)
            return
        if command and command not in MANUALS:
            self.api.send(uid, "Commande inconnue. Utilisez /help.")
            return
        if command in MANUALS and not body.strip():
            self.manual_by_user[uid] = MANUALS[command]
            self.show_manual(uid)
            return
        # An explicit slash command with a question is a one-request override.
        # Auto (None) still uses the original graph's routing rules and ACLs.
        manual_id = MANUALS[command] if command in MANUALS else self.manual_by_user.get(uid)
        question = body.strip() if command in MANUALS else text
        if not question or len(question) > MAX_QUESTION:
            self.api.send(uid, "Envoyez une question en texte (1 à 3000 caractères).")
            return
        if not command and (reply := social_reply(question)) is not None:
            self.api.send(uid, reply)
            return
        self.api.send(uid, f"Recherche dans les manuels en cours… ({MANUAL_NAMES[manual_id]})")
        try:
            result = self.run_request(question, user, self.audit, backend=self.backend,
                                      equipment_id=None, image=None, manual_id=manual_id)
            answer = format_answer(result)
            if result["out"]["final"].status == "failed":
                code = failure_code(result["out"])
                print(f"[Telegram] Agent failed: backend={self.backend}; reason={code}", flush=True)
                self.audit.log_event("telegram_agent_failed", user, reason=code, backend=self.backend)
        except Exception as exc:
            code = exception_code(exc)
            print(f"[Telegram] Request exception: backend={self.backend}; reason={code}", flush=True)
            self.audit.log_event("telegram_run_failed", user, error=type(exc).__name__)
            self.api.send(uid, ERROR)
            return
        # Re-read local ACL groups before returning content; never disclose if revoked/changed during execution.
        if self.identity(uid) != user:
            self.api.send(uid, DENIED)
            return
        self.api.send(uid, answer)


def poll(api, bot, *, sleep=time.sleep):
    # Dedicated demo bot: discard old pending messages on every start, avoiding replay/cost after restart.
    old = api.updates(-1, 0)
    offset = max((u["update_id"] for u in old if isinstance(u, dict) and type(u.get("update_id")) is int), default=-1) + 1
    print("Ready. Send a new message now. Ctrl+C to stop.", flush=True)
    failures = 0
    while True:
        try:
            updates = api.updates(offset, POLL_SECONDS)
            failures = 0
        except BotAPIError as exc:
            if exc.code in {401, 403, 409}:
                raise
            failures += 1
            sleep(exc.retry_after or min(30, 2 ** min(failures, 5)))
            continue
        for update in sorted((u for u in updates if isinstance(u, dict) and type(u.get("update_id")) is int), key=lambda u: u["update_id"]):
            if update["update_id"] < offset:
                continue
            offset = update["update_id"] + 1
            try:
                bot.handle(update)
            except BotAPIError as exc:
                if exc.code in {401, 409}:
                    raise
                # Don't rerun a paid model request after a message delivery failure.
                print(f"Telegram delivery failed ({exc.code}).", flush=True)
                if exc.retry_after:
                    sleep(exc.retry_after)


def main(argv=None):
    from dotenv import load_dotenv
    load_dotenv()
    ap = argparse.ArgumentParser(description="MaintiDoc private Telegram demo")
    ap.add_argument("--identify", action="store_true", help="Only respond to /start or /id; no RAG or account required")
    args = ap.parse_args(argv)
    try:
        api = TelegramAPI(os.environ.get("TELEGRAM_BOT_TOKEN", ""))
        if args.identify:
            bot = Bot(api, {}, None, None, None, identify=True)
        else:
            users = parse_users(os.environ.get("MAINTIDOC_TELEGRAM_USERS", ""))
            backend = os.environ.get("MAINTIDOC_TELEGRAM_BACKEND", "groq")
            if backend not in {"groq", "ollama"}:
                raise BotConfigError("MAINTIDOC_TELEGRAM_BACKEND must be groq or ollama.")
            # Import the existing application only for real requests (identify mode needs no database/models).
            from MantiClone.agent.app_support import run_request
            from MantiClone.agent.audit import AuditLog
            from MantiClone.agent.login import UserStore
            store = UserStore()
            current = store.list_users()
            if any(not current.get(account) for account in users.values()):
                raise BotConfigError("A mapped MaintiDoc account is missing or has no groups. Check scripts/manage_users.py list.")
            bot = Bot(api, users, store.list_users, run_request, AuditLog("data/telegram_audit.jsonl"), backend=backend)
        api.call("getMe")
        print("Telegram bot started (ID discovery only)." if args.identify else "MaintiDoc Telegram bot started (private text QA).", flush=True)
        poll(api, bot)
    except KeyboardInterrupt:
        print("Telegram bot stopped.")
        return 0
    except (BotConfigError, BotAPIError) as exc:
        print(str(exc))
        if isinstance(exc, BotAPIError) and exc.code == 409:
            print("Check for an existing poller or webhook; use a dedicated bot.")
        return 1
    except Exception as exc:
        print(f"Bot startup/runtime failed ({type(exc).__name__}).")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
