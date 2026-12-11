"""MaintiDoc text and image Telegram client. Local long polling; optional explicitly approved tickets."""
from __future__ import annotations

import argparse
import http.client
import importlib
import io
import json
import os
import re
import time
from collections.abc import Callable, Mapping

from telegram_tickets import TicketFlow, TICKET_BUTTON, DISABLED as TICKETS_DISABLED, ticket_control


HOST = "api.telegram.org"
POLL_SECONDS = 25
MAX_QUESTION = 3000
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_SIDE = 8192
FILE_ID = re.compile(r"[A-Za-z0-9_-]{1,512}")
FILE_PATH = re.compile(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*\.[A-Za-z0-9]{1,10}")
DEFAULT_IMAGE_QUESTION = "What does this image show? Identify it using the selected manual and cite your sources."
IMAGE_ERROR = "Image non prise en charge. Envoyez une seule image JPEG ou PNG de 8 Mo maximum."
DOWNLOAD_ERROR = "Impossible de télécharger cette image. Réessayez avec une image JPEG ou PNG."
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
BACKEND_NAMES = {
    "ollama": "Ollama", "groq": "Groq", "cloudflare": "Cloudflare", "multiagent": "Multi-agent (CF + Groq)",
    "nvidia": "NVIDIA", "gemini": "Gemini", "gemma": "Gemma / Flash Lite",
    "zai": "Z.ai", "openrouter": "OpenRouter",
}
BACKEND_BUTTONS = {f"Backend : {label}": name for name, label in BACKEND_NAMES.items()}
BACKEND_MENU = "Changer de backend"
BACK_TO_MANUALS = "Retour aux manuels"
# Same entry points as Streamlit; each provider retains its own configuration,
# model restrictions, quota ledger, audit and vision policy.
BACKEND_MODULES = {
    "cloudflare": "providers.cloudflare_backend", "nvidia": "nvidia_provider.backend",
    "gemini": "gemini_provider.backend", "gemma": "gemma_provider.backend",
    "zai": "zai_provider.backend", "openrouter": "openrouter_provider.backend",
}
BACKEND_KEYS = {
    "ollama": (), "groq": ("GROQ_API_KEY",),
    "multiagent": ("GROQ_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"),
    "cloudflare": ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"),
    "nvidia": ("NVIDIA_API_KEY",), "gemini": ("GEMINI_API_KEY",),
    "gemma": ("GEMINI_API_KEY",), "zai": ("ZAI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
}
CLOUD_NOTICE = ("Le mode multi-agent utilise Cloudflare pour le routage texte et Groq pour la réponse et la vérification. "
                "Les backends cloud envoient les questions et extraits autorisés au fournisseur sélectionné, "
                "ainsi que les photos si sa vision cloud est activée. Utilisez uniquement des données de démonstration autorisées.")


def manual_keyboard(selected: str | None, *, include_backend=False, include_ticket=False) -> dict:
    """Native private-chat keyboard; the checkmark denotes the user's current scope."""
    def button(label):
        return {"text": ("✓ " if MANUAL_BUTTONS[label] == selected else "") + label}
    rows = [[button("Automatique")], [button("Brocade G620"), button("SAN-MAN-001")]]
    if include_backend:
        rows.append([{"text": BACKEND_MENU}])
    if include_ticket:
        rows.append([{"text": TICKET_BUTTON}])
    return {
        "keyboard": rows,
        "resize_keyboard": True,
        "is_persistent": True,
        "one_time_keyboard": False,
    }


def backend_keyboard(selected: str, choices: tuple[str, ...]) -> dict:
    buttons = [{"text": ("✓ " if name == selected else "") + f"Backend : {BACKEND_NAMES[name]}"}
               for name in choices]
    rows = [buttons[i:i+2] for i in range(0, len(buttons), 2)]
    rows.append([{"text": BACK_TO_MANUALS}])
    return {"keyboard": rows, "resize_keyboard": True, "is_persistent": True, "one_time_keyboard": False}


def button_label(text: str) -> str:
    # Accept older keyboards too, after selection changes or a bot restart.
    return text.removeprefix("✓ ")

HELP = (
    "MaintiDoc — assistant de maintenance (démo privée).\n"
    "Choisissez un manuel, puis envoyez une question ou une photo avec sa légende.\n"
    "/manual : afficher le sélecteur de manuel\n"
    "/backend : choisir le backend modèle\n"
    "/san, /brocade, /auto : changer le manuel pour les prochaines questions\n"
    "/san <question>, /brocade <question>, /auto <question> : choix ponctuel\n"
    "/id : votre identifiant Telegram\n/help : aide\n"
    "Photos : JPEG/PNG, 8 Mo maximum, une image à la fois. Création de tickets non disponible. "
    "N'envoyez pas de données confidentielles ni de mots de passe."
)
DENIED = "Accès refusé. Contactez l'administrateur MaintiDoc."
ERROR = "La requête n'a pas pu être traitée. Réessayez ultérieurement."


class BotConfigError(ValueError):
    """Safe configuration error; messages must not contain secrets."""


def configured_runners(base_runner, *, env=None, importer=None):
    """Discover configured runners without network calls or credential output.

    An optional admin allowlist narrows choices. Configuration presence is not
    a live health check. Missing or broken optional modules do not break the
    other backends; the configured default is checked separately at startup.
    """
    env = os.environ if env is None else env
    importer = importlib.import_module if importer is None else importer
    raw = env.get("MAINTIDOC_TELEGRAM_BACKENDS")
    allowed = set(BACKEND_NAMES) if raw is None else {name.strip().lower() for name in raw.split(",")}
    if not allowed or not allowed.issubset(BACKEND_NAMES):
        raise BotConfigError("MAINTIDOC_TELEGRAM_BACKENDS must be a comma-separated list of supported backend names.")
    runners = {}
    for name in BACKEND_NAMES:
        if name == "multiagent" and env.get("MAINTIDOC_MULTIAGENT") != "1":
            continue
        if name not in allowed or not all(env.get(key, "").strip() for key in BACKEND_KEYS[name]):
            continue
        if name in ("ollama", "groq", "multiagent"):
            runners[name] = base_runner
            continue
        try:
            runner = getattr(importer(BACKEND_MODULES[name]), "run_request")
            if not callable(runner):
                raise TypeError
        except Exception:
            # Never print import errors: they may contain environment or paths.
            print(f"[Telegram] Backend unavailable: {name} (provider module unavailable).", flush=True)
            continue
        runners[name] = runner
    return runners


def default_backend(runners, env=None):
    env = os.environ if env is None else env
    selected = env.get("MAINTIDOC_TELEGRAM_BACKEND", "groq").strip().lower()
    if selected not in runners:
        raise BotConfigError("Configured MAINTIDOC_TELEGRAM_BACKEND is unavailable. Check .env, credentials, and the backend allowlist.")
    return selected


def dispatch_request(runners):
    """Use precisely the selected runner; never fall back after an error."""
    runners = dict(runners)
    def run(question, user, audit, *, backend, **kwargs):
        if backend not in runners:
            raise BotConfigError("Selected Telegram backend is unavailable.")
        return runners[backend](question, user, audit, backend=backend, **kwargs)
    return run


class ImageInputError(ValueError):
    """Invalid or oversized image; do not expose untrusted metadata."""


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
        if method not in {"getMe", "getUpdates", "sendMessage", "getFile"}:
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

    def download_image(self, file_id: str) -> bytes:
        """Download only an API-issued relative path from the fixed HTTPS origin."""
        if not isinstance(file_id, str) or not FILE_ID.fullmatch(file_id):
            raise ImageInputError()
        info = self.call("getFile", file_id=file_id)
        if not isinstance(info, dict):
            raise BotAPIError()
        size = info.get("file_size")
        if size is not None and (type(size) is not int or not 0 < size <= MAX_IMAGE_BYTES):
            raise ImageInputError()
        path = info.get("file_path")
        if not isinstance(path, str) or not FILE_PATH.fullmatch(path):
            raise BotAPIError()
        conn = None
        try:
            conn = self._connect(HOST, timeout=40)
            conn.request("GET", f"/file/bot{self._token}/{path}")
            response = conn.getresponse()
            if response.status != 200:
                raise BotAPIError(response.status)
            data = response.read(MAX_IMAGE_BYTES + 1)
            if not data or len(data) > MAX_IMAGE_BYTES:
                raise ImageInputError()
            return data
        except (BotAPIError, ImageInputError):
            raise
        except (OSError, http.client.HTTPException, ValueError, TypeError):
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


def image_file_id(message: dict) -> str:
    """Select the largest allowed photo variant or a JPEG/PNG document."""
    if message.get("media_group_id") is not None:
        raise ImageInputError()
    def valid(item):
        if not isinstance(item, dict):
            return False
        fid, size = item.get("file_id"), item.get("file_size")
        return (isinstance(fid, str) and FILE_ID.fullmatch(fid) is not None
                and (size is None or (type(size) is int and 0 < size <= MAX_IMAGE_BYTES)))
    if "photo" in message:
        photos = message["photo"]
        if not isinstance(photos, list):
            raise ImageInputError()
        candidates = []
        for item in photos:
            if not valid(item):
                continue
            w, h = item.get("width"), item.get("height")
            if type(w) is int and type(h) is int and 0 < w <= MAX_IMAGE_SIDE and 0 < h <= MAX_IMAGE_SIDE and w*h <= MAX_IMAGE_PIXELS:
                candidates.append((w*h, item["file_id"]))
        if candidates:
            return max(candidates)[1]
    elif "document" in message:
        doc = message["document"]
        if valid(doc) and doc.get("mime_type") in {"image/jpeg", "image/png"}:
            return doc["file_id"]
    raise ImageInputError()


def normalize_image(data: bytes) -> bytes:
    """Validate actual content and dimensions, decode, strip metadata, preserve PNG detail."""
    from PIL import Image, ImageOps
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_IMAGE_BYTES:
        raise ImageInputError()
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as im:
            fmt = im.format
            w, h = im.size
            if (fmt not in {"JPEG", "PNG"} or not 0 < w <= MAX_IMAGE_SIDE
                    or not 0 < h <= MAX_IMAGE_SIDE or w*h > MAX_IMAGE_PIXELS
                    or getattr(im, "n_frames", 1) != 1):
                raise ImageInputError()
            im.load()
            oriented = ImageOps.exif_transpose(im)
            # Rebuild from pixels, not from the input's info/EXIF dictionaries.
            rgb = oriented.convert("RGB")
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
            clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
            buf = io.BytesIO()
            clean.save(buf, format=fmt, **({"quality": 94} if fmt == "JPEG" else {}))
            output = buf.getvalue()
            if not 0 < len(output) <= MAX_IMAGE_BYTES:
                raise ImageInputError()
            return output
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageInputError() from None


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
    if name in {"ConfigError", "CloudflareConfigError", "NvidiaConfigError", "GeminiConfigError", "GemmaConfigError", "ZaiConfigError", "OpenRouterConfigError", "BotConfigError", "OperationalError", "InterfaceError", "APIConnectionError", "APITimeoutError", "TimeoutError", "ConnectionError", "RateLimitError", "AuthenticationError", "PermissionError"}:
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
                 audit, *, backend="groq", identify=False, backend_choices=None, ticket_service=None):
        self.api = api
        self.users = dict(users)
        self.list_users = list_users
        self.run_request = run_request
        self.audit = audit
        self.backend = backend  # configured default, never changed by a user
        choices = (backend,) if backend_choices is None else tuple(dict.fromkeys(backend_choices))
        if backend not in choices or any(name not in BACKEND_NAMES for name in choices):
            raise BotConfigError("Invalid Telegram backend configuration.")
        self.backend_choices = choices
        self.backend_by_user: dict[int, str] = {}
        self.identify = identify
        # Session preferences only. Never store credentials, ACLs or document content here.
        self.manual_by_user: dict[int, str | None] = {}
        self.tickets = (TicketFlow(ticket_service, api, audit, self.identity, self.main_keyboard)
                        if ticket_service is not None and not identify else None)

    def active_backend(self, uid: int) -> str:
        return self.backend_by_user.get(uid, self.backend)

    def main_keyboard(self, uid: int, *, candidate=False):
        user = self.identity(uid)
        include_ticket = self.tickets is not None and (
            self.tickets.allowed(user) if candidate else self.tickets.available(uid, user))
        return manual_keyboard(self.manual_by_user.get(uid), include_backend=len(self.backend_choices) > 1,
                               include_ticket=include_ticket)

    def clear_ticket(self, uid: int):
        if self.tickets is not None:
            self.tickets.forget(uid)

    def show_backend(self, uid: int):
        self.clear_ticket(uid)
        active = self.active_backend(uid)
        self.api.send(uid, f"Backend actif : {BACKEND_NAMES[active]}.\nChoisissez un backend pour les prochaines questions.\n\n{CLOUD_NOTICE}",
                      reply_markup=backend_keyboard(active, self.backend_choices))

    def select_backend(self, uid: int, backend: str):
        self.clear_ticket(uid)
        if backend not in self.backend_choices:
            self.api.send(uid, "Backend indisponible ou non autorisé par la configuration du bot.",
                          reply_markup=backend_keyboard(self.active_backend(uid), self.backend_choices))
            return
        self.backend_by_user[uid] = backend
        self.show_manual(uid, backend_changed=True)

    def show_manual(self, uid: int, *, help_text=False, backend_changed=False):
        selected = self.manual_by_user.get(uid)
        help_message = HELP
        if self.tickets is not None and self.tickets.allowed(self.identity(uid)):
            help_message = HELP.replace("Création de tickets non disponible.",
                                       "Tickets : après un incident signalé ou une demande explicite et une réponse sourcée complète. /ticket [identifiant], puis confirmation explicite.")
        message = (help_message + "\n\n" if help_text else "") + (
            f"Manuel actif : {MANUAL_NAMES[selected]}.\n"
            f"Backend actif : {BACKEND_NAMES[self.active_backend(uid)]}.\n"
            "Ces choix s'appliquent aux prochaines questions.")
        if (help_text or backend_changed) and self.active_backend(uid) != "ollama":
            message += "\n\n" + CLOUD_NOTICE
        self.api.send(uid, message, reply_markup=self.main_keyboard(uid))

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
        if self.tickets is not None:
            self.tickets.prune()
        has_image = "photo" in msg or "document" in msg
        text = msg.get("caption" if has_image else "text")
        text = text.strip() if isinstance(text, str) else ""
        parts = text.split(maxsplit=1)
        head = parts[0] if parts else ""
        body = parts[1] if len(parts) == 2 else ""
        command = head.lower() if head.startswith("/") else ""
        if not has_image and (command == "/id" or (self.identify and command == "/start")):
            self.api.send(uid, f"Votre identifiant Telegram : {uid}")
            return
        if self.identify:
            return  # bootstrap mode is completely independent of the RAG pipeline
        user = self.identity(uid)
        if user is None:
            # No model calls, identity lookup or manual access for unmapped senders.
            self.manual_by_user.pop(uid, None)
            self.backend_by_user.pop(uid, None)
            self.clear_ticket(uid)
            if command in {"/start", "/help", "/manual", "/backend"} or (not has_image and ticket_control(text)):
                self.api.send(uid, DENIED)
            return
        if has_image and ticket_control(text):
            self.api.send(uid, "Les commandes de ticket doivent être envoyées en texte, sans image.")
            return
        if not has_image and ticket_control(text):
            if self.tickets is None:
                self.api.send(uid, TICKETS_DISABLED)
            else:
                self.tickets.handle(uid, user, text)
            return
        if not has_image and command in {"/start", "/help", "/manual"}:
            self.clear_ticket(uid)
            self.show_manual(uid, help_text=command != "/manual")
            return
        label = button_label(text)
        if not has_image and (command == "/backend" or label == BACKEND_MENU):
            if command == "/backend" and body.strip():
                self.select_backend(uid, body.strip().lower())
            else:
                self.show_backend(uid)
            return
        if not has_image and label == BACK_TO_MANUALS:
            self.clear_ticket(uid)
            self.show_manual(uid)
            return
        if not has_image and label in BACKEND_BUTTONS:
            self.select_backend(uid, BACKEND_BUTTONS[label])
            return
        if not has_image and label in MANUAL_BUTTONS:
            self.clear_ticket(uid)
            self.manual_by_user[uid] = MANUAL_BUTTONS[label]
            self.show_manual(uid)
            return
        if command and command not in MANUALS:
            self.api.send(uid, "Commande inconnue. Utilisez /help.")
            return
        if not has_image and command in MANUALS and not body.strip():
            self.clear_ticket(uid)
            self.manual_by_user[uid] = MANUALS[command]
            self.show_manual(uid)
            return
        # An explicit slash command with a question is a one-request override.
        # Auto (None) still uses the original graph's routing rules and ACLs.
        manual_id = MANUALS[command] if command in MANUALS else self.manual_by_user.get(uid)
        question = body.strip() if command in MANUALS else text
        if has_image and not question:
            question = DEFAULT_IMAGE_QUESTION
        self.clear_ticket(uid)
        menu = {"reply_markup": self.main_keyboard(uid)} if self.tickets is not None else {}
        if not question or len(question) > MAX_QUESTION:
            self.api.send(uid, "Envoyez une question en texte (1 à 3000 caractères).", **menu)
            return
        if not has_image and not command and (reply := social_reply(question)) is not None:
            self.api.send(uid, reply, **menu)
            return
        image = None
        if has_image:
            try:
                file_id = image_file_id(msg)
                image = normalize_image(self.api.download_image(file_id))
            except ImageInputError:
                self.api.send(uid, IMAGE_ERROR, **menu)
                return
            except BotAPIError as exc:
                if exc.code in {401, 409}:
                    raise
                print(f"[Telegram] Image download failed: code={exc.code}", flush=True)
                self.api.send(uid, DOWNLOAD_ERROR, **menu)
                return
            if self.identity(uid) != user:
                self.api.send(uid, DENIED)
                return
        progress = "Analyse de l'image et recherche dans les manuels" if has_image else "Recherche dans les manuels"
        backend = self.active_backend(uid)
        self.api.send(uid, f"{progress} en cours… ({MANUAL_NAMES[manual_id]} · {BACKEND_NAMES[backend]})", **menu)
        try:
            result = self.run_request(question, user, self.audit, backend=backend,
                                      equipment_id=None, image=image, manual_id=manual_id)
            answer = format_answer(result)
            if result["out"]["final"].status == "failed":
                code = failure_code(result["out"])
                print(f"[Telegram] Agent failed: backend={backend}; reason={code}", flush=True)
                self.audit.log_event("telegram_agent_failed", user, reason=code, backend=backend)
        except Exception as exc:
            code = exception_code(exc)
            print(f"[Telegram] Request exception: backend={backend}; reason={code}", flush=True)
            self.audit.log_event("telegram_run_failed", user, error=type(exc).__name__)
            self.api.send(uid, ERROR)
            return
        # Re-read local ACL groups before returning content; never disclose if revoked/changed during execution.
        if self.identity(uid) != user:
            self.api.send(uid, DENIED)
            return
        if self.tickets is not None:
            source = self.tickets.candidate(user, result, question)
            if self.identity(uid) != user:
                self.api.send(uid, DENIED, reply_markup=self.main_keyboard(uid))
                return
            self.api.send(uid, answer, reply_markup=self.main_keyboard(uid, candidate=source is not None))
            self.tickets.remember(uid, user, source)
        else:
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
            # Import the existing application only for real requests (identify mode needs no database/models).
            from MantiClone.agent import app_support
            run_request = app_support.run_request
            from MantiClone.agent.audit import AuditLog
            from MantiClone.agent.login import UserStore
            store = UserStore()
            current = store.list_users()
            if any(not current.get(account) for account in users.values()):
                raise BotConfigError("A mapped MaintiDoc account is missing or has no groups. Check scripts/manage_users.py list.")
            runners = configured_runners(run_request)
            backend = default_backend(runners)
            bot = Bot(api, users, store.list_users, dispatch_request(runners), AuditLog("data/telegram_audit.jsonl"),
                      backend=backend, backend_choices=tuple(runners),
                      ticket_service=app_support if os.environ.get("MAINTIDOC_TELEGRAM_TICKETS") == "1" else None)
            print(f"Telegram backends: {', '.join(runners)} (default: {backend}).", flush=True)
        api.call("getMe")
        print("Telegram bot started (ID discovery only)." if args.identify else "MaintiDoc Telegram bot started (private text and image QA).", flush=True)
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
