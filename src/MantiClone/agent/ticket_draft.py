"""Human-reviewed ticket content, not a second LLM generation.

Recognize explicit reports and conservative French/English descriptions of
observed faults. Other questions are documentary consultations. The already-delivered
cited answer is optional context, never a diagnosis or an instruction to MCP.
"""
from __future__ import annotations

import os
import re
import unicodedata
from urllib.parse import urlparse

from MantiClone.generation.schema import ProposedTicket
from MantiClone.retrieval.scope import PRIMARY, equipment_documents

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}")
_CODE = re.compile(r"\bal[\s_-]?(\d{2})\b", re.IGNORECASE)
_INCIDENT = re.compile(r"^\s*(?:incident|sympt[oô]me(?:\s+constat[ée])?|symptom|reported\s+symptom)\s*:\s*([^\r\n]+)", re.I)
_UNSAFE = re.compile(
    r"(?:https?://|www\.|<[^>]*>|\b(?:password|mot de passe|api[_ -]?key|authorization|token|secret)\s*[:=]|"
    r"\b(?:gsk_|sk-|AIza|nvapi-)[A-Za-z0-9_-]{12,}|\b[0-9]{5,}:[A-Za-z0-9_-]{20,}|"
    r"\b[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}(?:\.[A-Za-z0-9_-]+)?)", re.I)


def _ids(values, limit: int) -> list[str]:
    out: list[str] = []
    for v in values:
        v = str(v or "")
        if _ID.fullmatch(v) and v not in out:
            out.append(v)
    return out[:limit]


def _secret_values():
    # Check configured credentials, without logging them or sending them to a model.
    for key, value in os.environ.items():
        if len(value) >= 8 and (key.endswith(("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD")) or key in {"DATABASE_URL", "MCP_SECRET"}):
            yield value
    try:
        password = urlparse(os.environ.get("DATABASE_URL", "")).password
        if password and len(password) >= 8:
            yield password
    except ValueError:
        pass


def safe_ticket_text(value, *, max_input=20000) -> str:
    """Fail closed for obvious unsafe text. This is not a complete DLP filter."""
    if not isinstance(value, str) or not value.strip() or len(value) > max_input:
        return ""
    probe = unicodedata.normalize("NFKC", value)
    if any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} and c not in "\n\t\r" for c in probe):
        return ""
    if _UNSAFE.search(probe) or any(secret in value or secret in probe for secret in _secret_values()):
        return ""
    from MantiClone.agent.guard import looks_injected
    if looks_injected(value) or looks_injected(probe):
        return ""
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


# Work on accent-insensitive text for classification, but keep the operator's
# original wording in the reviewed description. These rules deliberately abstain
# on ambiguous, hypothetical or merely documentary requests.
def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower())
                   if not unicodedata.combining(c)).replace("’", "'")


_HYPOTHETICAL = re.compile(
    r"\b(?:if|suppose|imagine|hypothetically|hypothetical|simulation|simulated|"
    r"si|supposons|imaginons|hypothetiquement|hypothetique|fictif|fictive|"
    r"example|exemple|scenario|would|might|could be|pourrait|serait)\b")
_QUESTION_START = re.compile(
    r"^\s*(?:what|which|why|how|when|where|is|are|does|do|can|could|should|"
    r"explain|describe|compare|define|show me|identify|"
    r"quel(?:le|les|s)?|que|quoi|pourquoi|comment|combien|quand|ou|est-ce|"
    r"peux-tu|pouvez-vous|explique|decris|compare|identifie)\b")
_FOLLOWUP = re.compile(
    r"(?:\s*[,;.!?]\s*|\s+)"
    r"(?:and\s+|et\s+)?(?:what\s+(?:should|can|do|does|is)|how\s+(?:can|do|should|to)|"
    r"which\s+(?:checks?|steps?)|que\s+(?:(?:je|nous|on)\s+)?"
    r"(?:dois|doit|devrais|devrait|devons|devrions|peux|peut|pouvons|faire|verifier|faut)|"
    r"qu'est-ce\s+que|comment\s+(?:faire|verifier|diagnostiquer|resoudre)|"
    r"quoi\s+faire|quelles?\s+verifications?)\b")
_FIRST_PERSON = re.compile(
    r"^(?:i\s+(?:see|noticed?|am seeing|have|am experiencing|am getting|observed?|detected?|found)|"
    r"we\s+(?:see|noticed?|have|are experiencing|observed?|detected?)|"
    r"je\s+(?:vois|constate|remarque|observe|detecte|recois|rencontre|subis|ne\s+peux\s+plus)|"
    r"j'ai|nous\s+(?:voyons|constatons|observons|avons|rencontrons))\b")
_ASSET_SUBJECT = re.compile(
    r"^(?:my|our|mon|ma|mes|notre|nos|the|le|la|les|l'|this|ce|cet|cette)\s*"
    r"(?:[\w-]+\s+){0,3}(?:switch|controller|controleur|commutateur|san|brocade|g620|"
    r"server|serveur|port|disk|disque|fan|ventilateur|power supply|alimentation|led|voyant|volume|lun)\b"
    r"|^(?:san-[a-z0-9-]+|brocade(?:\s+g620)?|g620-[a-z0-9-]+|sw-[a-z0-9-]+)\b")
# A symptom must be mentioned; owning a device or asking about its specs is
# not an incident. An explicit reported-symptom prefix is the manual fallback.
_SYMPTOM = re.compile(
    r"\b(?:al[\s_-]?\d{2}|alarm(?:e|s)?|fault(?:y|s)?|failure|failed|failing|"
    r"error(?:s)?|erreur(?:s)?|panne|defaut|defaillant\w*|defectueu\w*|"
    r"degrad\w*|unavailable|indisponible|offline|hors ligne|overheat\w*|surchauff\w*|"
    r"orange|amber|red|rouge|blinking|flashing|clignot\w*|"
    r"lost|loss of|perte|perdu\w*|disconnect\w*|deconnect\w*|"
    r"not working|not responding|no longer|stopped|down|ne\s+\w+\s+plus|"
    r"doesn't work|does not work|doesn't respond|does not respond|"
    r"ne\s+fonctionne\s+pas|ne\s+repond\s+pas)\b")
# For non-first-person assertions, require an actual state predicate, not a
# mention such as "the power supply requirements" or "my switch alarm codes".
_STATE = re.compile(
    r"\b(?:has|have|is|are|shows?|displays?|reports?|indicates?|"
    r"stopped|failed|flashes|blinks|lost|doesn't|does not|"
    r"a|est|sont|affiche\w*|signale\w*|indique\w*|clignote\w*|"
    r"ne\s+\w+|vient de|reste|fonctionne)\b")
_NEGATED = re.compile(
    r"\b(?:no\s+(?:active\s+)?(?:alarms?|faults?|errors?|issues?|problems?|failures?|warnings?)|"
    r"(?:aucun|aucune|pas d'|pas de)\s*(?:alarmes?|defauts?|erreurs?|pannes?|problemes?|incidents?)|"
    r"not\s+(?:faulty|failing|degraded|orange|red|amber)|"
    r"n'est\s+pas\s+(?:defectueux|orange|rouge)|"
    r"no\s+issue|working normally|fonctionne normalement)\b")
# References to manuals, figures and questions are not observations of an
# installed asset. Favor a missed suggestion over inventing an incident.
_DOCUMENTARY = re.compile(
    r"\b(?:a question|une question|questions about|question sur|question a propos|"
    r"want to know|would like to know|veux savoir|voudrais savoir|"
    r"according to|d'apres|selon le|selon la|"
    r"manuals?|manuels?|diagramme?s?|figures?|schemas?|documentation|datasheets?)\b")
_COLOR_ONLY = re.compile(r"\b(?:orange|amber|red|rouge)\b")
_DEVICE_WORD = re.compile(r"\b(?:leds?|voyants?|switch|commutateur|san|controleur|controller|port|disk|disque|fan|ventilateur|power supply|alimentation|brocade)\b")
_NO_TICKET = re.compile(r"\b(?:do not|don't|never|no need to|without)\s+(?:(?:create|open|prepare|file)\s+)?(?:a\s+)?(?:maintenance\s+)?ticket\b"
                        r"|\b(?:ne (?:cree|prepare|ouvre) pas|pas de|sans)\s+(?:un\s+)?ticket\b")
_EXPLICIT_TICKET = re.compile(
    r"^(?:please\s+)?(?:create|prepare|open|draft|file|log)\s+(?:a\s+|the\s+)?(?:maintenance\s+)?ticket\b"
    r"|^(?:can|could|would)\s+you\s+(?:please\s+)?(?:create|prepare|open|draft|file)\s+(?:a\s+)?(?:maintenance\s+)?ticket\b"
    r"|^(?:i\s+(?:want|need)\s+(?:to\s+(?:create|open|file)\s+)?(?:a\s+)?(?:maintenance\s+)?ticket)\b"
    r"|^(?:s'il te plait\s*,?\s*|s'il vous plait\s*,?\s*)?(?:cre(?:e|er|ez)|prepare(?:r|z)?|ouvre|ouvrir|ouvrez)\s+(?:un\s+|le\s+)?ticket\b"
    r"|^(?:peux-tu|pouvez-vous)\s+(?:creer|preparer|ouvrir)\s+(?:un\s+)?ticket\b"
    r"|^je\s+(?:veux|souhaite|voudrais)\s+(?:creer|preparer|ouvrir)\s+(?:un\s+)?ticket\b")


def _observation_clause(text: str) -> str:
    """Remove trailing diagnostic questions without altering the report itself."""
    line = text.splitlines()[0].strip() if text else ""
    # Apply matching to an accent-stripped copy, then cut at the equivalent
    # token boundary in the original. Common French accents preserve length.
    folded = _fold(line)
    if len(folded) == len(line):
        match = _FOLLOWUP.search(folded)
        if match:
            line = line[:match.start()]
    return line.strip(" ,;\t")


def incident_report(question: str) -> str:
    """Return a reported observation, never an inferred equipment condition."""
    safe = safe_ticket_text(question)
    if not safe:
        return ""
    explicit = _INCIDENT.match(safe)
    clause = _observation_clause(explicit.group(1) if explicit else safe)
    folded = _fold(clause)
    if (not clause or clause.endswith("?") or _QUESTION_START.match(folded)
            or _HYPOTHETICAL.search(folded) or _NEGATED.search(folded)
            or _DOCUMENTARY.search(folded)):
        return ""
    if explicit:
        return clause
    if not _SYMPTOM.search(folded):
        return ""
    if not _SYMPTOM.search(_COLOR_ONLY.sub(" ", folded)) and not _DEVICE_WORD.search(folded):
        return ""
    if _FIRST_PERSON.match(folded) or (_ASSET_SUBJECT.match(folded) and _STATE.search(folded)):
        return clause
    return ""


def ticket_declined(question: str) -> bool:
    """Retain the existing explicit refusal guard even with a semantic intent."""
    text = _fold(safe_ticket_text(question))
    return not text or bool(_NO_TICKET.search(text))


def ticket_intent(question: str) -> str | None:
    """A ticket affordance is for an operator report or an explicit request.

    This is a conservative local heuristic, not a model judgment. The caller
    still has to enforce account groups, a complete cited answer, one manual,
    an operator-identified asset and exact-content human approval.
    """
    text = _fold(safe_ticket_text(question))
    if not text or _NO_TICKET.search(text):
        return None
    if incident_report(question):
        return "incident"
    request = _EXPLICIT_TICKET.match(text)
    if request and not _HYPOTHETICAL.search(text[request.end():]):
        return "requested"
    return None


def _incident_title(report: str, san: bool) -> str:
    # Only codes and controller identifiers actually present in the operator's
    # report may be used in the title, never inferred from OCR or model prose.
    if san:
        codes = sorted({f"AL-{n}" for n in _CODE.findall(report)})
        if codes:
            folded = _fold(report)
            controllers = re.findall(r"\b(?:controleur|controller)\s+([ab])\b", folded)
            subject = ", ".join(codes[:4])
            if controllers:
                subject += " · Contrôleur " + "/".join(sorted(set(c.upper() for c in controllers)))
            if re.search(r"\b(?:orange|amber)\b", folded):
                subject += " · Orange"
            return subject
    # Preserve a short symptom clause, not the entire diagnostic question.
    label = " ".join(report.split())
    folded = _fold(label)
    match = _FIRST_PERSON.match(folded)
    if match and len(folded) == len(label):
        rest = label[match.end():].strip(" :,-")
        if rest:
            label = rest
    return label[:1].upper() + label[1:]


def _short_label(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    head = text[:limit - 1]
    if " " in head:
        head = head.rsplit(" ", 1)[0]
    return head.rstrip(" ,;:") + "…"


def _excerpt(text: str, limit: int) -> str:
    """Never cut a long technical answer mid-sentence or mid-number."""
    if len(text) <= limit:
        return text
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", text) if m.end() <= limit - 2]
    return text[:ends[-1]].strip() + " …" if ends else ""


def ticket_answer_context(result: dict) -> str:
    """Bounded copy of a completed cited answer, with its explicit limitations.

    Telegram may carry only this already-filtered text in its short-lived snapshot.
    Do not read or trust final.proposed_ticket or use intermediate/rejected drafts.
    """
    out = result.get("out") or {}
    final = out.get("final")
    if getattr(final, "status", None) != "answered" or not getattr(final, "citations", None):
        return ""
    # A source snapshot holds the previously filtered context, not the original answer.
    if "ticket_context" in out:
        value = safe_ticket_text(out["ticket_context"])
        return value if len(value) <= 900 else ""
    answer = safe_ticket_text(getattr(final, "answer", None))
    if not answer:
        return ""
    limits = getattr(final, "uncertainties", None) or []
    if not isinstance(limits, (list, tuple)) or len(limits) > 12:
        return ""
    parts = [safe_ticket_text(v) for v in limits]
    if any(not p for p in parts):
        return ""
    suffix = "\nLimites de la réponse : " + " ; ".join(parts) if parts else ""
    budget = 900 - len(suffix)
    if budget < 120:
        return ""
    excerpt = _excerpt(answer, budget)
    return excerpt + suffix if excerpt else ""


def build_ticket_draft(equipment_id: str, *, question: str = "", alarm_code: str | None = None,
                       citations=(), ticket_ids=(), documentary_context: str = "") -> ProposedTicket:
    """Describe reported observations separately from documentary context.
    A code in a question/photo does not prove a fault.
    """
    # Validate the equipment with the same schema used for MCP approvals first.
    equipment_id = ProposedTicket(equipment_id=equipment_id, title="Validation", description="Validation").equipment_id
    safe_question = safe_ticket_text(question)
    report = incident_report(safe_question)
    # Never import SAN alarm semantics into a Brocade ticket from OCR or the model.
    # Operator prose is retained verbatim when safe; code references are only tagged for SAN.
    san = equipment_documents(equipment_id) != (PRIMARY,)
    codes = sorted({f"AL-{n}" for n in _CODE.findall(safe_question + " " + (safe_ticket_text(alarm_code) or ""))}) if san else []
    docs = _ids((getattr(c, "document_id", None) for c in citations), 3)
    refs = []
    for c in citations:
        doc, el, page = getattr(c, "document_id", None), getattr(c, "element_id", None), getattr(c, "page", None)
        if doc not in docs or not isinstance(el, str) or not _ID.fullmatch(el):
            continue
        page_label = f" p. {page}" if type(page) is int and 1 <= page <= 100000 else ""
        ref = f"{doc}{page_label} ({el})"
        if ref not in refs:
            refs.append(ref)
        if len(refs) == 8:
            break
    related = _ids(ticket_ids, 6)
    if report:
        prefix, subject = "Incident — ", _incident_title(report, san)
        lines = [f"Équipement : {equipment_id}", "Symptôme signalé par le technicien : " + _short_label(report, 400)]
        if safe_question and safe_question != report:
            lines.append("Demande associée : " + _short_label(safe_question, 300))
    else:
        prefix = "Consultation — "
        subject = safe_question or (", ".join(codes) if codes else equipment_id)
        lines = [f"Équipement : {equipment_id}", "Demande documentaire : " + _short_label(subject, 400),
                 "Aucun incident constaté n'a été déclaré dans cette demande."]
    if codes and not report:
        lines.append("Codes évoqués (non confirmés comme alarmes actives) : " + ", ".join(codes[:4]) + ".")
    title = prefix + _short_label(subject, min(85, 120 - len(prefix)) if report else 120 - len(prefix))
    if refs:
        lines.append("Preuves documentaires : " + "; ".join(refs) + ".")
    if related:
        lines.append("Historique de l'équipement consulté : " + ", ".join(related) + ".")
    # Keep references and operator report first. If context is too long, omit it
    # rather than truncate away limitations or create a misleading partial claim.
    body = "\n".join(lines)
    context = safe_ticket_text(documentary_context) if safe_question else ""
    if context and len(context) <= 900:
        add = "\nContexte documentaire (à confirmer sur l'actif, pas un diagnostic constaté) :\n" + context
        if len(body) + len(add) <= 2000:
            body += add
    return ProposedTicket(equipment_id=equipment_id, title=title, description=body)
