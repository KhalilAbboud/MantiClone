"""Human-reviewed ticket content, not a second LLM generation.

An explicit Incident:/Symptome: prefix is an operator report. Other questions
are documentary consultations, not evidence of a fault. The already-delivered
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
    """Only an explicit report is called an incident; a code in a question/photo
    does not prove a fault. Do not add 'draft' status to persisted content.
    """
    # Validate the equipment with the same schema used for MCP approvals first.
    equipment_id = ProposedTicket(equipment_id=equipment_id, title="Validation", description="Validation").equipment_id
    safe_question = safe_ticket_text(question)
    report_match = _INCIDENT.match(safe_question)
    report = report_match.group(1).strip() if report_match else ""
    # A question masquerading as a report is not a declaration of an observed symptom.
    if report.endswith("?"):
        report = ""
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
        prefix, subject = "Incident — ", report
        lines = [f"Équipement : {equipment_id}", "Symptôme signalé par le technicien : " + _short_label(report, 400)]
        if safe_question and safe_question != report_match.group(0).strip():
            lines.append("Demande associée : " + _short_label(safe_question, 300))
    else:
        prefix = "Consultation — "
        subject = safe_question or (", ".join(codes) if codes else equipment_id)
        lines = [f"Équipement : {equipment_id}", "Demande documentaire : " + _short_label(subject, 400),
                 "Aucun incident constaté n'a été déclaré dans cette demande."]
    if codes and not report:
        lines.append("Codes évoqués (non confirmés comme alarmes actives) : " + ", ".join(codes[:4]) + ".")
    title = prefix + _short_label(subject, 120 - len(prefix))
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
