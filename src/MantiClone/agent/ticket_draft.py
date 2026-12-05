"""A ticket draft built by code from facts (alarm code, cited elements, related tickets), never from the model's prose.
Whatever the model writes (or a poisoned source makes it write) cannot reach the text a person is asked to approve."""
import re

from MantiClone.generation.schema import ProposedTicket
from MantiClone.retrieval.scope import PRIMARY, equipment_documents

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}")  # element, document and ticket ids only
_CODE = re.compile(r"\bal[\s_-]?(\d{2})\b", re.IGNORECASE)


def _ids(values, limit: int) -> list[str]:
    out: list[str] = []
    for v in values:
        v = str(v or "")
        if _ID.fullmatch(v) and v not in out:
            out.append(v)
    return out[:limit]


def build_ticket_draft(equipment_id: str, *, question: str = "", alarm_code: str | None = None,
                       citations=(), ticket_ids=()) -> ProposedTicket:
    """Raises pydantic.ValidationError when equipment_id is not a valid equipment id."""
    codes = sorted({f"AL-{n}" for n in _CODE.findall(f"{question} {alarm_code or ''}")})
    if equipment_documents(equipment_id) == (PRIMARY,):
        codes = []  # SAN AL-series alarm semantics do not belong to a Brocade asset
    docs = _ids((c.document_id for c in citations), 3)
    elements = _ids((c.element_id for c in citations), 8)
    related = _ids(ticket_ids, 6)
    if codes:
        title, first = f"Alerte {', '.join(codes)} sur {equipment_id}", f"Alerte {', '.join(codes)} signalée sur {equipment_id}."
    else:
        title = first = f"Demande de maintenance sur {equipment_id}"
    lines = [first]
    if elements:
        lines.append(f"Preuves documentaires ({', '.join(docs)}) : {', '.join(elements)}.")
    if related:
        lines.append(f"Historique de l'équipement consulté : {', '.join(related)}.")
    lines.append("Statut : brouillon, approbation humaine requise.")
    return ProposedTicket(equipment_id=equipment_id, title=title, description="\n".join(lines))
