"""Document routing for the supported corpus, independent of model output and SQL.

A model/asset named by the operator has precedence over inferred legacy references.
Generic questions target the primary manual; no unrestricted search on a miss.
"""
from dataclasses import dataclass
import re
import unicodedata

PRIMARY = "BROCADEG620"
SECONDARY = "SAN-MAN-001"


def is_uploaded_id(value):
    """Generated IDs only; explicit selection does not grant SQL access."""
    return isinstance(value, str) and re.fullmatch(r"PDF-[A-F0-9]{24}", value) is not None

# Explicit model/document names; bare 'SAN', 'FC', 'zoning' and 'LED' are shared terms.
ALIASES = {
    PRIMARY: re.compile(r"\b(?:brocade[\s_-]*g[\s_-]*620|g[\s_-]*620|brocade|53-1003990-07)\b", re.I),
    SECONDARY: re.compile(r"\b(?:san[\s_-]*lab[\s_-]*2000|san-man-001|san manual|manuel san)\b", re.I),
}
LEGACY_REFERENCE = re.compile(
    r"\b(?:al[\s_-]?\d{2}|inc-(?:104|117|125|130)|diag-fc-01|disc-02|proc-san-01|alarm-tab-01|vol-db)\b", re.I
)
SAN_ASSET = re.compile(r"SAN-[A-Z0-9-]+", re.I)


@dataclass(frozen=True)
class DocumentScope:
    document_ids: tuple[str, ...]
    reason: str
    conflict: bool = False


def named_documents(text: str | None) -> tuple[str, ...]:
    text = unicodedata.normalize("NFKC", str(text or ""))
    return tuple(doc for doc, pattern in ALIASES.items() if pattern.search(text))


def equipment_documents(value: str | None) -> tuple[str, ...]:
    named = named_documents(value)
    if named:
        return named
    return (SECONDARY,) if SAN_ASSET.fullmatch(str(value or "").strip()) else ()


def route_documents(question: str, equipment_id: str | None = None, observations: dict | None = None) -> DocumentScope:
    """Select document scope, never grant access. The SQL ACL is still mandatory.

    Photo observations are unverified: they may suggest a scope when there is no
    operator-specified model, but cannot override it. Explicitly named conflicting
    models require clarification. Only explicitly naming both manuals permits a
    multi-document search.
    """
    named = named_documents(question)
    equipment = equipment_documents(equipment_id)
    if named and equipment and not set(equipment).issubset(named):
        return DocumentScope((), "conflicting question and equipment", True)
    if len(named) > 1:
        return DocumentScope(named, "explicit multi-document question")
    obs = observations or {}
    visible = obs.get("visible_text") or []
    if isinstance(visible, str):
        visible = [visible]
    elif not isinstance(visible, (list, tuple)):
        visible = []
    photo_text = " ".join(str(x) for x in [obs.get("equipment_model"), obs.get("equipment_id"), obs.get("alarm_code"), *visible] if x)
    photo = named_documents(photo_text)
    explicit = named or equipment
    if explicit:
        if photo and not set(photo).issubset(explicit):
            return DocumentScope((), "conflicting photo and operator equipment", True)
        return DocumentScope(explicit, "named manual" if named else "operator equipment")
    if len(photo) > 1:
        return DocumentScope((), "ambiguous photo equipment", True)
    if photo:
        return DocumentScope(photo, "photo model (unverified)")
    if LEGACY_REFERENCE.search(question) or LEGACY_REFERENCE.search(photo_text):
        return DocumentScope((SECONDARY,), "legacy reference")
    return DocumentScope((PRIMARY,), "primary default")


def select_manual(route: DocumentScope, manual_id: str | None) -> DocumentScope:
    """Apply a UI selection without widening the route or bypassing a conflict.

    Auto preserves the existing router. A generic question may be directed to
    either indexed manual. Explicit/inferred conflicting equipment, photo or
    multi-manual requests must be resolved by the operator, not silently mixed.
    The database ACL remains authoritative even for an explicit selection.
    """
    if manual_id is None:
        return route
    if route.conflict:
        return route
    if manual_id not in (PRIMARY, SECONDARY) and not is_uploaded_id(manual_id):
        return DocumentScope((), "unknown selected manual", True)
    if route.reason != "primary default" and route.document_ids != (manual_id,):
        return DocumentScope((), "conflicting selected manual", True)
    return DocumentScope((manual_id,), "operator-selected manual")
