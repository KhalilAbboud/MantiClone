"""Asset identifiers accepted by the application, distinct from manual/model names.
The MCP service can store additional assets, but the RAG only proposes tickets for
supported, explicitly identified assets. Keep the service's 40-character bound.
"""
import re

ASSET_PATTERN = r"(?:SAN|SW|BAIE|BROCADE-G620|G620)-[A-Z0-9][A-Z0-9-]*"
ASSET_RE = re.compile(ASSET_PATTERN, re.I)
ASSET_IN_TEXT = re.compile(r"(?<![\w-])" + ASSET_PATTERN + r"(?![\w-])", re.I)
BROCADE_EXAMPLE = "BROCADE-G620-01"
_MANUAL_IDS = {"SAN-MAN-001", "BROCADEG620"}


def asset_id(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    key = value.strip().upper()
    if len(key) > 40 or key in _MANUAL_IDS or not ASSET_RE.fullmatch(key):
        return None
    return key


def resolve_asset(question: str, explicit: str | None = None) -> str | None:
    """Only operator-provided identifiers bind a ticket/history request.
    A model name or unverified photo is not a unique physical asset. Conflicting
    asset names (even of the same family) must not pick an arbitrary target.
    """
    mentioned = {key for m in ASSET_IN_TEXT.finditer(question) if (key := asset_id(m.group()))}
    if explicit:
        key = asset_id(explicit)
        return key if key and mentioned.issubset({key}) else None
    return next(iter(mentioned)) if len(mentioned) == 1 else None
