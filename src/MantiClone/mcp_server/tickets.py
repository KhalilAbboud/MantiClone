"""Ticket-service logic (testable without MCP). Every function authorizes the caller itself, on every call."""
from __future__ import annotations

import re
import unicodedata

import psycopg

from .auth import AuthError, content_hash, verify

READ_GROUPS = {"maintenance"}
CREATE_GROUPS = {"maintenance"}
EQUIPMENT_ID = re.compile(r"[A-Z0-9][A-Z0-9-]{2,39}")  # used with fullmatch: `$` would accept a trailing newline
MAX_TITLE, MAX_DESCRIPTION = 120, 2000
COLS = "ticket_id, equipment_id, asset, title, description, status, opened_on, created_by"


class PermissionDenied(Exception):
    pass


def _ticket(row) -> dict:
    keys = ["ticket_id", "equipment_id", "asset", "title", "description", "status", "opened_on", "created_by"]
    d = dict(zip(keys, row))
    d["opened_on"] = d["opened_on"].isoformat()
    return d


def authorize(auth_token: str, allowed: set[str], secret: bytes, now: float | None = None) -> dict:
    caller = verify(auth_token, "auth", secret, now)
    if not set(caller["groups"]) & allowed:
        raise PermissionDenied(f"user {caller['user']!r} has no group allowed for this tool")
    return caller


def _check_text(title: str, description: str) -> None:
    bad = lambda s, ok: any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} and c not in ok for c in s)
    if bad(title or "", "") or bad(description or "", "\n\t"):
        raise ValueError("control characters are not allowed in a ticket")


def _check_equipment(equipment_id: str) -> None:
    if not EQUIPMENT_ID.fullmatch(equipment_id or ""):
        raise ValueError("invalid equipment_id")


def get_equipment_history(conn: psycopg.Connection, secret: bytes, auth_token: str, equipment_id: str,
                          now: float | None = None) -> list[dict]:
    authorize(auth_token, READ_GROUPS, secret, now)
    _check_equipment(equipment_id)
    return [_ticket(r) for r in conn.execute(
        f"SELECT {COLS} FROM maint_tickets WHERE equipment_id=%s ORDER BY opened_on DESC, ticket_id DESC",
        (equipment_id,)).fetchall()]


def list_tickets(conn: psycopg.Connection, secret: bytes, auth_token: str,
                 now: float | None = None) -> list[dict]:
    """Read-only dashboard listing. Same authorization as equipment history.

    Not exposed to the model as a new MCP tool. Never returns approval nonces
    or hashes. No status or equipment restriction: show all persisted tickets.
    """
    authorize(auth_token, READ_GROUPS, secret, now)
    return [_ticket(r) for r in conn.execute(
        f"SELECT {COLS} FROM maint_tickets ORDER BY opened_on DESC, ticket_id DESC"
    ).fetchall()]


def get_open_tickets(conn: psycopg.Connection, secret: bytes, auth_token: str, equipment_id: str,
                     now: float | None = None) -> list[dict]:
    authorize(auth_token, READ_GROUPS, secret, now)
    _check_equipment(equipment_id)
    return [_ticket(r) for r in conn.execute(
        f"SELECT {COLS} FROM maint_tickets WHERE equipment_id=%s AND status IN ('open','monitoring') "
        "ORDER BY opened_on DESC, ticket_id DESC", (equipment_id,)).fetchall()]


def create_ticket(conn: psycopg.Connection, secret: bytes, auth_token: str, equipment_id: str, title: str,
                  description: str, approval_token: str, now: float | None = None) -> dict:
    caller = authorize(auth_token, CREATE_GROUPS, secret, now)
    _check_equipment(equipment_id)
    if not (1 <= len((title or "").strip()) <= MAX_TITLE) or not (1 <= len((description or "").strip()) <= MAX_DESCRIPTION):
        raise ValueError(f"title must be 1-{MAX_TITLE} characters and description 1-{MAX_DESCRIPTION}")
    _check_text(title, description)
    approval = verify(approval_token, "approval", secret, now)
    if approval["user"] != caller["user"]:
        raise AuthError("this approval was granted to another user")
    digest = content_hash(equipment_id, title, description)
    if approval["content"] != digest:
        raise AuthError("the ticket differs from what was approved: ask for a new approval")
    row = conn.execute(  # one approval (nonce) creates at most one ticket, even under concurrent calls
        "INSERT INTO maint_tickets (ticket_id, equipment_id, title, description, status, opened_on, created_by, "
        "idempotency_key, content_hash) VALUES ('INC-' || nextval('ticket_seq'), %s, %s, %s, 'open', CURRENT_DATE, %s, %s, %s) "
        f"ON CONFLICT (idempotency_key) DO NOTHING RETURNING {COLS}",
        (equipment_id, title, description, caller["user"], approval["nonce"], digest)).fetchone()
    if row:
        return {**_ticket(row), "duplicate": False}
    existing = conn.execute(f"SELECT {COLS} FROM maint_tickets WHERE idempotency_key=%s", (approval["nonce"],)).fetchone()
    return {**_ticket(existing), "duplicate": True}
