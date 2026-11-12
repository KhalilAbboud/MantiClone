"""Audit log: one JSON line per event. Metadata only (ids, hashes, counts, statuses): never the question, the answer,
ticket text or a token. Writing is best-effort: an audit failure must not break a request."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from MantiClone.mcp_server.auth import content_hash

log = logging.getLogger(__name__)
_LOCK = threading.Lock()
_TOKEN = re.compile(r"[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}")  # shape of our signed tokens
_SENSITIVE_KEYS = ("token", "secret", "password", "authorization", "api_key")


def _secret_values() -> list[str]:
    vals = [os.environ.get("MCP_SECRET", "")]
    try:
        vals.append(urlparse(os.environ.get("DATABASE_URL", "")).password or "")
    except ValueError:
        pass
    return [v for v in vals if len(v) >= 8]


def scrub(v, secrets: list[str] | None = None):
    """Last line of defence: sensitive keys are dropped, token-shaped or secret-bearing strings are redacted."""
    secrets = _secret_values() if secrets is None else secrets
    if isinstance(v, str):
        return "[redacted]" if _TOKEN.search(v) or any(s in v for s in secrets) else v
    if isinstance(v, dict):
        return {k: scrub(x, secrets) for k, x in v.items() if not any(w in str(k).lower() for w in _SENSITIVE_KEYS)}
    if isinstance(v, (list, tuple)):
        return [scrub(x, secrets) for x in v]
    return v


def ticket_fields(proposal) -> dict:
    """Identifies a proposed ticket without storing its text."""
    return {"equipment_id": proposal.equipment_id,
            "content_sha256": content_hash(proposal.equipment_id, proposal.title, proposal.description)[:16]}


class AuditLog:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.environ.get("AUDIT_LOG", "data/audit.jsonl"))

    def _write(self, record: dict) -> None:
        try:
            line = json.dumps(scrub(record), ensure_ascii=False, sort_keys=True)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with _LOCK, self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:  # never break the request because the log is unavailable
            log.warning("audit log write failed", exc_info=True)

    def log_event(self, event: str, user: dict, **fields) -> None:
        self._write({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "event": event,
                     "user_id": user.get("id"), "groups": sorted(user.get("groups") or []), **fields})

    def log_request(self, out: dict, user: dict, question: str, elapsed: float, **meta) -> str:
        """One record per question. Returns the request id that later events (ticket approval) refer to."""
        rid = uuid.uuid4().hex[:12]
        final = out["final"]
        mcp_error = (out.get("mcp_error") or "").split(":")[0] or None  # exception type only, never its message
        self.log_event(
            "request", user, request_id=rid, status=final.status, trace=out.get("trace", []),
            llm_calls=out.get("llm_calls"), mcp_calls=out.get("mcp_calls", 0), equipment_id=out.get("equipment_id"),
            evidence=[[e.document_id, e.revision, e.element_id] for e in out.get("evidence", [])],
            citations=[[c.document_id, c.page, c.element_id] for c in final.citations],
            tickets_seen=[t.get("ticket_id") for t in out.get("tickets") or []],
            guard_notes=out.get("guard_notes", []), mcp_error=mcp_error,
            question_sha256=hashlib.sha256(question.encode()).hexdigest()[:16], question_chars=len(question),
            elapsed_s=round(elapsed, 1), **meta)
        return rid
