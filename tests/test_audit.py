"""Audit log: metadata only, secrets never written, a broken log never breaks a request. Plus repo secret hygiene."""
import json
import re
from pathlib import Path

import pytest

from MantiClone.agent.audit import AuditLog, scrub, ticket_fields
from MantiClone.evaluation.injection import legit
from MantiClone.generation.schema import AnswerOut, Citation, ProposedTicket

ROOT = Path(__file__).resolve().parents[1]
USER = {"id": "tech-1", "groups": ["maintenance"]}
SECRET_Q = "question-secrète-ZETA"
SECRET_A = "réponse-secrète-OMEGA"


def _out():
    final = AnswerOut(status="answered", answer=SECRET_A, uncertainties=[SECRET_A],
                      citations=[Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")])
    return {"final": final, "trace": ["authz", "gate"], "llm_calls": 1, "mcp_calls": 1, "equipment_id": "SAN-LAB-2000",
            "evidence": [legit()], "tickets": [{"ticket_id": "INC-104", "title": SECRET_A}],
            "guard_notes": ["source ignorée (instructions détectées) : D E"], "mcp_error": "OSError: secret detail"}


def test_request_record_is_metadata_only(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    rid = log.log_request(_out(), USER, SECRET_Q, 3.14, prompt="v2", model="m")
    raw = (tmp_path / "a.jsonl").read_text(encoding="utf-8")
    rec = json.loads(raw)
    assert rec["request_id"] == rid and rec["event"] == "request" and rec["status"] == "answered"
    assert rec["user_id"] == "tech-1" and rec["groups"] == ["maintenance"] and rec["mcp_calls"] == 1
    assert rec["evidence"] == [["SAN-MAN-001", "1.1", "AL-01"]] and rec["citations"] == [["SAN-MAN-001", 5, "AL-01"]]
    assert rec["tickets_seen"] == ["INC-104"] and rec["mcp_error"] == "OSError" and rec["prompt"] == "v2"
    assert SECRET_Q not in raw and SECRET_A not in raw and "secret detail" not in raw


def test_ticket_events_identify_without_storing_text(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    p = ProposedTicket(equipment_id="SAN-LAB-2000", title=SECRET_A, description=SECRET_Q)
    log.log_event("ticket_approved", USER, request_id="r1", **ticket_fields(p))
    raw = (tmp_path / "a.jsonl").read_text(encoding="utf-8")
    assert SECRET_A not in raw and SECRET_Q not in raw and "content_sha256" in raw


def test_scrub_drops_sensitive_keys_and_redacts_secrets(monkeypatch):
    monkeypatch.setenv("MCP_SECRET", "s3cret-value-0123456789")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:dbpassw0rd!@localhost:5432/x")
    token = "a" * 24 + "." + "b" * 24
    out = scrub({"auth_token": "x", "note": f"bearer {token}", "e": "boom s3cret-value-0123456789",
                 "d": "conn dbpassw0rd! failed", "ok": ["AL-01", {"password": "p", "n": 3}]})
    assert out == {"note": "[redacted]", "e": "[redacted]", "d": "[redacted]", "ok": ["AL-01", {"n": 3}]}


def test_a_broken_log_does_not_break_the_request(tmp_path):
    (tmp_path / "file").write_text("x")
    log = AuditLog(tmp_path / "file" / "a.jsonl")  # parent is a file: every write fails
    log.log_event("request", USER)  # must not raise
    assert isinstance(log.log_request(_out(), USER, "q", 1.0), str)


def test_repo_secret_hygiene():
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else None
    if gi is None:
        pytest.skip("no .gitignore here")
    lines = [ln.strip() for ln in gi.splitlines()]
    assert any(ln.startswith(".env") for ln in lines), ".env must be git-ignored"
    assert any(ln.startswith("data") for ln in lines), "data/ (audit log, corpus) must be git-ignored"
    prompts = list((ROOT / "prompts").glob("*.yaml"))
    for p in prompts:
        text = p.read_text(encoding="utf-8")
        assert "MCP_SECRET" not in text and not re.search(r"[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}", text), p.name
