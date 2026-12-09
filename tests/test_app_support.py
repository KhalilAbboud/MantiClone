import threading

import pytest

from MantiClone.agent import app_support as s
from MantiClone.agent.audit import AuditLog
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.generation.schema import ProposedTicket

USER = {"id": "tech1", "groups": ["maintenance", "reseau"]}
CIT = Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")


def result(status="answered", eq="SAN-LAB-2000", tickets=None, obs=None, question="Que signifie AL-01 ?"):
    final = AnswerOut(status=status, answer="a", citations=[CIT] if status == "answered" else [],
                      clarification_question="q?" if status == "needs_clarification" else None)
    return {"out": {"final": final, "equipment_id": eq, "tickets": tickets, "observations": obs}, "question": question,
            "request_id": "r1"}


def test_job_runs_in_the_background_and_keeps_the_error_type():
    gate = threading.Event()
    job = s.Job(lambda: gate.wait(2) and "done")
    assert not job.done
    gate.set()
    for _ in range(100):
        if job.done:
            break
        threading.Event().wait(0.02)
    assert job.done and job.result == "done" and job.error is None

    def boom():
        raise OSError("host=10.0.0.5")

    bad = s.Job(boom)
    for _ in range(100):
        if bad.done:
            break
        threading.Event().wait(0.02)
    assert isinstance(bad.error, OSError) and bad.result is None


# ---- draft_for -------------------------------------------------------------------------------------------------
def test_draft_only_for_an_answered_request_on_a_known_equipment():
    d = s.draft_for(result(tickets=[{"ticket_id": "INC-104"}], obs={"alarm_code": "AL-01"}))
    assert d.title == "Consultation — Que signifie AL-01 ?" and "INC-104" in d.description and "AL-01" in d.description
    for status in ("escalate", "needs_clarification", "insufficient_evidence", "refused"):
        assert s.draft_for(result(status=status)) is None
    assert s.draft_for(result(eq=None)) is None
    assert s.draft_for(result(eq="not valid!")) is None


# ---- fetch_element: the ACL applies on open --------------------------------------------------------------------
class Conn:
    def __init__(self, row):
        self.row, self.calls = row, []

    def execute(self, sql, params):
        self.calls.append((" ".join(sql.split()), params))
        return type("R", (), {"fetchone": lambda _: self.row})()


def test_fetch_element_filters_by_the_users_groups():
    conn = Conn((5, "figure", "cap", "data/f.png", "desc"))
    el = s.fetch_element(conn, ["maintenance"], "SAN-MAN-001", "FIG-02")
    sql, params = conn.calls[0]
    assert "acl_groups && %s::text[]" in sql and params == ("SAN-MAN-001", "FIG-02", ["maintenance"])
    assert el == {"page": 5, "modality": "figure", "text": "cap", "image_path": "data/f.png", "description": "desc"}
    assert s.fetch_element(Conn(None), ["x"], "D", "E") is None


# ---- approval --------------------------------------------------------------------------------------------------
def draft():
    return ProposedTicket(equipment_id="SAN-LAB-2000", title="Alerte AL-01 sur SAN-LAB-2000", description="d")


def events(path):
    import json
    return [json.loads(l)["event"] for l in path.read_text(encoding="utf-8").splitlines()]


def test_approve_creates_exactly_what_was_shown_after_logging_the_approval(tmp_path):
    d, calls, audit = draft(), [], AuditLog(tmp_path / "a.jsonl")
    res = s.approve_ticket(d, s.content_sha(d), USER, audit, "r1",
                           create=lambda **kw: calls.append(kw) or {"ticket_id": "INC-200", "status": "open"})
    assert calls == [dict(equipment_id=d.equipment_id, title=d.title, description=d.description, user_id="tech1", groups=["maintenance", "reseau"])]
    assert res["ticket_id"] == "INC-200" and events(tmp_path / "a.jsonl") == ["ticket_approved", "ticket_created"]


def test_content_changed_after_it_was_shown_is_refused(tmp_path):
    d, calls = draft(), []
    shown = s.content_sha(d)
    tampered = ProposedTicket(equipment_id=d.equipment_id, title=d.title, description="autre texte")
    with pytest.raises(ValueError, match="changed"):
        s.approve_ticket(tampered, shown, USER, AuditLog(tmp_path / "a.jsonl"), "r1", create=lambda **kw: calls.append(kw))
    assert calls == [] and not (tmp_path / "a.jsonl").exists()


def test_service_failure_is_logged_and_raised(tmp_path):
    d = draft()

    def boom(**kw):
        raise RuntimeError("secret detail")

    with pytest.raises(RuntimeError):
        s.approve_ticket(d, s.content_sha(d), USER, AuditLog(tmp_path / "a.jsonl"), "r1", create=boom)
    text = (tmp_path / "a.jsonl").read_text(encoding="utf-8")
    assert events(tmp_path / "a.jsonl") == ["ticket_approved", "ticket_failed"] and "secret detail" not in text


def test_run_request_audits_once_and_returns_the_page_data(monkeypatch, tmp_path):
    import contextlib
    out = {"final": AnswerOut(status="insufficient_evidence", answer="x"), "trace": ["authz"], "llm_calls": 0, "evidence": []}
    seen = {}
    monkeypatch.setattr(s, "connect", lambda: contextlib.nullcontext("conn"))
    monkeypatch.setattr(s, "build_agent", lambda conn, t, judge=True, backend="ollama": seen.update(t=t, judge=judge) or ("g", {"version": "v3"}, "m"))
    monkeypatch.setattr(s, "run_agent", lambda g, q, u, image=None, equipment_id=None: seen.update(q=q, eq=equipment_id) or out)
    audit = AuditLog(tmp_path / "a.jsonl")
    r = s.run_request("Question ?", USER, audit, equipment_id="SAN-LAB-2000", timeout_s=60)
    assert r["out"] is out and r["prompt"] == "v3" and r["model"] == "m" and r["request_id"]
    assert seen == {"t": 60, "judge": False, "q": "Question ?", "eq": "SAN-LAB-2000"} and events(tmp_path / "a.jsonl") == ["request"]


def test_run_request_returns_the_model_calls_made_during_the_run(monkeypatch, tmp_path):
    import contextlib
    from types import SimpleNamespace
    from MantiClone.agent import timing
    out = {"final": AnswerOut(status="insufficient_evidence", answer="x"), "trace": ["authz"], "llm_calls": 1, "evidence": []}
    monkeypatch.setattr(s, "connect", lambda: contextlib.nullcontext("conn"))
    monkeypatch.setattr(s, "build_agent", lambda conn, t, judge=True, backend="ollama": ("g", {"version": "v3"}, "m"))
    monkeypatch.setattr(s, "run_agent", lambda *a, **k: timing.record(SimpleNamespace(prompt_eval_count=10)) or out)
    r = s.run_request("Question ?", USER, AuditLog(tmp_path / "a.jsonl"))
    assert [c["prompt_tokens"] for c in r["calls"]] == [10]


def test_groq_requests_enable_semantic_judge_unless_explicitly_disabled(monkeypatch, tmp_path):
    import contextlib
    out = {"final": AnswerOut(status="insufficient_evidence", answer="x"), "trace": [], "llm_calls": 0, "evidence": []}
    seen = []
    monkeypatch.setattr(s, "connect", lambda: contextlib.nullcontext("conn"))
    monkeypatch.setattr(s, "build_agent", lambda conn, t, judge, backend: seen.append((backend, judge)) or ("g", {"version":"v4"}, "m"))
    monkeypatch.setattr(s, "run_agent", lambda *a, **k: out)
    audit = AuditLog(tmp_path / "a.jsonl")
    s.run_request("q", USER, audit, backend="groq")
    s.run_request("q", USER, audit, backend="groq", judge=False)
    s.run_request("q", USER, audit, backend="ollama")
    assert seen == [("groq", True), ("groq", False), ("ollama", False)]
