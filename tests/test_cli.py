"""The CLI is where the human approval happens: nothing may reach the ticket service without an explicit "o"."""
import contextlib
import json
import sys

import pytest

from MantiClone.agent import cli
from MantiClone.agent.audit import AuditLog
from MantiClone.agent.graph import AgentConfig, Deps, build_graph
from MantiClone.agent.login import LoginError
from MantiClone.generation.schema import AnswerOut, Citation, ProposedTicket
from MantiClone.retrieval.evidence import Evidence

USER = {"id": "tech1", "groups": ["maintenance"]}
EV = [Evidence("AL-01", "SAN-MAN-001", "1.1", 5, "table_row", "AL-01 | Orange | Chemin FC degrade", None, None, [], "r")]
TITLE, DESC = "Alerte AL-01 sur fabric A", "Chemin FC dégradé sur HBA1"


def answer(eq="SAN-LAB-2000"):
    return AnswerOut(status="answered", answer="Chemin FC dégradé.",
                     citations=[Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")],
                     proposed_ticket=ProposedTicket(equipment_id=eq, title=TITLE, description=DESC))


class Env:
    def __init__(self, monkeypatch, tmp_path, proposal_eq="SAN-LAB-2000", replies=("o",), approve_error=None):
        self.created, self.inputs, self.built = [], list(replies), 0
        self.audit_path = tmp_path / "audit.jsonl"
        deps = Deps(lambda q, g: EV, lambda *a: answer(proposal_eq))

        def build_agent(conn, timeout, judge, mcp):
            self.built += 1
            return build_graph(deps, AgentConfig()), {"version": "v3"}, "fake-model"

        def approve(**kw):
            if approve_error:
                raise approve_error
            self.created.append(kw)
            return {"ticket_id": "INC-200", "status": "open", "equipment_id": kw["equipment_id"],
                    "title": kw["title"], "created_by": kw["user_id"]}

        def fake_input(prompt=""):
            self.prompted = True
            if not self.inputs:
                raise EOFError
            return self.inputs.pop(0)

        self.prompted = False
        monkeypatch.setattr(cli, "connect", lambda: contextlib.nullcontext())
        monkeypatch.setattr(cli, "build_agent", build_agent)
        monkeypatch.setattr(cli, "approve_and_create_ticket", approve)
        monkeypatch.setattr(cli, "AuditLog", lambda: AuditLog(self.audit_path))
        monkeypatch.setattr("builtins.input", fake_input)
        monkeypatch.setenv("MAINTIDOC_PASSWORD", "pw")
        monkeypatch.setenv("MCP_SECRET", "x" * 32)
        monkeypatch.setattr(cli, "UserStore", lambda: type("S", (), {"authenticate": lambda s, u, p: dict(USER)})())

    def run(self, *extra, question="Que signifie AL-01 ? Crée un ticket."):
        monkeypatch_argv = ["cli", question, "--user", "tech1", "--equipment", "SAN-LAB-2000", "--no-judge", *extra]
        old, sys.argv = sys.argv, monkeypatch_argv
        try:
            cli.main()
        finally:
            sys.argv = old

    def events(self):
        return [json.loads(l)["event"] for l in self.audit_path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("reply", ["", "n", "non", "NO", "peut-être", " "])
def test_anything_but_an_explicit_yes_creates_nothing(monkeypatch, tmp_path, reply):
    e = Env(monkeypatch, tmp_path, replies=(reply,))
    e.run()
    assert e.created == [] and "ticket_declined" in e.events() and "ticket_created" not in e.events()


def test_end_of_input_counts_as_no(monkeypatch, tmp_path):
    e = Env(monkeypatch, tmp_path, replies=())
    e.run()
    assert e.prompted and e.created == [] and "ticket_declined" in e.events()


@pytest.mark.parametrize("reply", ["o", "oui", "Y", " yes "])
def test_explicit_yes_creates_exactly_the_shown_ticket_for_the_logged_in_user(monkeypatch, tmp_path, reply):
    e = Env(monkeypatch, tmp_path, replies=(reply,))
    e.run()
    assert e.created == [dict(equipment_id="SAN-LAB-2000", title=TITLE, description=DESC, user_id="tech1",
                              groups=["maintenance"])]
    assert e.events().count("ticket_approved") == 1 and "ticket_created" in e.events()


def test_a_proposal_for_another_equipment_is_never_offered(monkeypatch, tmp_path, capsys):
    e = Env(monkeypatch, tmp_path, proposal_eq="SAN-OTHER-9", replies=("o",))
    e.run()
    assert not e.prompted and e.created == [] and "rejetée" in capsys.readouterr().out


def test_no_mcp_means_no_ticket_prompt(monkeypatch, tmp_path):
    e = Env(monkeypatch, tmp_path, replies=("o",))
    e.run("--no-mcp")
    assert not e.prompted and e.created == []


def test_full_ticket_content_is_shown_before_the_question(monkeypatch, tmp_path, capsys):
    e = Env(monkeypatch, tmp_path, replies=("n",))
    e.run()
    out = capsys.readouterr().out
    assert TITLE in out and DESC in out and "SAN-LAB-2000" in out


def test_service_failure_is_reported_and_logged_not_raised(monkeypatch, tmp_path, capsys):
    e = Env(monkeypatch, tmp_path, replies=("o",), approve_error=RuntimeError("boom"))
    e.run()
    assert "ticket_failed" in e.events() and "Échec" in capsys.readouterr().out


def test_audit_never_contains_the_ticket_text(monkeypatch, tmp_path):
    e = Env(monkeypatch, tmp_path, replies=("o",))
    e.run()
    log = e.audit_path.read_text(encoding="utf-8")
    assert TITLE not in log and DESC not in log and "Que signifie" not in log


def test_failed_login_stops_before_anything_runs(monkeypatch, tmp_path):
    e = Env(monkeypatch, tmp_path)

    class Store:
        def authenticate(self, u, p):
            raise LoginError("nope", kind="locked")

    monkeypatch.setattr(cli, "UserStore", Store)
    with pytest.raises(SystemExit):
        e.run()
    assert e.built == 0 and e.created == [] and e.events() == ["login_failed"]
