import contextlib
import contextvars
import sys
from types import SimpleNamespace

import pytest

from MantiClone.agent import cli, runtime, timing
from MantiClone.agent.audit import AuditLog
from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.agent.timing import TimedClient, collect, describe, totals
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.retrieval.evidence import Evidence

RES = SimpleNamespace(prompt_eval_count=2114, prompt_eval_duration=179_000_000_000, eval_count=31,
                      eval_duration=20_000_000_000, load_duration=2_000_000_000, total_duration=201_000_000_000)


class Fake:
    extra = "kept"

    def __init__(self, res=RES, error=None):
        self.res, self.error = res, error

    def chat(self, **kw):
        if self.error:
            raise self.error
        return self.res


def test_a_call_inside_collect_is_recorded_in_seconds():
    with collect() as calls:
        res = TimedClient(Fake()).chat(model="m", messages=[{"role": "user", "content": "x"}])
    assert res is RES
    assert calls == [{"images": False, "prompt_tokens": 2114, "prompt_s": 179.0, "gen_tokens": 31, "gen_s": 20.0,
                      "load_s": 2.0, "total_s": 201.0}]


def test_images_are_flagged_for_dict_and_object_messages():
    with collect() as calls:
        TimedClient(Fake()).chat(messages=[{"role": "user", "content": "x", "images": [b"png"]}])
        TimedClient(Fake()).chat(messages=[SimpleNamespace(role="user", content="x", images=[b"png"])])
        TimedClient(Fake()).chat(messages=[SimpleNamespace(role="user", content="x", images=None)])
    assert [c["images"] for c in calls] == [True, True, False]


def test_outside_collect_nothing_is_recorded_and_the_reply_is_untouched():
    assert TimedClient(Fake()).chat(messages=[]) is RES
    assert timing._calls.get() is None


def test_a_failed_call_is_not_recorded_and_the_error_propagates():
    with collect() as calls, pytest.raises(OSError):
        TimedClient(Fake(error=OSError("down"))).chat(messages=[])
    assert calls == []


def test_missing_counters_count_as_zero_and_other_attributes_pass_through():
    with collect() as calls:
        TimedClient(Fake(res=SimpleNamespace(prompt_eval_count=None))).chat(messages=[])
    assert calls[0]["prompt_tokens"] == 0 and calls[0]["gen_s"] == 0
    assert TimedClient(Fake()).extra == "kept"
    assert describe(calls) == ["call 1: prompt 0 tok in 0s (n/a) | generation 0 tok in 0s (n/a) | load 0s"]


def test_describe_and_totals_text():
    with collect() as calls:
        TimedClient(Fake()).chat(messages=[])
        TimedClient(Fake()).chat(messages=[{"images": [b"x"]}])
    lines = describe(calls)
    assert lines[0] == "call 1: prompt 2114 tok in 179s (11.8 tok/s) | generation 31 tok in 20s (1.6 tok/s) | load 2s"
    assert lines[1].startswith("call 2 (image):")
    assert totals(calls) == "prompt 4228 tok en 358 s · génération 62 tok en 40 s · chargement 4 s" and totals([]) == ""


def test_collect_follows_the_context_langgraph_copies_and_stays_separate_between_runs():
    client = TimedClient(Fake())
    ev = Evidence("AL-01", "SAN-MAN-001", "1.1", 5, "text", "t", None, None, [], "r")

    def synth(*a):
        client.chat(messages=[])  # called from inside a graph node
        return AnswerOut(status="answered", answer="a", citations=[Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")])

    graph = build_graph(Deps(lambda q, g: [ev], synth), AgentConfig())
    with collect() as first:
        run_agent(graph, "Que signifie AL-01 ?", {"id": "u", "groups": ["maintenance"]})
    with collect() as second:
        contextvars.copy_context().run(run_agent, graph, "Que signifie AL-01 ?", {"id": "u", "groups": ["maintenance"]})
    assert len(first) == 1 and len(second) == 1 and first is not second


def test_make_client_returns_the_timed_wrapper(monkeypatch):
    monkeypatch.delenv("VLM_MODEL", raising=False)
    client, model = runtime.make_client()
    assert isinstance(client, TimedClient) and model == "qwen3-vl:4b-instruct"


def test_the_cli_prints_the_split_after_the_path_line(monkeypatch, tmp_path, capsys):
    ev = Evidence("AL-01", "SAN-MAN-001", "1.1", 5, "table_row", "AL-01 | Orange", None, None, [], "r")
    client = TimedClient(Fake())

    def synth(*a):
        client.chat(messages=[])
        return AnswerOut(status="answered", answer="ok", citations=[Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")])

    graph = build_graph(Deps(lambda q, g: [ev], synth), AgentConfig())
    monkeypatch.setattr(cli, "connect", lambda: contextlib.nullcontext())
    monkeypatch.setattr(cli, "build_agent", lambda *a, **k: (graph, {"version": "v3"}, "fake-model"))
    monkeypatch.setattr(cli, "AuditLog", lambda: AuditLog(tmp_path / "a.jsonl"))
    monkeypatch.setattr(cli, "UserStore", lambda: type("S", (), {"authenticate": lambda s, u, p: {"id": "u", "groups": ["maintenance"]}})())
    monkeypatch.setenv("MAINTIDOC_PASSWORD", "pw")
    monkeypatch.setattr(sys, "argv", ["cli", "Que signifie AL-01 ?", "--user", "u", "--no-judge", "--no-mcp"])
    cli.main()
    out = capsys.readouterr().out.splitlines()
    i = next(n for n, l in enumerate(out) if l.startswith("path:"))
    assert out[i + 1] == "call 1: prompt 2114 tok in 179s (11.8 tok/s) | generation 31 tok in 20s (1.6 tok/s) | load 2s"
