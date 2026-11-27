import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from MantiClone.agent.graph import AgentConfig, Deps, build_graph
from MantiClone.generation import synthesize as syn
from MantiClone.retrieval.evidence import Evidence

spec = importlib.util.spec_from_file_location("trace_question", Path(__file__).parent.parent / "scripts" / "trace_question.py")
tq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tq)

GOOD = '{"status": "answered", "answer": "Réponse.", "citations": [{"document_id": "D", "page": 1, "element_id": "A-1"}]}'


def ev(eid, text="texte", page=1):
    return Evidence(eid, "D", "1", page, "text", text, None, None, [], "retrieved")


class Client:
    def __init__(self, content=GOOD, finish_reason="stop", usage=None):
        self.content, self.finish_reason, self.usage = content, finish_reason, usage or {"prompt_tokens": 100, "completion_tokens": 20}

    def chat(self, **kw):
        return SimpleNamespace(message=SimpleNamespace(content=self.content), finish_reason=self.finish_reason, usage=self.usage)


def trace(evidence, client):
    tap = tq.Tap(client)
    deps = Deps(lambda q, g: evidence, syn.make_synthesize_fn(tap, "m", {"system": "règles", "examples": []}))
    return tq.render(tq.run_trace(build_graph(deps, AgentConfig()), tap, "Que signifie A-1 ?"))


def test_a_healthy_run_reports_the_mechanics_and_flags_nothing():
    text = trace([ev("A-1"), ev("A-2")], Client())
    assert "final status: answered | model calls: 1" in text and text.count("[shown]") == 2
    assert "finish_reason=stop" in text and "'prompt_tokens': 100" in text and "parse: OK status=answered" in text
    assert "nothing abnormal in the mechanics" in text and "CUT" not in text


def test_sources_dropped_by_the_context_budget_are_named():
    big = ev("A-1", "x" * (syn.MAX_SOURCE_CHARS + 100))
    text = trace([big, ev("A-2"), ev("A-3")], Client())
    assert text.count("[CUT") == 2 and "2 of 3 retrieved sources never reached the model (A-2, A-3)" in text
    assert "the answer was written without part of the evidence" in text and "3 items, 1 shown" in text.replace("EVIDENCE (3 items, 1 shown to the model)", "3 items, 1 shown")


def test_a_truncated_output_is_a_technical_failure_not_missing_evidence():
    cut = '{"status": "answered", "answer": "Avant de'
    text = trace([ev("A-1")], Client(cut, finish_reason="length"))
    assert "final status: insufficient_evidence" in text and "model calls: 2" in text  # one retry
    assert "finish_reason=length" in text and "parse: INVALID" in text
    assert "the generation budget is too small" in text
    assert "TECHNICAL FAILURE (unusable model output) is reported to the user as insufficient_evidence" in text


def test_invalid_json_without_a_length_flag_is_still_flagged():
    text = trace([ev("A-1")], Client("pas du json", finish_reason="stop"))
    assert "parse: INVALID" in text and "TECHNICAL FAILURE" in text and "generation budget" not in text


def test_a_genuine_absence_is_not_called_a_technical_failure():
    text = trace([], Client())
    assert "retrieval returned nothing for this question" in text and "TECHNICAL FAILURE" not in text
    assert "model calls: 0" in text and "final status: insufficient_evidence" in text


def test_the_tap_records_every_call_and_passes_other_attributes_through():
    client = Client()
    client.extra = "kept"
    tap = tq.Tap(client)
    tap.chat(model="m", messages=[{"role": "user", "content": "q"}], format={"type": "object"})
    assert len(tap.calls) == 1 and tap.calls[0]["schema"] is True and tap.calls[0]["messages"][0]["content"] == "q"
    assert tap.extra == "kept"


def test_ollama_style_replies_are_understood_too():
    class Ollama:
        def chat(self, **kw):
            return SimpleNamespace(message=SimpleNamespace(content=GOOD), done_reason="stop", prompt_eval_count=2900, eval_count=343)

    text = trace([ev("A-1")], Ollama())
    assert "finish_reason=stop" in text and "'prompt_tokens': 2900" in text and "'completion_tokens': 343" in text


class Sequence:
    def __init__(self, *contents):
        self.contents = list(contents)

    def chat(self, **kw):
        return SimpleNamespace(message=SimpleNamespace(content=self.contents.pop(0)), finish_reason="stop", usage=None)


def test_a_retry_that_fixed_a_bad_output_is_reported_without_blaming_the_evidence():
    text = trace([ev("A-1")], Sequence("pas du json", GOOD))
    assert "final status: answered | model calls: 2 | retries: 1" in text
    assert "a first model output was unusable and the retry produced the final answer" in text
    assert "reported to the user as insufficient_evidence" not in text


def test_a_second_trace_with_the_same_tap_shows_only_its_own_calls():
    tap = tq.Tap(Client())
    deps = Deps(lambda q, g: [ev("A-1")], syn.make_synthesize_fn(tap, "m", {"system": "s", "examples": []}))
    graph = build_graph(deps, AgentConfig())
    assert len(tq.run_trace(graph, tap, "q1")["calls"]) == 1
    assert len(tq.run_trace(graph, tap, "q2")["calls"]) == 1
