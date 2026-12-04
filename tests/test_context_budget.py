"""Step 2: complete-request Groq budgeting and exact evidence provenance."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from MantiClone.agent.groq_compat import GroqBudget, GroqCompat, estimate_prompt_tokens
from MantiClone.generation import synthesize as syn
from MantiClone.generation.judge import JudgeFailed, make_judge_fn
from MantiClone.generation.schema import AnswerOut, Citation, answer_schema
from MantiClone.retrieval.evidence import Evidence

MODEL = "openai/gpt-oss-120b"
USER = {"id": "u", "groups": ["maintenance"]}
PROMPT = {"system": "Answer from supplied evidence."}


def ev(eid, text="One verified fact.", doc="D"):
    return Evidence(eid, doc, "1", 1, "text", text, None, None, [], "retrieved")


def answer(eid="A", doc="D"):
    return json.dumps({"status": "answered", "answer": "One verified fact.",
                       "citations": [{"document_id": doc, "page": 1, "element_id": eid}]})


class FakeAPI:
    def __init__(self, *replies):
        self.replies = list(replies) or [answer()]
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply), finish_reason="stop")])


@pytest.fixture(autouse=True)
def env(monkeypatch):
    for name in ("GROQ_PROMPT_TOKENS", "GROQ_REQUEST_TOKENS", "GROQ_MAX_TOKENS", "GROQ_REASONING"):
        monkeypatch.delenv(name, raising=False)


def make(api=None, prompt=PROMPT):
    return syn.make_synthesize_fn(GroqCompat(api or FakeAPI()), MODEL, prompt)


def ids(packet):
    return [e.element_id for e in packet.evidence]


def test_budget_counts_schema_utf8_and_output_reserve(monkeypatch):
    msg = [{"role": "user", "content": "question"}]
    assert estimate_prompt_tokens(msg, answer_schema()) > estimate_prompt_tokens(msg) + 200
    assert estimate_prompt_tokens([{"role": "user", "content": "é" * 1000}]) > estimate_prompt_tokens([{"role": "user", "content": "a" * 1000}])
    assert GroqBudget.from_env().prompt_limit == 3500
    monkeypatch.setenv("GROQ_REQUEST_TOKENS", "5000")
    monkeypatch.setenv("GROQ_MAX_TOKENS", "2500")
    assert GroqBudget.from_env().prompt_limit == 2244
    monkeypatch.setenv("GROQ_PROMPT_TOKENS", "bad")
    assert GroqBudget.from_env().prompt_limit == 2244


def test_groq_can_use_sources_beyond_old_char_limit_and_exact_allowlist():
    api = FakeAPI()
    synth = make(api)
    evidence = [ev("A", "technical port data. " * 170), ev("B", "power ratings. " * 200)]
    assert len(syn.shown_evidence(evidence)) == 1
    packet = synth.prepare("Compare the specs", evidence, None, None)
    assert ids(packet) == ["A", "B"]
    assert synth.generate(packet).status == "answered"
    sent = api.calls[0]
    user = sent["messages"][1]["content"]
    allowed = json.loads(user.split("Citations autorisées :")[1])
    assert [x["element_id"] for x in allowed] == ids(packet)
    assert all(e.text in user for e in evidence)
    assert sent["max_completion_tokens"] == packet.context_budget["completion_reserve"]
    assert estimate_prompt_tokens(sent["messages"]) == packet.context_budget["estimated_prompt_tokens"]
    assert packet.context_budget["estimated_prompt_tokens"] <= packet.context_budget["prompt_limit"]


def test_ranked_packing_skips_oversized_middle_or_first_source():
    synth = make()
    huge = ev("BIG", "long source. " * 3000)
    for evidence in ([ev("A"), huge, ev("B")], [huge, ev("A"), ev("B")]):
        packet = synth.prepare("q", evidence, None, None)
        assert ids(packet) == ["A", "B"]
        assert 'element_id="BIG"' not in packet.messages[1]["content"]
        assert "long source." not in packet.messages[1]["content"]


def test_budget_accounts_for_question_observations_tickets_and_retry_feedback(monkeypatch):
    synth = make()
    evidence = [ev("A", "maintenance requirements. " * 55), ev("B", "voltage information. " * 70)]
    baseline = synth.prepare("q", evidence, None, None)
    monkeypatch.setenv("GROQ_PROMPT_TOKENS", str(baseline.context_budget["estimated_prompt_tokens"]))
    assert ids(synth.prepare("q", evidence, None, None)) == ["A", "B"]
    for q, obs, feedback in [("q " + "extra " * 180, None, None),
                              ("q", {"visible_text": "extra " * 180}, None),
                              ("q", {"open_tickets": [{"description": "extra " * 180}]}, None),
                              ("q", None, "extra " * 180)]:
        packet = synth.prepare(q, evidence, obs, feedback)
        assert ids(packet) == ["A"]
        assert packet.context_budget["estimated_prompt_tokens"] <= packet.context_budget["prompt_limit"]


def test_preflight_refuses_oversized_base_or_no_complete_source_without_api_call():
    api = FakeAPI()
    synth = make(api)
    with pytest.raises(syn.PromptTooLong, match="sans sources"):
        synth("question " * 5000, [ev("A")], None, None)
    with pytest.raises(syn.PromptTooLong, match="aucune source"):
        synth("q", [ev("A", "evidence " * 6000)], None, None)
    assert not api.calls


def test_ollama_preserves_legacy_message_source_limit_and_options():
    calls = []
    client = SimpleNamespace(chat=lambda **kw: calls.append(kw) or SimpleNamespace(message=SimpleNamespace(content=answer())))
    synth = syn.make_synthesize_fn(client, "local", PROMPT)
    evidence = [ev("A", "x" * 6500), ev("B")]
    expected = syn.build_messages(PROMPT, "q", evidence, None, None)
    packet = synth.prepare("q", evidence, None, None)
    assert ids(packet) == ["A"] and packet.context_budget is None
    synth.generate(packet)
    assert calls[0]["messages"] == expected
    assert calls[0]["options"] == {"temperature": 0, "num_ctx": 4096, "num_predict": 700}


def test_real_v3_prompt_fits_with_representative_brocade_sized_sources():
    prompt = yaml.safe_load((Path(__file__).resolve().parents[1] / "prompts/answer_v3.yaml").read_text(encoding="utf-8"))
    synth = make(prompt=prompt)
    evidence = [ev("A", "System hardware requirements. " * 75), ev("B", "Power supply information. " * 38),
                ev("C", "Installation and ventilation. " * 60), ev("D", "Check the operating temperature. " * 30)]
    packet = synth.prepare("Explain installation, power and environmental requirements.", evidence, None, None)
    assert ids(packet) == ["A", "B", "C", "D"]
    assert packet.context_budget["estimated_prompt_tokens"] <= 3500


def test_groq_judge_never_silently_drops_cited_sources():
    a, b = ev("A", "power supply data. " * 170), ev("B", "temperature data. " * 175)
    draft = AnswerOut(status="answered", answer="x", citations=[Citation(document_id="D", page=1, element_id=e.element_id) for e in [a, b]])
    api = FakeAPI('{"verdicts":[],"unsupported_claims":[]}')
    judge = make_judge_fn(GroqCompat(api), MODEL, PROMPT)
    judge(draft, [a, b])
    assert all(e.text in api.calls[0]["messages"][1]["content"] for e in [a, b])
    with pytest.raises(JudgeFailed, match="contexte du juge Groq"):
        judge(draft, [a, ev("B", "huge source. " * 10000)])
    assert len(api.calls) == 1


def run_graph(synth, evidence, question="q", **kwargs):
    from MantiClone.agent.graph import Deps, build_graph, run_agent
    return run_agent(build_graph(Deps(lambda q, g: evidence, synth, **kwargs)), question, USER)


def test_graph_citations_use_exact_groq_packet_including_later_sources():
    api = FakeAPI(answer("B"))
    evidence = [ev("A", "x" * 6500), ev("B")]
    out = run_graph(make(api), evidence)
    assert out["final"].status == "answered" and out["llm_calls"] == 1
    assert [e.element_id for e in out["shown_evidence"]] == ["A", "B"]


def test_graph_rejects_citation_to_skipped_source_and_repacks_on_retry():
    api = FakeAPI(answer("BIG"), answer("B"))
    evidence = [ev("A"), ev("BIG", "long source " * 4000), ev("B")]
    out = run_graph(make(api), evidence)
    assert out["final"].status == "answered" and out["final"].citations[0].element_id == "B"
    assert out["retries"] == 1 and len(api.calls) == 2
    assert [e.element_id for e in out["shown_evidence"]] == ["A", "B"]
    assert "citations invalides" in api.calls[1]["messages"][1]["content"]


def test_graph_preflight_and_provider_413_are_technical_failures_without_retry():
    api = FakeAPI()
    out = run_graph(make(api), [ev("A")], question="q " * 20000)
    assert out["final"].status == "failed" and out["llm_calls"] == 0 and not api.calls
    assert out["shown_evidence"] == [] and "retry" not in out["trace"]
    error = RuntimeError("provider rejected request")
    error.status_code = 413
    api = FakeAPI(error)
    out = run_graph(make(api), [ev("A")])
    assert out["final"].status == "failed" and len(api.calls) == out["llm_calls"] == 1
    assert "HTTP 413" in out["final"].uncertainties[0] and "retry" not in out["trace"]


def test_trace_reports_actual_packet_and_groq_budget():
    import importlib.util
    from MantiClone.agent.graph import Deps, build_graph
    path = Path(__file__).resolve().parents[1] / "scripts/trace_question.py"
    spec = importlib.util.spec_from_file_location("trace_question", path)
    tq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tq)
    tap = tq.Tap(GroqCompat(FakeAPI(answer("B"))))
    synth = syn.make_synthesize_fn(tap, MODEL, PROMPT)
    evidence = [ev("A", "x" * 6500), ev("BIG", "long source " * 5000), ev("B")]
    trace = tq.render(tq.run_trace(build_graph(Deps(lambda q, g: evidence, synth)), tap, "q"))
    assert "3 items, 2 shown" in trace and "CONTEXT (Groq, estimated)" in trace
    assert "CUT: over the estimated Groq prompt budget" in trace and "6000-character" not in trace


def test_trace_reports_413_without_claiming_that_the_model_saw_the_sources():
    import importlib.util
    from MantiClone.agent.graph import Deps, build_graph
    path = Path(__file__).resolve().parents[1] / "scripts/trace_question.py"
    spec = importlib.util.spec_from_file_location("trace_question", path)
    tq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tq)
    error = RuntimeError("provider secret detail must never be printed")
    error.status_code = 413
    tap = tq.Tap(GroqCompat(FakeAPI(error)))
    synth = syn.make_synthesize_fn(tap, MODEL, PROMPT)
    trace = tq.render(tq.run_trace(build_graph(Deps(lambda q, g: [ev("A")], synth)), tap, "q"))
    assert "1 selected for rejected request" in trace and "HTTP status=413" in trace
    assert "final status: failed | model calls: 1" in trace
    assert "provider secret detail" not in trace and "[shown]" not in trace
