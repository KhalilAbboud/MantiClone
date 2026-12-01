"""Step 1: honest statuses ("failed" is technical, never "insufficient_evidence"), truncation, Groq budget and 429 retry."""
import json
from types import SimpleNamespace

import pytest

from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.agent.groq_compat import GroqCompat
from MantiClone.evaluation.errors import labels
from MantiClone.generation.schema import AnswerOut, Citation, answer_schema
from MantiClone.generation.synthesize import OutputTruncated, make_synthesize_fn
from MantiClone.retrieval.evidence import Evidence

USER = {"id": "u", "groups": ["maintenance"]}
EV = Evidence("AL-01", "SAN-MAN-001", "1.1", 5, "table_row", "AL-01 | Orange", None, None, [], "r")
GOOD = json.dumps({"status": "answered", "answer": "ok", "citations": [{"document_id": "SAN-MAN-001", "page": 5, "element_id": "AL-01"}]})


# ---- schema
def test_failed_is_a_pipeline_status_the_model_is_never_offered():
    assert "failed" in AnswerOut.model_json_schema()["properties"]["status"]["enum"]
    schema = answer_schema()
    assert "failed" not in schema["properties"]["status"]["enum"] and list(schema["properties"])[-1] == "status"
    assert AnswerOut.model_json_schema()["properties"]["status"]["enum"].count("failed") == 1  # the shared schema is untouched
    AnswerOut(status="failed", answer="x")


def client(content=GOOD, **extra):
    return SimpleNamespace(chat=lambda **kw: SimpleNamespace(message=SimpleNamespace(content=content), **extra))


def synth(c):
    return make_synthesize_fn(c, "m", {"system": "s"})("q", [EV], None, None)


def test_a_model_cannot_claim_failed():
    with pytest.raises(ValueError, match="reserved"):
        synth(client('{"status": "failed", "answer": "x"}'))


@pytest.mark.parametrize("extra", [{"finish_reason": "length"}, {"done_reason": "length"}])
def test_a_cut_output_is_reported_as_truncated_even_when_the_json_looks_fine(extra):
    with pytest.raises(OutputTruncated, match="tronquée"):
        synth(client(GOOD, **extra))
    assert synth(client(GOOD, finish_reason="stop")).status == "answered"


# ---- graph
def run(synthesize, evidence=(EV,), **cfg):
    return run_agent(build_graph(Deps(lambda q, g: list(evidence), synthesize), AgentConfig(**cfg)), "Que signifie AL-01 ?", USER)


def test_truncation_fails_at_once_without_a_retry_and_says_why():
    calls = []

    def s(*a):
        calls.append(1)
        raise OutputTruncated("sortie tronquée (limite de tokens atteinte, 40 caractères)")

    out = run(s)
    assert len(calls) == 1 and "retry" not in out["trace"]
    assert out["final"].status == "failed" and "tronquée" in out["final"].uncertainties[0]


def test_no_evidence_is_the_only_real_absence():
    out = run(lambda *a: pytest.fail("no model call"), evidence=())
    assert out["final"].status == "insufficient_evidence"


def test_a_model_returning_failed_is_retried_like_any_broken_answer():
    good = AnswerOut(status="answered", answer="ok", citations=[Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")])
    drafts = iter([ValueError("status 'failed' is reserved for the pipeline"), good])

    def s(*a):
        d = next(drafts)
        if isinstance(d, Exception):
            raise d
        return d

    assert run(s)["final"].status == "answered"


def test_labelled_as_a_technical_failure_by_the_error_taxonomy():
    row = {"status": "failed", "problems": ["status 'failed', expected one of ['answered']"]}
    assert labels(row) == ["technical_failure"]
    assert labels({"status": "insufficient_evidence", "problems": ["status 'insufficient_evidence', expected one of ['answered']"]}) == ["false_negative"]


# ---- Groq
class RateLimited(Exception):
    def __init__(self, status=429, retry_after="3"):
        self.status_code = status
        self.response = SimpleNamespace(headers={} if retry_after is None else {"retry-after": retry_after})


class Flaky:
    def __init__(self, *errors):
        self.errors, self.calls = list(errors), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="stop")])


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for v in ("GROQ_MAX_TOKENS", "GROQ_REASONING"):
        monkeypatch.delenv(v, raising=False)


def groq(oai, sleeps):
    return GroqCompat(oai, sleep=sleeps.append)


def test_output_limit_and_reasoning_effort_defaults_only_for_gpt_oss():
    oai, sleeps = Flaky(), []
    groq(oai, sleeps).chat(model="openai/gpt-oss-120b", messages=[])
    groq(oai, sleeps).chat(model="qwen/qwen3.8-27b", messages=[])
    assert oai.calls[0]["max_completion_tokens"] == 2000 and oai.calls[0]["reasoning_effort"] == "low"
    assert oai.calls[1]["max_completion_tokens"] == 2000 and "reasoning_effort" not in oai.calls[1]


def test_env_overrides_and_garbage_falls_back(monkeypatch):
    oai = Flaky()
    monkeypatch.setenv("GROQ_MAX_TOKENS", "3500")
    monkeypatch.setenv("GROQ_REASONING", "HIGH")
    groq(oai, []).chat(model="openai/gpt-oss-20b", messages=[])
    monkeypatch.setenv("GROQ_MAX_TOKENS", "lots")
    monkeypatch.setenv("GROQ_REASONING", "extreme")
    groq(oai, []).chat(model="openai/gpt-oss-20b", messages=[])
    assert (oai.calls[0]["max_completion_tokens"], oai.calls[0]["reasoning_effort"]) == (3500, "high")
    assert (oai.calls[1]["max_completion_tokens"], oai.calls[1]["reasoning_effort"]) == (2000, "low")


def test_a_429_is_retried_after_the_servers_delay_then_succeeds():
    oai, sleeps = Flaky(RateLimited(retry_after="3"), RateLimited(retry_after="7.5")), []
    res = groq(oai, sleeps).chat(model="m", messages=[])
    assert sleeps == [3.0, 7.5] and len(oai.calls) == 3 and res.finish_reason == "stop"


def test_a_missing_header_backs_off_and_retries_stop_after_two():
    oai, sleeps = Flaky(*[RateLimited(retry_after=None)] * 3), []
    with pytest.raises(RateLimited):
        groq(oai, sleeps).chat(model="m", messages=[])
    assert sleeps == [5.0, 10.0] and len(oai.calls) == 3


def test_waiting_more_than_75_seconds_in_total_is_refused_up_front():
    oai, sleeps = Flaky(RateLimited(retry_after="40"), RateLimited(retry_after="40")), []
    with pytest.raises(RateLimited):
        groq(oai, sleeps).chat(model="m", messages=[])
    assert sleeps == [40.0] and len(oai.calls) == 2  # 40 + 40 > 75


@pytest.mark.parametrize("status", [413, 400, 500])
def test_other_errors_are_not_retried(status):
    oai, sleeps = Flaky(RateLimited(status=status)), []
    with pytest.raises(RateLimited):
        groq(oai, sleeps).chat(model="m", messages=[])
    assert sleeps == [] and len(oai.calls) == 1


def test_the_page_has_a_label_for_every_status_including_failed():
    import ast
    from pathlib import Path
    tree = ast.parse((Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8"))
    status = next(n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "STATUS")
    keys = {k.value for k in status.keys}
    assert keys == set(AnswerOut.model_json_schema()["properties"]["status"]["enum"])
