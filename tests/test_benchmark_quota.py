"""Fake time and transport tests: no sleep, no live API, no database."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from MantiClone.agent.groq_compat import GroqCompat, VISION_IMAGE_TOKENS
from MantiClone.evaluation.benchmark import summarize
from MantiClone.evaluation.quota import Quota, QuotaLimits, QuotaStop, record_stop, reservation


class Clock:
    def __init__(self):
        self.t = 100000.0
        self.sleeps = []

    def now(self):
        return self.t

    def sleep(self, delay):
        self.sleeps.append(delay)
        self.t += delay

    def quota(self, path, **limits):
        return Quota(path, QuotaLimits(**limits), now=self.now, clock=self.now, sleep=self.sleep)


def kwargs(model="test-a", content="A short question", cap=100):
    return dict(model=model, messages=[{"role": "user", "content": content}], max_completion_tokens=cap)


def sdk(fn):
    return GroqCompat(NS(chat=NS(completions=NS(create=fn))), sleep=lambda _: None)


def response(prompt=15, completion=5):
    return NS(usage=NS(prompt_tokens=prompt, completion_tokens=completion),
              choices=[NS(message=NS(content="{}"), finish_reason="stop")])


class ProviderError(RuntimeError):
    def __init__(self, status):
        self.status_code = status
        super().__init__("PRIVATE_TOKEN_OR_PROMPT")


def test_reserve_schema_and_images_without_counting_base64():
    plain = reservation(kwargs(content="Describe this"))
    vision = reservation(kwargs(content=[{"type": "text", "text": "Describe this"},
                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"+"X"*99999}}]))
    assert vision - plain == VISION_IMAGE_TOKENS
    assert reservation(kwargs(content="Describe this", cap=300)) == plain+200


def test_unknown_image_parts_and_unbounded_output_rejected():
    with pytest.raises(ValueError):
        reservation(kwargs(content=[{"type": "audio"}]))
    with pytest.raises(ValueError):
        reservation(kwargs(cap=0))


def test_minute_budget_paces_same_model_not_other_model(tmp_path):
    c = Clock()
    with c.quota(tmp_path/"q.json", tpm=100) as q:
        q.admit("model-a", 60)
        q.admit("model-b", 60)
        assert not c.sleeps
        q.admit("model-a", 60)
        assert 60 <= q.wait_s < 61
        assert q.processing_clock() == 100000
        assert len(c.sleeps) == 1


def test_rpm_limit_independent_of_tokens(tmp_path):
    c = Clock()
    with c.quota(tmp_path/"q.json", rpm=1) as q:
        q.admit("model-a", 1)
        q.admit("model-a", 1)
        assert q.wait_s >= 60


def test_day_budget_persists_across_processes_and_batches(tmp_path):
    c = Clock(); p = tmp_path/"q.json"
    with c.quota(p, tpd=100) as q:
        q.admit("model-a", 60)
    c.t += 3600
    with c.quota(p, tpd=100) as q:
        with pytest.raises(QuotaStop, match="24-hour"):
            q.admit("model-a", 60)
        assert not c.sleeps
    c.t += 86400
    with c.quota(p, tpd=100) as q:
        q.admit("model-a", 60)
        assert len(q.records) == 1


def test_day_request_budget_and_impossible_request(tmp_path):
    c = Clock(); p = tmp_path/"q.json"
    with c.quota(p, rpd=1) as q:
        q.admit("a", 10)
        with pytest.raises(QuotaStop, match="24-hour"):
            q.admit("a", 10)
    with c.quota(p, tpm=50) as q:
        with pytest.raises(QuotaStop, match="reservation exceeds"):
            q.admit("b", 51)
        assert not c.sleeps


def test_ledger_lock_prevents_concurrent_benchmark_writers(tmp_path):
    c = Clock(); p = tmp_path/"q.json"
    with c.quota(p):
        with pytest.raises(ValueError, match="locked"):
            with c.quota(p):
                pytest.fail("second writer entered")
    assert not p.with_suffix(".lock").exists()


def test_corrupt_ledger_fails_closed_and_releases_lock(tmp_path):
    c = Clock(); p = tmp_path/"q.json"; p.write_text('{"garbage":1}')
    with pytest.raises(ValueError, match="invalid quota ledger"):
        with c.quota(p):
            pytest.fail("invalid ledger admitted")
    assert not p.with_suffix(".lock").exists()


def test_transport_reserves_before_dispatch_and_uses_actual_model(tmp_path):
    c = Clock(); p = tmp_path/"q.json"; seen = []
    def create(**kw):
        seen.append(json.loads(p.read_text()))
        assert seen[-1][-1]["model"] == kw["model"]
        return response(prompt=9000, completion=20)
    with c.quota(p, tpm=10000) as q:
        client = q.wrap(sdk(create))
        client._c.chat.completions.create(**kwargs(model="qwen/test"))
        assert q.records[0]["tokens"] == 9020  # underestimate is charged upward
        assert q.attempts[0]["usage_tokens"] == 9020
    assert seen[0][0]["tokens"] < 9020


def test_429_stops_before_sdk_retry_even_when_graph_catches_error(tmp_path):
    c = Clock(); p = tmp_path/"q.json"; calls = []
    def create(**kw):
        calls.append(kw["model"])
        raise ProviderError(429)
    with c.quota(p) as q:
        client = q.wrap(sdk(create))
        with pytest.raises(QuotaStop, match="HTTP 429"):
            client._create(**kwargs())
        assert len(calls) == 1 and q.attempts[0]["http_status"] == 429
        q.begin_case()
        with pytest.raises(QuotaStop):
            client._create(**kwargs())
        assert len(calls) == 1 and not c.sleeps
    assert len(json.loads(p.read_text())) == 1
    assert "PRIVATE" not in p.read_text()


def test_nonquota_http_failure_remains_an_error_and_is_charged(tmp_path):
    c = Clock(); p = tmp_path/"q.json"
    def create(**kw):
        raise ProviderError(413)
    with c.quota(p) as q:
        client = q.wrap(sdk(create))
        with pytest.raises(ProviderError):
            client._create(**kwargs())
        assert q.stop_reason is None
        assert q.attempts[0]["http_status"] == 413 and len(q.records) == 1


def test_qwen_vision_and_judge_share_the_same_model_reservation(tmp_path):
    c = Clock(); p = tmp_path/"q.json"; model = "qwen/qwen3.8-27b"
    with c.quota(p, tpm=4000) as q:
        one = q.wrap(sdk(lambda **kw: response()))
        two = q.wrap(sdk(lambda **kw: response()))
        one._c.chat.completions.create(**kwargs(model, [{"type":"text", "text":"x"}, {"type":"image_url"}], 768))
        two._c.chat.completions.create(**kwargs(model, "review", 2000))
        assert q.wait_s >= 60 and len(q.records) == 2


def test_interrupted_attempt_logged_without_scored_row(tmp_path):
    c = Clock()
    with c.quota(tmp_path/"q.json") as q:
        q.stop_reason = "provider returned HTTP 429"
        q.attempts = [{"model":"model-a", "http_status":429}]
        record_stop(tmp_path, "B03", q)
    event = json.loads((tmp_path/"quota_stops.jsonl").read_text())
    assert event["id"] == "B03" and event["attempts"][0]["http_status"] == 429
    assert not (tmp_path/"rows.jsonl").exists()


def test_summary_separates_processing_and_wall_latency():
    rows = [dict(id="B01", category="text", kind="graph", difficulty="simple", auto_pass=True,
                 seconds=4, wall_seconds=64, quota_wait_s=60, api_attempts=[{}, {}])]
    out = summarize(rows, ["B01"])
    assert out["simple_latency_p95_s"] == 4
    assert out["simple_wall_latency_p95_s"] == 64 and out["wall_latency_p95_s"] == 64
    assert out["benchmark_quota_wait_s"] == 60 and out["api_attempts"] == 2


def test_runner_preserves_checkpoint_when_graph_swallows_quota_stop(tmp_path, monkeypatch):
    """Exercise actual runner loop with a fake graph, provider and read-only DB."""
    import sys
    monkeypatch.chdir(tmp_path)
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("quota_runner", root / "eval/run_benchmark.py")
    runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    class Conn:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def rollback(self): pass
    monkeypatch.setitem(sys.modules, "MantiClone.ingest.load", NS(connect=Conn))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "EVAL", tmp_path / "eval")
    monkeypatch.setattr(runner, "manifest", lambda: {})
    cases = [dict(id=x, kind="graph", category="text", question="question", expected_status=["answered"]) for x in ["B01", "B02", "B03"]]
    monkeypatch.setattr(runner, "read_dataset", lambda *_: (cases, "hash"))
    monkeypatch.setattr(runner, "live_catalog", lambda *_: ([], {}, {}))
    monkeypatch.setattr(runner, "check_cases", lambda *_: {x["id"]: [] for x in cases})
    monkeypatch.setattr(runner, "settings", lambda a, ids, *_: {"case_ids": ids})
    monkeypatch.setattr(runner, "build_runtime", lambda conn, args, quota: (None, None))
    c = Clock(); calls = []
    monkeypatch.setattr(runner, "Quota", lambda path, limits: Quota(path, limits, now=c.now, clock=c.now, sleep=c.sleep))
    should_stop = True
    def graph_case(case, *args):
        quota = args[-1]
        calls.append(case["id"])
        if case["id"] == "B02" and should_stop:
            try:
                quota.stop("provider returned HTTP 429")
            except QuotaStop:
                return {"status":"failed", "auto_pass":False}
        return {"status":"answered", "auto_pass":True}
    monkeypatch.setattr(runner, "graph_case", graph_case)
    out = tmp_path / "run"
    flags = ["--suite", "text", "--profile", "text", "--pause", "0", "--out", str(out)]
    runner.main(flags)
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert [x["id"] for x in rows] == ["B01"]
    assert json.loads((out / "quota_stops.jsonl").read_text())["id"] == "B02"
    assert not json.loads((out / "summary.json").read_text())["complete_run"]
    assert calls == ["B01", "B02"]
    should_stop = False
    runner.main(flags + ["--resume"])
    assert calls == ["B01", "B02", "B02", "B03"]
    report = json.loads((out / "summary.json").read_text())
    assert report["complete_run"] and report["auto_pass"] == 3


def test_runtime_wires_transport_and_pacing_clock(tmp_path, monkeypatch):
    """Verify actual build_runtime wiring without requiring real graph dependencies."""
    import sys
    from dataclasses import dataclass
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("quota_runtime_runner", root / "eval/run_benchmark.py")
    runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    from MantiClone import agent
    @dataclass
    class Deps:
        clock: object
    raw = sdk(lambda **kw: response())
    seen = {}
    runtime = NS(make_client=lambda backend="groq": (raw, "model-a"))
    def graph(deps, cfg):
        seen["clock"] = deps.clock
        return "graph"
    runtime.build_graph = graph
    def build_agent(conn, **kw):
        seen["meter"], _ = runtime.make_client(backend="groq")
        return runtime.build_graph(Deps(lambda: -1), {}), {}, "model-a"
    runtime.build_agent = build_agent
    monkeypatch.setitem(sys.modules, "MantiClone.agent.runtime", runtime)
    monkeypatch.setattr(agent, "runtime", runtime, raising=False)
    args = NS(retrieval_only=False, timeout=60, no_judge=False, single_retrieval=False, profile="full")
    c = Clock()
    with c.quota(tmp_path/"q.json") as q:
        graph, meter = runner.build_runtime(None, args, q)
        assert graph == "graph" and seen["meter"] is meter
        assert seen["clock"]() == c.t
        meter.chat(model="model-a", messages=[{"role":"user", "content":"question"}])
        assert len(q.attempts) == 1 and q.attempts[0]["usage_tokens"] == 20
        assert len(meter.calls) == 1
    assert runtime.build_graph.__name__ == "graph"
