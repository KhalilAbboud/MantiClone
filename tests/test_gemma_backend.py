"""Offline tests: native HTTP contract, strict existing validators, quotas and checkpoints."""
import importlib.util
import io
import json
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gemma_provider import backend as gm
from gemma_provider import quota as gq
from MantiClone.evaluation.quota import QuotaLimits, QuotaStop
from MantiClone.evaluation.benchmark import initialize_run, Meter


@pytest.fixture(autouse=True)
def fixed_env(monkeypatch):
    monkeypatch.setattr(gm, "load_dotenv", lambda *_: None)
    monkeypatch.delenv("GEMMA_REASONING", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def response(text='{"answer":"C14"}', finish="STOP", usage=True):
    res = {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": finish}]}
    if usage:
        res["usageMetadata"] = {"promptTokenCount": 100, "candidatesTokenCount": 30,
                               "thoughtsTokenCount": 50, "totalTokenCount": 180}
    return res


class Transport:
    def __init__(self, res=None, error=None):
        self.res = response() if res is None else res
        self.error, self.calls = error, []
    def send(self, model, payload, timeout):
        self.calls.append((model, payload, timeout))
        if self.error: raise self.error
        return self.res
    def client(self):
        return gm.GemmaCompat(self, gm.GemmaSettings.from_env())


class Clock:
    def __init__(self): self.t = 100000.0
    def now(self): return self.t
    def sleep(self, s): self.t += s
    def quota(self, path, limits=None):
        return gq.GemmaQuota(path, model_limits=limits, now=self.now, clock=self.now, sleep=self.sleep)


SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


def ask(client, model=gm.GEMMA):
    return client.chat(model=model, format=SCHEMA, messages=[{"role":"system","content":"Rules"},
        {"role":"user","content":"Inlet?","images":[b"private image"]}])


def load_module(name, rel):
    sys.path.insert(0,str(ROOT/"eval"))
    spec=importlib.util.spec_from_file_location(name, ROOT/rel)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def test_settings_are_fixed_and_independent_of_other_providers(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL","gemini-4-hydrogen")
    monkeypatch.setenv("GEMINI_JUDGE_MODEL","gemini-3.8-flash")
    monkeypatch.setenv("GEMINI_MAX_TOKENS","7")
    s=gm.GemmaSettings.from_env()
    assert (s.model,s.judge_model,s.gemma_reasoning)==(gm.GEMMA,gm.LITE,"high")
    assert (s.budget.prompt_limit,s.budget.completion_tokens,s.budget.request_tokens)==(3500,2000,6000)
    assert s.budget.report(1)["backend"]=="gemma"


@pytest.mark.parametrize("reasoning",["medium","low","off",""])
def test_only_supported_gemma_thinking_levels(monkeypatch,reasoning):
    monkeypatch.setenv("GEMMA_REASONING",reasoning)
    with pytest.raises(gm.GemmaConfigError): gm.GemmaSettings.from_env()


def test_explicit_minimal_reasoning(monkeypatch):
    monkeypatch.setenv("GEMMA_REASONING","minimal")
    t=Transport(); ask(t.client()); ask(t.client(),gm.LITE)
    assert t.calls[0][1]["generationConfig"]["thinkingConfig"]=={"thinkingLevel":"minimal"}
    assert t.calls[1][1]["generationConfig"]["thinkingConfig"]=={"thinkingLevel":"low"}


def test_judge_model_cannot_be_silently_switched():
    with pytest.raises(gm.GemmaConfigError): gm.GemmaSettings.from_env(judge_model=gm.GEMMA)


def test_missing_key_and_provider_isolation(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY","not-used")
    with pytest.raises(gm.GemmaConfigError): gm.make_client()
    monkeypatch.setenv("GEMINI_API_KEY","synthetic-token")
    client,model=gm.make_client()
    assert model==gm.GEMMA and client._transport._token=="synthetic-token"


@pytest.mark.parametrize("model",[gm.GEMMA,gm.LITE])
def test_native_request_payload_preserves_system_schema_and_strips_images(model):
    t=Transport(); r=ask(t.client(),model)
    m,p,timeout=t.calls[0]
    assert m==model and timeout==gm.TEXT_TIMEOUT
    assert set(p)=={"systemInstruction","contents","generationConfig"}
    assert 'Rules' in p["systemInstruction"]["parts"][0]["text"]
    assert '"answer"' in p["systemInstruction"]["parts"][0]["text"]
    assert p["contents"]==[{"role":"user","parts":[{"text":"Inlet?"}]}]
    assert p["generationConfig"]["maxOutputTokens"]==2000
    assert p["generationConfig"]["thinkingConfig"]["thinkingLevel"]==("high" if model==gm.GEMMA else "low")
    if model==gm.GEMMA: assert "responseMimeType" not in p["generationConfig"]
    else: assert p["generationConfig"]["responseMimeType"]=="application/json"
    assert r.message.content=='{"answer":"C14"}' and r.finish_reason=="stop"
    assert r.usage=={"prompt_tokens":100,"completion_tokens":80,"reasoning_tokens":50}


def test_native_transport_serialization_no_network():
    seen=[]
    class Opener:
        def open(self,request,timeout):
            seen.append((request,timeout));return io.BytesIO(json.dumps(response()).encode())
    c=gm.GemmaCompat(gm.NativeTransport("synthetic-token",Opener()),gm.GemmaSettings.from_env())
    for model in (gm.GEMMA,gm.LITE): ask(c,model)
    for (req,timeout),model in zip(seen,(gm.GEMMA,gm.LITE)):
        assert req.full_url=="https://generativelanguage.googleapis.com/v1beta/models/"+model+":generateContent"
        assert req.get_method()=="POST" and timeout==30
        assert dict((k.lower(),v) for k,v in req.header_items())["x-goog-api-key"]=="synthetic-token"
        assert b"synthetic-token" not in req.data and "synthetic-token" not in req.full_url
        assert json.loads(req.data)["contents"][0]["parts"][0]["text"]=="Inlet?"
    assert gm._NoRedirect().redirect_request(None,None,302,"",{},"https://evil.invalid") is None


@pytest.mark.parametrize("kind",["vision","image_url","oversize","wrong_model","wrong_role"])
def test_invalid_input_never_reaches_transport(kind):
    t=Transport(); c=t.client()
    kw={"model":gm.GEMMA,"messages":[{"role":"user","content":"q"}]}
    if kind=="vision":kw["vision"]=True
    elif kind=="image_url":kw["messages"][0]["content"]=[{"type":"image_url"}]
    elif kind=="oversize":kw["messages"][0]["content"]="x"*50000
    elif kind=="wrong_model":kw["model"]="https://evil.invalid"
    else:kw["messages"][0]["role"]="tool"
    with pytest.raises((ValueError,gm.GemmaConfigError)):c.chat(**kw)
    assert not t.calls


def test_thoughts_and_tool_parts_never_become_visible_answer():
    r=response();r["candidates"][0]["content"]["parts"]=[{"text":"private thought","thought":True},
         {"functionCall":{"name":"untrusted"}},{"text":"{\"answer\":"},{"text":"\"C14\"}"}]
    out=gm.parse_response(r)
    assert out.message.content=='{"answer":"C14"}'


def test_truncation_and_usage_accounting():
    r=response(finish="MAX_TOKENS");assert gm.parse_response(r).finish_reason=="length"
    r["usageMetadata"]["totalTokenCount"]=185
    assert gm.usage(r)=={"prompt_tokens":100,"completion_tokens":85,"reasoning_tokens":50}
    r["usageMetadata"]={"promptTokenCount":100,"thoughtsTokenCount":50}
    assert gm.usage(r)["completion_tokens"] is None
    assert gm.parse_response(response(usage=False)).usage is None


def test_smoke_checks_strict_json_and_no_extra_fields():
    smoke=load_module("gemma_smoke_test","scripts/smoke_gemma.py");t=Transport()
    for model in (gm.GEMMA,gm.LITE): assert smoke.check(t.client(),model)["status"]=="passed"
    t.res=response('{"answer":"C14","extra":true}')
    with pytest.raises(ValidationError):smoke.check(t.client(),gm.GEMMA)
    t.res=response('```json\n{"answer":"C14"}\n```')
    with pytest.raises(ValidationError):smoke.check(t.client(),gm.GEMMA)


def test_quota_caps_match_distinct_dashboard_allowances():
    assert gq.LIMITS[gm.GEMMA]==QuotaLimits(tpm=12800,tpd=12800*1440,rpm=24,rpd=12000)
    assert gq.LIMITS[gm.LITE]==QuotaLimits(tpm=200000,tpd=200000*1440,rpm=12,rpd=400)


def test_ledger_persists_and_reconciles_successful_usage(tmp_path):
    clock=Clock();t=Transport();path=tmp_path/"ledger.json"
    with clock.quota(path) as q:
        c=q.wrap(t.client());ask(c);ask(c,gm.LITE)
        assert {r["model"] for r in q.records}==gm.MODELS
        assert all(a["usage_tokens"]==180 for a in q.attempts)
        assert all(r["tokens"]==199 for r in q.records) # ceil(180 * 1.1)
    with clock.quota(path) as q:assert len(q.records)==2
    assert gq.LEDGER.name==".gemma_quota.json"


def test_daily_caps_independent_across_runs(tmp_path):
    clock=Clock();path=tmp_path/"ledger.json"
    limits={gm.GEMMA:QuotaLimits(12800,100000,24,2),gm.LITE:QuotaLimits(200000,100000,12,1)}
    with clock.quota(path,limits) as q:
        q.admit(gm.GEMMA,100);q.admit(gm.LITE,100)
    with clock.quota(path,limits) as q:
        q.admit(gm.GEMMA,100)
        with pytest.raises(QuotaStop,match="24-hour"):q.admit(gm.LITE,100)
    assert len(json.loads(path.read_text()))==3


def test_minute_token_pacing_is_model_specific(tmp_path):
    clock=Clock();limits={gm.GEMMA:QuotaLimits(12800,1000000,24,10),gm.LITE:QuotaLimits(200000,1000000,12,10)}
    with clock.quota(tmp_path/"ledger.json",limits) as q:
        q.admit(gm.GEMMA,7000);q.admit(gm.LITE,7000);assert q.wait_s==0
        q.admit(gm.GEMMA,7000);assert 60<=q.wait_s<61
        assert q.processing_clock()==100000


@pytest.mark.parametrize("status",[429,503,400])
def test_http_failures_stop_without_leaking_body_or_retrying(tmp_path,status):
    clock=Clock();t=Transport(error=urllib.error.HTTPError("https://private.invalid",status,"SECRET",{},io.BytesIO(b"SECRET")))
    with clock.quota(tmp_path/"q.json") as q:
        c=q.wrap(t.client())
        with pytest.raises(QuotaStop,match=str(status)):ask(c)
        with pytest.raises(QuotaStop):ask(c,gm.LITE)
        assert len(t.calls)==1 and q.attempts[0]["http_status"]==status
        assert q.records[0]["tokens"]==q.attempts[0]["reserved_tokens"]
        assert "SECRET" not in q.stop_reason


@pytest.mark.parametrize("failure",["timeout","no_candidates","unknown_usage"])
def test_uncertain_usage_remains_reserved(tmp_path,failure):
    t=Transport();clock=Clock()
    if failure=="timeout":t.error=TimeoutError("SECRET")
    elif failure=="no_candidates":t.res={"candidates":[]}
    else:t.res=response(usage=False)
    with clock.quota(tmp_path/"q.json") as q:
        c=q.wrap(t.client())
        if failure=="unknown_usage":ask(c)
        else:
            with pytest.raises(QuotaStop):ask(c)
        assert q.records[0]["tokens"]==q.attempts[0]["reserved_tokens"]


def test_ledger_rejects_other_google_models(tmp_path):
    clock=Clock();path=tmp_path/"q.json"
    path.write_text(json.dumps([{"at":clock.t,"model":"gemini-4-hydrogen","tokens":100}]))
    with pytest.raises(ValueError,match="bucket"):
        with clock.quota(path):pass
    assert not path.with_suffix(".lock").exists()


def test_graph_builder_reuses_frozen_gemini_wiring_and_disables_cloud_vision(monkeypatch):
    seen={};client=Transport().client()
    monkeypatch.setenv("MAINTIDOC_GEMINI_VISION","1")
    monkeypatch.setattr(gm.legacy,"build_agent",lambda *a,**kw:seen.update(kw) or "graph")
    assert gm.build_agent(None,client=client,photo_clip=True,mcp=False)=="graph"
    assert seen["settings"].model==gm.GEMMA and seen["settings"].judge_model==gm.LITE
    assert seen["client"] is client and seen["photo_clip"] and not seen["cloud_vision"] and not seen["mcp"]
    with pytest.raises(gm.GemmaConfigError):gm.build_agent(None,client=client,cloud_vision=True)


def test_complex_only_selects_exact_frozen_cases(monkeypatch):
    r=load_module("gemma_runner_test","eval/run_gemma_benchmark.py");seen={}
    def run(a):
        cases,_=r.read_dataset(a.suite,a.only);seen["ids"]=[c["id"] for c in cases]
        assert all(c["difficulty"]=="complex" for c in cases)
    monkeypatch.setattr(r,"run",run)
    r.main(["--suite","text","--profile","text","--complex-only"])
    assert seen["ids"]==[f"B{i}" for i in range(21,31)]
    with pytest.raises(SystemExit):r.main(["--complex-only","--only","B01"])
    with pytest.raises(SystemExit):r.main(["--profile","full"])


def test_checkpoint_fingerprint_includes_model_thinking_quota_and_no_secrets(tmp_path,monkeypatch):
    r=load_module("gemma_runner_test","eval/run_gemma_benchmark.py")
    a=NS(suite="text",profile="text",no_judge=False,single_retrieval=False,retrieval_only=False,judge_model=None,timeout=60,pause=0)
    monkeypatch.setenv("GEMINI_API_KEY","private-token")
    cfg=r.settings(a,["B21"],"hash",{},{});assert cfg["backend"]=="gemma"
    assert cfg["synthesis_model"]==gm.GEMMA and cfg["judge_model"]==gm.LITE
    assert cfg["quota"]["model_limits"][gm.LITE]["rpd"]==400
    assert cfg["vision_model"] is None and "private-token" not in json.dumps(cfg)
    path=tmp_path/"run";initialize_run(path,cfg,False)
    monkeypatch.setenv("GEMMA_REASONING","minimal")
    with pytest.raises(ValueError,match="resume refused"):initialize_run(path,r.settings(a,["B21"],"hash",{},{}),True)


def test_runner_provider_stop_and_resume_preserve_rows(tmp_path,monkeypatch):
    r=load_module("gemma_runner_test","eval/run_gemma_benchmark.py");monkeypatch.chdir(tmp_path)
    class Conn:
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def rollback(self):pass
    monkeypatch.setitem(sys.modules,"MantiClone.ingest.load",NS(connect=Conn))
    monkeypatch.setattr(r,"ROOT",tmp_path)
    monkeypatch.setattr(r,"manifest",lambda:{})
    cases=[dict(id=x,kind="graph",category="text",question="q",expected_status=["answered"]) for x in ["B21","B22","B23"]]
    monkeypatch.setattr(r,"read_dataset",lambda *_:(cases,"hash"))
    monkeypatch.setattr(r,"live_catalog",lambda *_:([],{},{}))
    monkeypatch.setattr(r,"check_cases",lambda *_:{x["id"]:[] for x in cases})
    monkeypatch.setattr(r,"settings",lambda a,ids,*_:{"backend":"gemma","case_ids":ids})
    monkeypatch.setattr(r,"build_runtime",lambda *_:(None,None))
    clock=Clock();monkeypatch.setattr(r,"GemmaQuota",lambda:clock.quota(tmp_path/"gemma_quota.json"))
    calls=[];stop=True
    def graph_case(case,*args):
        calls.append(case["id"])
        if case["id"]=="B22" and stop:
            try:args[-1].stop("Google provider returned HTTP 503")
            except QuotaStop:return {"status":"failed","auto_pass":False}
        return {"status":"answered","auto_pass":True}
    monkeypatch.setattr(r,"graph_case",graph_case)
    out=tmp_path/"result";flags=["--suite","text","--profile","text","--complex-only","--out",str(out)]
    r.main(flags);assert json.loads((out/"summary.json").read_text())["recorded"]==1
    assert json.loads((out/"quota_stops.jsonl").read_text())["id"]=="B22"
    stop=False;r.main(flags+["--resume"])
    assert calls==["B21","B22","B22","B23"]
    assert json.loads((out/"summary.json").read_text())["auto_pass"]==3


def test_blocked_finish_reason_does_not_expose_candidate():
    r=gm.parse_response(response(finish="SAFETY"))
    assert r.finish_reason=="other" and r.message.content==""
