"""Offline OpenRouter tests: native wire contract, model pinning, image consent, quota and resume."""
import base64
import importlib.util
import io
import json
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml
from PIL import Image
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from openrouter_provider import backend as op
from openrouter_provider import quota as oq
from MantiClone.evaluation.benchmark import initialize_run, Meter
from MantiClone.evaluation.quota import QuotaLimits, QuotaStop


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.setattr(op, "load_dotenv", lambda *_: None)
    for key in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "OPENROUTER_JUDGE_MODEL", "OPENROUTER_VISION_MODEL", "OPENROUTER_REASONING", "OPENROUTER_JUDGE_REASONING", "MAINTIDOC_OPENROUTER_VISION", "MAINTIDOC_CLIP",
                "MAINTIDOC_CLIP_PHOTO", "MAINTIDOC_ADAPTIVE_RETRIEVAL", "MAINTIDOC_GROQ_VISION"):
        monkeypatch.delenv(key, raising=False)


def response(text='{"answer":"C14"}', model=None, finish="stop", usage=True):
    obj = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}]}
    if model is not None:
        obj["model"] = model
    if usage:
        obj["usage"] = {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130,
                        "completion_tokens_details": {"reasoning_tokens": 10}}
    return obj


class Transport:
    def __init__(self, res=None, error=None):
        self.res = response() if res is None else res
        self.error, self.calls = error, []

    def send(self, payload, timeout):
        self.calls.append((payload, timeout))
        if self.error:
            raise self.error
        return {"model": payload["model"], "provider": "Test provider", **self.res}

    def client(self):
        return op.OpenRouterCompat(self, op.OpenRouterSettings.from_env())


class Clock:
    def __init__(self): self.t = 100000.0
    def now(self): return self.t
    def sleep(self, seconds): self.t += seconds
    def quota(self, path, limits=oq.LIMITS):
        return oq.OpenRouterQuota(path, limits, now=self.now, clock=self.now, sleep=self.sleep)


SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


def ask(client, model=op.SYNTH):
    return client.chat(model=model, format=SCHEMA, messages=[{"role": "system", "content": "Rules"},
        {"role": "user", "content": "Inlet?", "images": [b"private image"], "user_id": "private id"}])


def load_module(name, rel):
    sys.path.insert(0, str(ROOT / "eval"))
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def obs(**kwargs):
    return {"visible_text": ["Front brackets"], "led_colors": [], "alarm_code": None,
            "equipment_model": None, "notes": "Numbered callouts", "readable": True} | kwargs


def image():
    b = io.BytesIO(); Image.new("RGBA", (1400, 600), (0, 0, 0, 0)).save(b, "PNG"); return b.getvalue()


def vision_prompt():
    return yaml.safe_load((ROOT / "prompts/visual_analysis_v2.yaml").read_text(encoding="utf-8"))


def test_default_models_and_isolation(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "wrong"); monkeypatch.setenv("GEMINI_MODEL", "wrong")
    s = op.OpenRouterSettings.from_env()
    assert (s.model, s.judge_model, s.vision_model) == (op.SYNTH, op.JUDGE, op.VISION)
    assert s.model == "baidu/ernie-5.5-flash-preview:free" and s.judge_model == "google/gemma-4-31b-it:free"
    assert (s.synthesis_thinking,s.judge_thinking)==("medium","low")
    assert (s.budget.prompt_limit, s.budget.completion_tokens, s.budget.request_tokens) == (3500, 2000, 6000)
    assert s.budget.report(1)["backend"] == "openrouter"


@pytest.mark.parametrize("effort", ["enabled", "", "off", "extreme"])
def test_invalid_thinking_rejected(monkeypatch, effort):
    monkeypatch.setenv("OPENROUTER_REASONING", effort)
    with pytest.raises(op.OpenRouterConfigError): op.OpenRouterSettings.from_env()


@pytest.mark.parametrize("model", ["openrouter/free", "openrouter/auto", "google/gemma-4-31b-it", "unlisted/model:free", "google/gemma-4-31b-it:free:nitro", "openai/gpt-6"])
def test_paid_automatic_and_unknown_model_rejected(model):
    with pytest.raises(op.OpenRouterConfigError): op.OpenRouterSettings(model=model)
    with pytest.raises(op.OpenRouterConfigError): op.OpenRouterSettings.from_env(judge_model=model)


def test_configurable_free_model_roles(monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
    monkeypatch.setenv("OPENROUTER_JUDGE_MODEL", "nvidia/nemotron-3.5-lightning:free")
    monkeypatch.setenv("OPENROUTER_VISION_MODEL", op.JUDGE)
    t=Transport(); c=t.client(); ask(c,c.settings.model); ask(c,c.settings.judge_model)
    assert [p[0]["model"] for p in t.calls]==[c.settings.model,c.settings.judge_model]
    assert c.settings.vision_model==op.JUDGE
    with pytest.raises(op.OpenRouterConfigError): op.OpenRouterSettings(vision_model=op.SYNTH)
    with pytest.raises(op.OpenRouterConfigError): op.OpenRouterSettings(judge_model=op.SYNTH)
    assert op.OpenRouterSettings(judge_model=op.SYNTH,judge_thinking="medium").judge_model==op.SYNTH


def test_key_isolation(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "not-used")
    with pytest.raises(op.OpenRouterConfigError): op.make_client()
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-key")
    c, model = op.make_client()
    assert model == op.SYNTH and c._transport._token == "synthetic-key"


@pytest.mark.parametrize("model,effort", [(op.SYNTH,"medium"),(op.JUDGE,"low")])
def test_text_contract_free_only_and_no_implicit_images(model, effort):
    t = Transport(); r = ask(t.client(), model); p, timeout = t.calls[0]
    assert p["model"] == model and timeout == op.TEXT_TIMEOUT
    assert p["reasoning"] == {"effort":effort,"exclude":True}
    assert p["provider"] == {"allow_fallbacks":False,"require_parameters":True,
                            "max_price":{"prompt":0,"completion":0,"request":0,"image":0}}
    assert p["max_tokens"] == 2000 and p["stream"] is False and p["temperature"] == 0
    assert set(p) == {"model","messages","max_tokens","stream","temperature","reasoning","provider"}
    assert "Rules" in p["messages"][0]["content"] and '"answer"' in p["messages"][0]["content"]
    assert p["messages"][-1] == {"role":"user","content":"Inlet?"}
    assert r.message.content == '{"answer":"C14"}' and r.finish_reason == "stop"
    assert r.usage == {"prompt_tokens":100,"completion_tokens":30,"reasoning_tokens":10}


def test_configurable_reasoning(monkeypatch):
    monkeypatch.setenv("OPENROUTER_REASONING", "none")
    t = Transport(); ask(t.client()); assert t.calls[0][0]["reasoning"] == {"effort":"none","exclude":True}


def test_native_request_serialization_and_redirect_refusal():
    seen = []
    class Opener:
        def open(self, req, timeout):
            seen.append((req, timeout)); return io.BytesIO(json.dumps(response(model=json.loads(req.data)["model"])).encode())
    c = op.OpenRouterCompat(op.NativeTransport("synthetic-token", Opener()), op.OpenRouterSettings.from_env())
    ask(c); req, timeout = seen[0]
    assert req.full_url == "https://openrouter.ai/api/v1/chat/completions" and req.get_method() == "POST"
    assert timeout == op.TEXT_TIMEOUT and req.get_header("Authorization") == "Bearer synthetic-token"
    assert b"synthetic-token" not in req.data and "synthetic-token" not in req.full_url
    assert json.loads(req.data)["model"] == op.SYNTH
    assert op._NoRedirect().redirect_request(None,None,302,"",{},"https://evil.invalid") is None


@pytest.mark.parametrize("kind", ["paid", "too_long", "image_url", "tool_role", "vision_model_without_image", "wrong_vision_model", "many_images"])
def test_invalid_requests_do_not_dispatch(kind):
    t = Transport(); c = t.client(); kw = {"model":op.SYNTH,"format":SCHEMA,"messages":[{"role":"user","content":"q"}]}
    if kind == "paid": kw["model"] = "openrouter/free"
    elif kind == "too_long": kw["messages"][0]["content"] = "x" * 50000
    elif kind == "image_url": kw["messages"][0]["content"] = [{"type":"image_url"}]
    elif kind == "tool_role": kw["messages"][0]["role"] = "tool"
    elif kind == "vision_model_without_image": kw["model"] = op.VISION
    elif kind == "wrong_vision_model": kw["vision"] = True; kw["messages"][0]["images"] = [b"\xff\xd8x"]
    else:
        kw["vision"] = True; kw["model"] = op.VISION; kw["messages"][0]["images"] = [b"\xff\xd8x"] * 2
    with pytest.raises((op.OpenRouterConfigError, ValueError)): c.chat(**kw)
    assert not t.calls


def test_provider_reasoning_tools_and_blocked_results_never_become_answer():
    o = response("",model=op.SYNTH); o["choices"][0]["message"]["reasoning_content"] = '{"answer":"C14"}'
    assert op.parse_response(o,op.SYNTH).message.content == ""
    o = response(model=op.SYNTH); o["choices"][0]["message"]["tool_calls"] = [{"function":{"name":"create_ticket"}}]
    assert op.parse_response(o,op.SYNTH).message.content == ""
    assert op.parse_response(response(model=op.SYNTH,finish="content_filter"),op.SYNTH).message.content == ""
    assert op.parse_response(response(model=op.SYNTH,finish="length"),op.SYNTH).finish_reason == "length"


def test_response_model_and_invalid_response_detected():
    for bad in (response(model=op.JUDGE), {"choices":[]}, response(model=op.SYNTH,finish="network_error"), [], response()):
        with pytest.raises(op.OpenRouterConfigError): op.parse_response(bad,op.SYNTH)
    for alias in (op.SYNTH,op.SYNTH.removesuffix(":free"),op.SYNTH.removesuffix(":free")+"-20261110:free"):
        assert op.parse_response(response(model=alias),op.SYNTH).message.content


@pytest.mark.parametrize("cost", [0.000001, "0.1", "invalid", "NaN", -1])
def test_nonzero_or_invalid_reported_cost_rejected(cost):
    o=response(model=op.SYNTH);o["usage"]["cost"]=cost
    with pytest.raises(op.OpenRouterConfigError): op.parse_response(o,op.SYNTH)


def test_usage_does_not_double_count_reasoning_and_handles_missing_counts():
    o = response(model=op.SYNTH); o["usage"].update(total_tokens=150,cost=0)
    assert op.parse_response(o,op.SYNTH).usage == {"prompt_tokens":100,"completion_tokens":50,"reasoning_tokens":10}
    assert op.parse_response(response(model=op.SYNTH,usage=False),op.SYNTH).usage is None
    o["usage"] = {"prompt_tokens":100}
    assert op.parse_response(o,op.SYNTH).usage["completion_tokens"] is None


@pytest.mark.parametrize("status", [429,503,401,400,402])
def test_native_http_errors_preserve_only_numeric_diagnostics(status):
    class Opener:
        def open(self, req, timeout):
            raise urllib.error.HTTPError(req.full_url, status,"PRIVATE",{},io.BytesIO(b'{"error":{"message":"PRIVATE"}}'))
    c = op.OpenRouterCompat(op.NativeTransport("synthetic-token",Opener()),op.OpenRouterSettings.from_env())
    with pytest.raises(op.OpenRouterHTTPError) as exc: ask(c)
    assert exc.value.status_code == status
    assert "PRIVATE" not in str(exc.value) and "synthetic-token" not in str(exc.value)


def test_error_envelope_with_http_200_not_a_completion():
    class Opener:
        def open(self,req,timeout): return io.BytesIO(b'{"error":{"code":429,"message":"secret"}}')
    with pytest.raises(op.OpenRouterHTTPError,match="HTTP 429"):
        ask(op.OpenRouterCompat(op.NativeTransport("synthetic-token",Opener()),op.OpenRouterSettings.from_env()))


@pytest.mark.parametrize("change",["fallback","price","models","tools"])
def test_transport_rechecks_policy_before_network(change):
    t=Transport();ask(t.client());p=t.calls[0][0]
    if change=="fallback":p["provider"]["allow_fallbacks"]=True
    elif change=="price":p["provider"]["max_price"]["completion"]=1
    elif change=="models":p["models"]=["paid"]
    else:p["tools"]=[]
    class Opener:
        def open(self,*a,**k):pytest.fail("unsafe dispatch")
    with pytest.raises(op.OpenRouterConfigError):op.NativeTransport("test",Opener()).send(p,30)


def test_vision_contract_actual_model_sanitized_pixels_and_untrusted_observations():
    t = Transport(response(json.dumps(obs(alarm_code="AL-01",equipment_model="Brocade"))))
    meter = Meter(t.client()); r = op.make_vision(meter,vision_prompt())(image())
    assert r["alarm_code"] is None and r["equipment_model"] is None
    p, timeout = t.calls[0]; assert p["model"] == meter.calls[0]["model"] == op.VISION
    assert p["max_tokens"] == 768 and timeout == op.VISION_TIMEOUT and p["reasoning"] == {"effort":"low","exclude":True}
    assert "response_format" not in p
    content = p["messages"][-1]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    with Image.open(io.BytesIO(base64.b64decode(content[1]["image_url"]["url"].split(",",1)[1]))) as im:
        assert im.mode == "RGB" and max(im.size) == 1024


def test_vision_strict_schema_rejects_bad_fields():
    t = Transport(response(json.dumps(obs(readable="yes"))))
    with pytest.raises(ValidationError): op.make_vision(t.client(),vision_prompt())(image())


def test_shared_quota_counts_requests_and_persists(tmp_path):
    t = Transport(); clock = Clock(); path = tmp_path/"ledger.json"
    with clock.quota(path) as q:
        c = q.wrap(t.client()); ask(c); ask(c,op.JUDGE)
        assert {r["model"] for r in q.records} == {oq.SHARED_BUCKET}
        assert all(a["usage_tokens"] == 130 for a in q.attempts)
        assert all(r["tokens"] == 1 for r in q.records)
        assert q.attempts[0]["provider"]=="Test provider" and q.attempts[1]["resolved_model"]==op.JUDGE
    with clock.quota(path) as q: assert len(q.records) == 2
    assert oq.LEDGER.name == ".openrouter_quota.json"


def test_daily_quota_shared_across_models(tmp_path):
    clock = Clock(); t = Transport(); limits = QuotaLimits(tpm=16,tpd=40,rpm=16,rpd=1)
    with clock.quota(tmp_path/"q.json",limits) as q:
        c=q.wrap(t.client());ask(c)
        with pytest.raises(QuotaStop,match="24-hour"): ask(c,op.JUDGE)
        assert len(t.calls) == 1


def test_minute_pacing_does_not_add_to_processing_clock(tmp_path):
    clock = Clock(); limits = QuotaLimits(tpm=16,tpd=40,rpm=1,rpd=20)
    with clock.quota(tmp_path/"q.json",limits) as q:
        q.admit(oq.SHARED_BUCKET,1); q.admit(oq.SHARED_BUCKET,1)
        assert 60<=q.wait_s<61 and q.processing_clock()==100000


@pytest.mark.parametrize("status", [429,503,402])
def test_provider_errors_stop_and_count_failed_request(tmp_path,status):
    t = Transport(error=op.OpenRouterHTTPError(status));clock=Clock()
    with clock.quota(tmp_path/"q.json") as q:
        c=q.wrap(t.client())
        with pytest.raises(QuotaStop,match=str(status)):ask(c)
        with pytest.raises(QuotaStop):ask(c,op.JUDGE)
        assert len(t.calls)==1 and q.attempts[0]["http_status"]==status
        assert q.records[0]["tokens"]==1


def test_interrupted_response_and_transport_failure_stop_without_retry(tmp_path):
    for i,t in enumerate((Transport(response(finish="network_error")),Transport(error=TimeoutError("private")))):
        with Clock().quota(tmp_path/f"q{i}.json") as q:
            c=q.wrap(t.client())
            with pytest.raises(QuotaStop):ask(c)
            assert q.records[0]["tokens"]==1 and len(t.calls)==1
            assert "private" not in q.stop_reason


def test_paid_response_stops_batch(tmp_path):
    o=response();o["usage"]["cost"]=0.01;t=Transport(o)
    with Clock().quota(tmp_path/"q.json") as q:
        with pytest.raises(QuotaStop,match="nonzero cost"):ask(q.wrap(t.client()))
        assert q.records[0]["tokens"]==1


def test_unknown_usage_and_images_count_one_request_each(tmp_path):
    t=Transport(response(json.dumps(obs())))
    with Clock().quota(tmp_path/"q.json") as q:
        c=q.wrap(t.client()); op.make_vision(c,vision_prompt())(image())
        t.res=response(usage=False);ask(c)
        assert [r["tokens"] for r in q.records]==[1,1]
        assert q.attempts[1]["usage_tokens"] is None


def test_other_provider_ledger_rejected(tmp_path):
    clock=Clock();p=tmp_path/"q.json";p.write_text(json.dumps([{"at":clock.t,"model":"nvidia-shared","tokens":100}]))
    with pytest.raises(ValueError,match="bucket"):
        with clock.quota(p):pass
    assert not p.with_suffix(".lock").exists()


def test_runtime_uses_original_components_and_explicit_vision_opt_in(monkeypatch):
    from MantiClone import agent
    seen={}
    rt=NS(load_prompt=lambda name:{"version":"v4","system":"s","user":"u","name":name},
          make_retrieve_fn=lambda *a,**kw:"retriever",default_embedder=lambda:"embedding",text_encoder=lambda:"cliptext",
          tesseract_ocr=lambda:("ocr","tag"),make_claim_judge=lambda c,m,p:seen.update(judge=(c,m,p)) or "judge",
          make_synthesize_fn=lambda c,m,p,**kw:seen.update(synth=(c,m,p,kw)) or "synth",make_fetch_tickets_fn=lambda:"mcp",
          route_documents="router",make_photo_match_fn=lambda conn,**kw:kw,Deps=lambda *a,**kw:NS(args=a,**kw),
          AgentConfig=lambda **kw:kw,build_graph=lambda deps,cfg:seen.update(cfg=cfg) or deps,
          make_client=lambda *_:pytest.fail("old provider used"))
    monkeypatch.setitem(sys.modules,"MantiClone.agent.runtime",rt);monkeypatch.setattr(agent,"runtime",rt,raising=False)
    monkeypatch.setenv("MAINTIDOC_GROQ_VISION","1")
    c=Transport().client();deps,_,model=op.build_agent(None,client=c,mcp=False,photo_clip=True)
    assert model==op.SYNTH and deps.args==("retriever","synth",None) and not deps.cloud_vision
    assert deps.fetch_tickets is None and deps.claim_judge=="judge" and deps.document_router=="router"
    assert deps.match_photo=={"clip_enabled":True} and seen["synth"][1]==op.SYNTH and seen["synth"][3]=={"images":0}
    assert seen["judge"][1]==op.JUDGE and seen["cfg"]["strict_output"]
    monkeypatch.setenv("MAINTIDOC_OPENROUTER_VISION","1")
    deps,_,_=op.build_agent(None,client=c,judge=False,clock=lambda:42)
    assert callable(deps.args[2]) and deps.cloud_vision and deps.claim_judge is None and deps.clock()==42


def test_smoke_validates_strict_json():
    m=load_module("openrouter_smoke_test","scripts/smoke_openrouter.py");t=Transport()
    for model in (op.SYNTH,op.JUDGE): assert m.check(t.client(),model)["status"]=="passed"
    t.res=response('{"answer":"C14","extra":1}')
    with pytest.raises(ValidationError):m.check(t.client(),op.SYNTH)


def test_complex_only_selects_exact_frozen_cases_and_no_mixing(monkeypatch):
    r=load_module("openrouter_runner_test","eval/run_openrouter_benchmark.py");seen={}
    def run(a):
        cases,_=r.read_dataset(a.suite,a.only);seen["ids"]=[c["id"] for c in cases]
        assert all(c["difficulty"]=="complex" for c in cases)
    monkeypatch.setattr(r,"run",run)
    r.main(["--suite","text","--profile","text","--complex-only"])
    assert seen["ids"]==[f"B{i}" for i in range(21,31)]
    with pytest.raises(SystemExit):r.main(["--complex-only","--only","B01"])


def test_full_profile_requires_image_consent(monkeypatch):
    r=load_module("openrouter_runner_test","eval/run_openrouter_benchmark.py")
    monkeypatch.setattr(r,"read_dataset",lambda *_:([],"hash"));monkeypatch.setattr(r,"manifest",lambda:{})
    with pytest.raises(SystemExit) as exc:r.main(["--suite","visual","--profile","full"])
    assert exc.value.code==2


def test_provider_checkpoint_includes_model_quota_thinking_and_no_secrets(tmp_path,monkeypatch):
    r=load_module("openrouter_runner_test","eval/run_openrouter_benchmark.py");monkeypatch.setenv("OPENROUTER_API_KEY","private-token")
    a=NS(suite="text",profile="text",no_judge=False,single_retrieval=False,retrieval_only=False,judge_model=None,timeout=60,pause=0)
    cfg=r.settings(a,["B21"],"hash",{},{});assert cfg["backend"]=="openrouter"
    assert cfg["synthesis_model"]==op.SYNTH and cfg["judge_model"]==op.JUDGE and cfg["vision_model"] is None
    assert cfg["quota"]["requests_per_24h"]==40 and "private-token" not in json.dumps(cfg)
    path=tmp_path/"run";initialize_run(path,cfg,False)
    monkeypatch.setenv("OPENROUTER_REASONING","none")
    with pytest.raises(ValueError,match="resume refused"):initialize_run(path,r.settings(a,["B21"],"hash",{},{}),True)


def test_runner_preserves_completed_rows_and_resumes_interrupted_case(tmp_path,monkeypatch):
    r=load_module("openrouter_runner_test","eval/run_openrouter_benchmark.py");monkeypatch.chdir(tmp_path)
    class Conn:
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def rollback(self):pass
    monkeypatch.setitem(sys.modules,"MantiClone.ingest.load",NS(connect=Conn))
    monkeypatch.setattr(r,"ROOT",tmp_path);monkeypatch.setattr(r,"manifest",lambda:{})
    cases=[dict(id=x,kind="graph",category="text",question="q",expected_status=["answered"]) for x in ["B21","B22","B23"]]
    monkeypatch.setattr(r,"read_dataset",lambda *_:(cases,"hash"));monkeypatch.setattr(r,"live_catalog",lambda *_:([],{},{}))
    monkeypatch.setattr(r,"check_cases",lambda *_:{x["id"]:[] for x in cases})
    monkeypatch.setattr(r,"settings",lambda a,ids,*_:{"backend":"openrouter","case_ids":ids});monkeypatch.setattr(r,"build_runtime",lambda *_:(None,None))
    clock=Clock();monkeypatch.setattr(r,"OpenRouterQuota",lambda:clock.quota(tmp_path/"quota.json"));calls=[];stop=True
    def graph_case(case,*args):
        calls.append(case["id"])
        if case["id"]=="B22" and stop:
            try:args[-1].stop("OpenRouter HTTP 429")
            except QuotaStop:return {"status":"failed","auto_pass":False}
        return {"status":"answered","auto_pass":True}
    monkeypatch.setattr(r,"graph_case",graph_case)
    out=tmp_path/"result";flags=["--suite","text","--profile","text","--complex-only","--out",str(out)]
    r.main(flags);assert json.loads((out/"summary.json").read_text())["recorded"]==1
    assert json.loads((out/"quota_stops.jsonl").read_text())["id"]=="B22"
    stop=False;r.main(flags+["--resume"])
    assert calls==["B21","B22","B22","B23"] and json.loads((out/"summary.json").read_text())["auto_pass"]==3
