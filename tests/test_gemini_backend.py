"""Offline contract tests: fake provider transport, real schema/ledger/runner."""
import base64
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml
from PIL import Image
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gemini_provider import backend as gm
from gemini_provider import quota as gq
from MantiClone.evaluation.benchmark import initialize_run, Meter
from MantiClone.evaluation.quota import QuotaLimits, QuotaStop


@pytest.fixture(autouse=True)
def fixed_env(monkeypatch):
    monkeypatch.setattr(gm, "load_dotenv", lambda *_: None)
    for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_JUDGE_MODEL",
                "GEMINI_HYDROGEN_REASONING", "GEMINI_PROMPT_TOKENS", "GEMINI_MAX_TOKENS",
                "GEMINI_REQUEST_TOKENS", "MAINTIDOC_GEMINI_VISION", "MAINTIDOC_CLIP",
                "MAINTIDOC_CLIP_PHOTO", "MAINTIDOC_ADAPTIVE_RETRIEVAL"):
        monkeypatch.delenv(key, raising=False)


def response(text='{"answer":"C14"}', prompt=100, completion=30, finish="stop"):
    return NS(choices=[NS(message=NS(content=text), finish_reason=finish)],
              usage=NS(prompt_tokens=prompt, completion_tokens=completion,
                       completion_tokens_details=NS(reasoning_tokens=10)))


class Transport:
    def __init__(self, res=None, error=None):
        self.res = res if res is not None else response()
        self.error, self.calls = error, []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return self.res

    def client(self):
        return gm.GeminiCompat(self, gm.GeminiSettings.from_env())


class ProviderError(Exception):
    def __init__(self, status):
        super().__init__("PRIVATE_PROVIDER_BODY")
        self.status_code = status


class Clock:
    def __init__(self): self.t = 100000.0
    def now(self): return self.t
    def sleep(self, secs): self.t += secs
    def quota(self, path, limits=gq.LIMITS):
        return gq.GeminiQuota(path, limits, now=self.now, clock=self.now, sleep=self.sleep)


def ask(client, model=gm.HYDROGEN):
    return client.chat(model=model, messages=[{"role":"user", "content":"Inlet?"}])


def image():
    b = io.BytesIO()
    Image.new("RGBA", (1400, 600), (0,0,0,0)).save(b, "PNG")
    return b.getvalue()


def obs(**kw):
    return {"visible_text":["Front brackets"], "led_colors":[], "alarm_code":None, "equipment_model":None,
            "notes":"Numbered callouts", "readable":True} | kw


def vision_prompt():
    return yaml.safe_load((ROOT / "prompts/visual_analysis_v2.yaml").read_text(encoding="utf-8"))


def test_settings_are_independent_of_groq(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "wrong")
    monkeypatch.setenv("GROQ_MAX_TOKENS", "5")
    monkeypatch.setenv("GROQ_JUDGE_MODEL", "wrong")
    s = gm.GeminiSettings.from_env()
    assert (s.model, s.judge_model, s.hydrogen_reasoning) == (gm.HYDROGEN, gm.FLASH, "medium")
    assert s.budget.prompt_limit == 3500 and s.budget.completion_tokens == 2000
    assert s.budget.report(100)["backend"] == "gemini"
    monkeypatch.setenv("GEMINI_MODEL", gm.FLASH)
    monkeypatch.setenv("GEMINI_MAX_TOKENS", "1000")
    s = gm.GeminiSettings.from_env(judge_model=gm.HYDROGEN)
    assert (s.model, s.judge_model, s.budget.completion_tokens) == (gm.FLASH, gm.HYDROGEN, 1000)


@pytest.mark.parametrize("key,value", [("GEMINI_MODEL", "https://evil.example"),
    ("GEMINI_JUDGE_MODEL", "groq"), ("GEMINI_MAX_TOKENS", "0"),
    ("GEMINI_REQUEST_TOKENS", "500"), ("GEMINI_HYDROGEN_REASONING", "none")])
def test_bad_settings_fail_closed(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(gm.GeminiConfigError):
        gm.GeminiSettings.from_env()


def test_factory_uses_only_gemini_credentials_and_fixed_endpoint(monkeypatch):
    seen = {}
    monkeypatch.setitem(sys.modules, "openai", NS(OpenAI=lambda **kw: seen.update(kw) or Transport()))
    monkeypatch.setenv("GROQ_API_KEY", "not-used")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "not-used-either")
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-token")
    client, model = gm.make_client()
    assert isinstance(client, gm.GeminiCompat) and model == gm.HYDROGEN
    assert seen == {"api_key":"synthetic-token", "base_url":"https://generativelanguage.googleapis.com/v1beta/openai/",
                    "max_retries":0, "timeout":gm.TEXT_TIMEOUT}


@pytest.mark.parametrize("token", ["", "   "])
def test_missing_credentials_never_construct_client(monkeypatch, token):
    monkeypatch.setenv("GEMINI_API_KEY", token)
    monkeypatch.setenv("GROQ_API_KEY", "not-used")
    monkeypatch.setitem(sys.modules, "openai", NS(OpenAI=lambda **kw: pytest.fail("client constructed without key")))
    with pytest.raises(gm.GeminiConfigError): gm.make_client()


def test_prompt_schema_strips_manual_images_and_keeps_usage():
    t = Transport()
    messages = [{"role":"system", "content":"Rules"}, {"role":"user", "content":"Inlet?", "images":[b"private manual image"]}]
    schema = {"type":"object", "properties":{"answer":{"type":"string"}}}
    r = t.client().chat(model=gm.HYDROGEN, messages=messages, format=schema)
    call, = t.calls
    assert call["model"] == gm.HYDROGEN and call["response_format"] == {"type":"json_object"}
    assert call["max_tokens"] == 2000 and call["stream"] is False
    assert call["reasoning_effort"] == "medium" and "extra_body" not in call
    assert "answer" in call["messages"][0]["content"]
    assert all("images" not in m for m in call["messages"]) and messages[1]["images"]
    assert r.message.content == '{"answer":"C14"}' and r.finish_reason == "stop"
    assert r.usage == {"prompt_tokens":100,"completion_tokens":30,"reasoning_tokens":10}


def test_flash_review_uses_low_reasoning_and_output():
    t = Transport(); ask(t.client(), gm.FLASH)
    call, = t.calls
    assert call["max_tokens"] == 2000 and call["reasoning_effort"] == "low"
    assert "max_completion_tokens" not in call and "response_format" not in call


def test_hydrogen_reasoning_off_and_small_budget(monkeypatch):
    monkeypatch.setenv("GEMINI_HYDROGEN_REASONING", "low")
    monkeypatch.setenv("GEMINI_MAX_TOKENS", "200")
    t = Transport(); ask(t.client())
    assert t.calls[0]["max_tokens"] == 200
    assert t.calls[0]["reasoning_effort"] == "low"
    monkeypatch.setenv("GEMINI_HYDROGEN_REASONING", "high")
    ask(t.client())
    assert t.calls[-1]["reasoning_effort"] == "high"


def test_only_final_content_is_returned():
    res = response("")
    res.choices[0].message.reasoning_content = '{"answer":"C14"}'
    t = Transport(res)
    assert ask(t.client()).message.content == ""


def test_reject_oversize_and_implicit_multimodal_without_dispatch():
    t = Transport(); c = t.client()
    with pytest.raises(ValueError):
        c.chat(model=gm.HYDROGEN, messages=[{"role":"user","content":"x"*50000}])
    with pytest.raises(ValueError):
        c.chat(model=gm.FLASH, messages=[{"role":"user","content":[{"type":"image_url"}]}])
    assert t.calls == []


def test_vision_uses_actual_gemini_model_and_sanitized_upload_only():
    t = Transport(response(json.dumps(obs(alarm_code="AL-01", equipment_model="Brocade"))))
    meter = Meter(t.client())
    result = gm.make_vision(meter, vision_prompt())(image())
    assert result["alarm_code"] is None and result["equipment_model"] is None
    call, = t.calls
    assert call["model"] == gm.HYDROGEN == meter.calls[0]["model"]
    assert call["max_tokens"] == 768 and call["timeout"] == gm.VISION_TIMEOUT
    assert call["reasoning_effort"] == "low"
    data = call["messages"][-1]["content"][1]["image_url"]["url"]
    assert data.startswith("data:image/jpeg;base64,")
    with Image.open(io.BytesIO(base64.b64decode(data.split(",",1)[1]))) as im:
        assert im.mode == "RGB" and max(im.size) == 1024


@pytest.mark.parametrize("bad", [obs(extra="not allowed"), obs(led_colors=["laser"]), obs(readable="yes")])
def test_vision_schema_rejects_invalid_observations(bad):
    t = Transport(response(json.dumps(bad)))
    with pytest.raises(ValidationError): gm.make_vision(t.client(), vision_prompt())(image())
    assert len(t.calls) == 1


def test_vision_wrong_model_or_multiple_images_never_sent():
    t = Transport(); c=t.client()
    for model, images in [(gm.FLASH,[b"\xff\xd8x"]), (gm.HYDROGEN,[b"\xff\xd8x"]*2), (gm.HYDROGEN,[b"PNG"])]:
        with pytest.raises(ValueError):
            c.chat(model=model, messages=[{"role":"user","content":"q","images":images}], format={},vision=True)
    assert not t.calls


def test_quota_estimates_images_without_tokenizing_base64():
    request = {"model":gm.HYDROGEN,"max_tokens":768,"messages":[{"role":"user","content":[{"type":"text","text":"q"},
        {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+"A"*100000}}]}]}
    a, img = gq.reservation(request)
    request["messages"][0]["content"][1]["image_url"]["url"] = "data:image/jpeg;base64,A"
    assert img and gq.reservation(request)==(a,True)
    request["messages"][0]["content"] = "q"
    assert gq.reservation(request)[0] == a - gq.IMAGE_QUOTA_ESTIMATE
    request["max_tokens"] = 0
    with pytest.raises(ValueError): gq.reservation(request)


def test_successful_text_usage_reconciled_and_persists_across_models(tmp_path):
    c=Clock(); path=tmp_path/"q.json"; t=Transport()
    with c.quota(path) as q:
        ask(q.wrap(t.client()))
        ask(q.wrap(t.client()), gm.FLASH)
        assert len(q.records)==2 and {r["model"] for r in q.records}=={gm.HYDROGEN, gm.FLASH}
        assert q.records[0]["tokens"] < q.attempts[0]["reserved_tokens"]
        assert q.attempts[1]["usage_tokens"]==130
    with c.quota(path) as q:
        assert len(q.records)==2
    assert gq.LEDGER.name==".gemini_quota.json"


def test_per_model_daily_allowance_persists_and_keeps_models_separate(tmp_path):
    c=Clock();t=Transport(response(prompt=1000,completion=1000));path=tmp_path/"q.json"
    limits=QuotaLimits(tpm=200000,tpd=3600000,rpm=4,rpd=1)
    with c.quota(path, limits) as q:
        client=q.wrap(t.client())
        ask(client,gm.HYDROGEN)
        ask(client,gm.FLASH)
        with pytest.raises(QuotaStop): ask(client,gm.HYDROGEN)
        assert q.stop_reason and len(t.calls)==2
    with c.quota(path, limits) as q:
        with pytest.raises(QuotaStop): ask(q.wrap(t.client()),gm.FLASH)
    assert len(json.loads(path.read_text()))==2


def test_vision_shares_hydrogen_request_cap(tmp_path):
    c=Clock();t=Transport(response(json.dumps(obs())))
    with c.quota(tmp_path/"q.json", QuotaLimits(tpm=200000,tpd=3600000,rpm=4,rpd=1)) as q:
        client=q.wrap(t.client())
        gm.make_vision(client,vision_prompt())(image())
        with pytest.raises(QuotaStop): ask(client,gm.HYDROGEN)
        assert len(t.calls)==1


def test_four_requests_per_minute_paced_and_other_model_independent(tmp_path):
    c=Clock();t=Transport()
    with c.quota(tmp_path/"q.json") as q:
        client=q.wrap(t.client())
        for _ in range(4): ask(client)
        ask(client,gm.FLASH)
        assert q.wait_s==0
        ask(client)
        assert 60 <= q.wait_s < 61 and q.processing_clock()==100000


@pytest.mark.parametrize("status", [429,400,401,402,403,500])
def test_provider_errors_stop_without_retry_or_subsequent_requests(tmp_path,status):
    t=Transport(error=ProviderError(status));c=Clock()
    with c.quota(tmp_path/"q.json") as q:
        client=q.wrap(t.client())
        with pytest.raises(QuotaStop,match=str(status)): ask(client)
        with pytest.raises(QuotaStop): ask(client,gm.FLASH)
        assert len(t.calls)==1 and len(q.records)==1
        assert q.attempts[0]["http_status"]==status and "PRIVATE" not in json.dumps(q.attempts)


def test_vision_and_missing_usage_retain_reservation(tmp_path):
    c=Clock();t=Transport(response(json.dumps(obs())))
    with c.quota(tmp_path/"q.json") as q:
        gm.make_vision(q.wrap(t.client()),vision_prompt())(image())
        assert q.records[0]["tokens"] >= q.attempts[0]["reserved_tokens"]
        t.res.usage=None
        ask(q.wrap(t.client()))
        assert q.records[1]["tokens"] == q.attempts[1]["reserved_tokens"]


def test_groq_ledger_cannot_be_used_as_gemini_ledger(tmp_path):
    path=tmp_path/"q.json";c=Clock()
    path.write_text(json.dumps([{"model":"openai/gpt-oss-120b","at":c.t,"tokens":100}]))
    with pytest.raises(ValueError,match="bucket"):
        with c.quota(path): pass
    assert not path.with_suffix(".lock").exists()


def test_runtime_wires_original_graph_and_independent_image_opt_in(monkeypatch):
    from MantiClone import agent
    seen={}
    def retrieve(conn,embed,**kw): return "retriever"
    rt=NS(load_prompt=lambda name:{"version":"v4","system":"s","user":"u","name":name},
          make_retrieve_fn=retrieve, default_embedder=lambda:"embedding", text_encoder=lambda:"cliptext",
          tesseract_ocr=lambda:("ocr","tag"), make_claim_judge=lambda c,m,p:seen.update(judge=(c,m,p)) or "judge",
          make_synthesize_fn=lambda c,m,p,**kw:seen.update(synth=(c,m,p,kw)) or "synth",
          make_fetch_tickets_fn=lambda:"mcp", route_documents="router", make_photo_match_fn=lambda conn,**kw:kw,
          Deps=lambda *a,**kw:NS(args=a,**kw), AgentConfig=lambda **kw:kw,
          build_graph=lambda deps,cfg:seen.update(cfg=cfg) or deps,
          make_client=lambda *_:pytest.fail("old provider used"))
    monkeypatch.setitem(sys.modules,"MantiClone.agent.runtime",rt)
    monkeypatch.setattr(agent,"runtime",rt,raising=False)
    monkeypatch.setenv("MAINTIDOC_GROQ_VISION","1")
    s=gm.GeminiSettings.from_env(); client=Transport().client()
    deps,_,model=gm.build_agent(None,settings=s,client=client,mcp=False,photo_clip=True)
    assert model==gm.HYDROGEN and deps.args==( "retriever", "synth", None)
    assert not deps.cloud_vision and deps.fetch_tickets is None and deps.claim_judge=="judge"
    assert deps.document_router=="router" and deps.match_photo=={"clip_enabled":True}
    assert seen["judge"][1]==gm.FLASH and seen["synth"][3]=={"images":0}
    assert seen["cfg"]["strict_output"] and seen["cfg"]["adaptive_retrieval"]
    monkeypatch.setenv("MAINTIDOC_GEMINI_VISION","1")
    deps,_,_=gm.build_agent(None,settings=s,client=client,judge=False,mcp=True,clock=lambda:42)
    assert callable(deps.args[2]) and deps.cloud_vision and deps.claim_judge is None
    assert deps.fetch_tickets=="mcp" and deps.clock()==42


def runner():
    import importlib.util
    sys.path.insert(0,str(ROOT/"eval"))
    spec=importlib.util.spec_from_file_location("gemini_runner_test",ROOT/"eval/run_gemini_benchmark.py")
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    return r


def test_gemini_checkpoint_is_provider_specific_and_secret_free(tmp_path,monkeypatch):
    r=runner(); monkeypatch.setenv("GEMINI_API_KEY","private-nv-token")
    a=NS(suite="text",profile="text",no_judge=False,single_retrieval=False,retrieval_only=False,judge_model=None,timeout=60,pause=0)
    cfg=r.settings(a,["B01"],"data",{},{});
    assert cfg["backend"]=="gemini" and cfg["synthesis_model"]==gm.HYDROGEN and cfg["judge_model"]==gm.FLASH
    assert cfg["quota"]["requests_per_24h"]==18 and "private-nv-token" not in json.dumps(cfg)
    directory=tmp_path/"run"; initialize_run(directory,cfg,False)
    with pytest.raises(ValueError,match="resume refused"):
        initialize_run(directory,{**cfg,"backend":"groq"},True)
    monkeypatch.setenv("GEMINI_HYDROGEN_REASONING","high")
    with pytest.raises(ValueError,match="resume refused"):
        initialize_run(directory,r.settings(a,["B01"],"data",{},{}),True)


def test_runner_requires_explicit_cloud_image_permission():
    r=runner()
    # Gate before any PDF/db/transport work.
    r.read_dataset=lambda *_:([],"hash");r.manifest=lambda:{}
    with pytest.raises(SystemExit) as ex:
        r.main(["--suite","visual","--profile","full"])
    assert ex.value.code==2


def test_runner_quota_stop_and_resume_preserve_completed_rows(tmp_path,monkeypatch):
    r=runner();monkeypatch.chdir(tmp_path)
    class Conn:
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def rollback(self):pass
    monkeypatch.setitem(sys.modules,"MantiClone.ingest.load",NS(connect=Conn))
    monkeypatch.setattr(r,"ROOT",tmp_path)
    monkeypatch.setattr(r,"manifest",lambda:{})
    cases=[dict(id=x,kind="graph",category="text",question="q",expected_status=["answered"]) for x in ["B01","B02","B03"]]
    monkeypatch.setattr(r,"read_dataset",lambda *_:(cases,"hash"))
    monkeypatch.setattr(r,"live_catalog",lambda *_:([],{},{}))
    monkeypatch.setattr(r,"check_cases",lambda *_:{x["id"]:[] for x in cases})
    monkeypatch.setattr(r,"settings",lambda a,ids,*_:{"backend":"gemini","case_ids":ids})
    monkeypatch.setattr(r,"build_runtime",lambda *_:(None,None))
    c=Clock();monkeypatch.setattr(r,"GeminiQuota",lambda:c.quota(tmp_path/"gemini_quota.json"))
    calls=[];stop=True
    def graph_case(case,*args):
        calls.append(case["id"])
        if case["id"]=="B02" and stop:
            try:args[-1].stop("Gemini provider returned HTTP 429")
            except QuotaStop:return {"status":"failed","auto_pass":False}
        return {"status":"answered","auto_pass":True}
    monkeypatch.setattr(r,"graph_case",graph_case)
    out=tmp_path/"result"; flags=["--suite","text","--profile","text","--out",str(out)]
    r.main(flags)
    assert json.loads((out/"summary.json").read_text())["recorded"]==1
    assert json.loads((out/"quota_stops.jsonl").read_text())["id"]=="B02"
    stop=False;r.main(flags+["--resume"])
    assert calls==["B01","B02","B02","B03"]
    assert json.loads((out/"summary.json").read_text())["auto_pass"]==3


def test_smoke_uses_only_synthetic_structured_probe():
    import importlib.util
    spec=importlib.util.spec_from_file_location("gemini_smoke",ROOT/"scripts/smoke_gemini.py")
    smoke=importlib.util.module_from_spec(spec);spec.loader.exec_module(smoke)
    t=Transport();result=smoke.check(t.client(),gm.HYDROGEN)
    assert result["status"]=="passed" and result["model"]==gm.HYDROGEN
    assert len(t.calls)==1 and "C14" in t.calls[0]["messages"][-1]["content"]
    t.res=response('{"answer":"wrong"}')
    with pytest.raises(ValueError):smoke.check(t.client(),gm.FLASH)


def test_real_openai_sdk_serialization_without_network():
    openai=pytest.importorskip("openai")
    httpx=pytest.importorskip("httpx")
    seen=[]
    def handler(request):
        payload=json.loads(request.content);seen.append(payload)
        assert request.url.path=="/v1beta/openai/chat/completions"
        assert request.headers["Authorization"]=="Bearer synthetic-token"
        return httpx.Response(200,json={"id":"mock","object":"chat.completion","created":1,"model":payload["model"],
            "choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"{\"answer\":\"C14\"}"}}],
            "usage":{"prompt_tokens":100,"completion_tokens":30,"total_tokens":130}})
    with openai.OpenAI(api_key="synthetic-token",base_url=gm.BASE_URL,
                       max_retries=0,http_client=httpx.Client(transport=httpx.MockTransport(handler))) as sdk:
        c=gm.GeminiCompat(sdk,gm.GeminiSettings.from_env())
        for model in (gm.HYDROGEN,gm.FLASH):
            r=c.chat(model=model,messages=[{"role":"user","content":"Return JSON"}],format={"type":"object"})
            assert r.usage["prompt_tokens"]==100 and r.finish_reason=="stop"
    assert all(p["max_tokens"]==2000 and p["response_format"]=={"type":"json_object"} and p["stream"] is False for p in seen)
    assert seen[0]["reasoning_effort"]=="medium" and seen[1]["reasoning_effort"]=="low"


def test_transport_failure_and_empty_choices_preserve_pending_case(tmp_path):
    c = Clock()
    for i, t in enumerate((Transport(error=TimeoutError("PRIVATE")), Transport(NS(choices=[], usage=None)))):
        with c.quota(tmp_path/f"q{i}.json") as q:
            client = q.wrap(t.client())
            with pytest.raises(QuotaStop): ask(client)
            with pytest.raises(QuotaStop): ask(client, gm.FLASH)
            assert len(t.calls)==1 and q.records[0]["tokens"]==q.attempts[0]["reserved_tokens"]
            assert "PRIVATE" not in q.stop_reason


def test_other_provider_ledgers_rejected(tmp_path):
    path = tmp_path/"q.json"; c=Clock()
    path.write_text(json.dumps([{"model":"cloudflare-shared", "at":c.t, "tokens":100}]))
    with pytest.raises(ValueError, match="bucket"):
        with c.quota(path): pass
    assert not path.with_suffix(".lock").exists()


def test_full_profile_fingerprint_records_actual_vision_model():
    r=runner()
    a=NS(suite="visual",profile="full",no_judge=False,single_retrieval=False,retrieval_only=False,judge_model=None,timeout=60,pause=0)
    cfg=r.settings(a,["V01-1"],"hash",{}, {})
    assert cfg["vision_model"]==gm.HYDROGEN and cfg["schema_mode"]==gm.SCHEMA_MODE
    assert cfg["request_timeout_s"]=={"text":gm.TEXT_TIMEOUT,"vision":gm.VISION_TIMEOUT}


def test_complex_only_selects_frozen_b21_to_b30(monkeypatch):
    r=runner();seen={}
    def run(a):
        cases,_=r.read_dataset(a.suite,a.only)
        seen["ids"]=[c["id"] for c in cases]
        assert all(c["difficulty"]=="complex" for c in cases)
    monkeypatch.setattr(r,"run",run)
    r.main(["--suite","text","--complex-only","--profile","text"])
    assert seen["ids"]==[f"B{i}" for i in range(21,31)]
    with pytest.raises(SystemExit): r.main(["--suite","visual","--complex-only"])
    with pytest.raises(SystemExit): r.main(["--complex-only","--only","B01"])
