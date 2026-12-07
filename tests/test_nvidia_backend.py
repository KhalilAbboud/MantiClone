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
from nvidia_provider import backend as nv
from nvidia_provider import quota as nq
from MantiClone.evaluation.benchmark import initialize_run, Meter
from MantiClone.evaluation.quota import QuotaLimits, QuotaStop


@pytest.fixture(autouse=True)
def fixed_env(monkeypatch):
    monkeypatch.setattr(nv, "load_dotenv", lambda *_: None)
    for key in ("NVIDIA_API_KEY", "NVIDIA_MODEL", "NVIDIA_JUDGE_MODEL",
                "NVIDIA_ULTRA_REASONING", "NVIDIA_PROMPT_TOKENS", "NVIDIA_MAX_TOKENS",
                "NVIDIA_REQUEST_TOKENS", "MAINTIDOC_NVIDIA_VISION", "MAINTIDOC_CLIP",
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
        return nv.NvidiaCompat(self, nv.NvidiaSettings.from_env())


class ProviderError(Exception):
    def __init__(self, status):
        super().__init__("PRIVATE_PROVIDER_BODY")
        self.status_code = status


class Clock:
    def __init__(self): self.t = 100000.0
    def now(self): return self.t
    def sleep(self, secs): self.t += secs
    def quota(self, path, limits=nq.LIMITS):
        return nq.NvidiaQuota(path, limits, now=self.now, clock=self.now, sleep=self.sleep)


def ask(client, model=nv.ULTRA):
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
    s = nv.NvidiaSettings.from_env()
    assert (s.model, s.judge_model, s.ultra_reasoning) == (nv.ULTRA, nv.LIGHTNING, "medium")
    assert s.budget.prompt_limit == 3500 and s.budget.completion_tokens == 2000
    assert s.budget.report(100)["backend"] == "nvidia"
    monkeypatch.setenv("NVIDIA_MODEL", nv.SUPER_VL)
    monkeypatch.setenv("NVIDIA_MAX_TOKENS", "1000")
    s = nv.NvidiaSettings.from_env(judge_model=nv.ULTRA)
    assert (s.model, s.judge_model, s.budget.completion_tokens) == (nv.SUPER_VL, nv.ULTRA, 1000)


@pytest.mark.parametrize("key,value", [("NVIDIA_MODEL", "https://evil.example"),
    ("NVIDIA_JUDGE_MODEL", "groq"), ("NVIDIA_MAX_TOKENS", "0"),
    ("NVIDIA_REQUEST_TOKENS", "500"), ("NVIDIA_ULTRA_REASONING", "low")])
def test_bad_settings_fail_closed(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(nv.NvidiaConfigError):
        nv.NvidiaSettings.from_env()


def test_factory_uses_only_nvidia_credentials_and_fixed_endpoint(monkeypatch):
    seen = {}
    monkeypatch.setitem(sys.modules, "openai", NS(OpenAI=lambda **kw: seen.update(kw) or Transport()))
    monkeypatch.setenv("GROQ_API_KEY", "not-used")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "not-used-either")
    monkeypatch.setenv("NVIDIA_API_KEY", "synthetic-token")
    client, model = nv.make_client()
    assert isinstance(client, nv.NvidiaCompat) and model == nv.ULTRA
    assert seen == {"api_key":"synthetic-token", "base_url":"https://integrate.api.nvidia.com/v1",
                    "max_retries":0, "timeout":nv.TEXT_TIMEOUT}


@pytest.mark.parametrize("token", ["", "   "])
def test_missing_credentials_never_construct_client(monkeypatch, token):
    monkeypatch.setenv("NVIDIA_API_KEY", token)
    monkeypatch.setenv("GROQ_API_KEY", "not-used")
    monkeypatch.setitem(sys.modules, "openai", NS(OpenAI=lambda **kw: pytest.fail("client constructed without key")))
    with pytest.raises(nv.NvidiaConfigError): nv.make_client()


def test_prompt_schema_strips_manual_images_and_keeps_usage():
    t = Transport()
    messages = [{"role":"system", "content":"Rules"}, {"role":"user", "content":"Inlet?", "images":[b"private manual image"]}]
    schema = {"type":"object", "properties":{"answer":{"type":"string"}}}
    r = t.client().chat(model=nv.ULTRA, messages=messages, format=schema)
    call, = t.calls
    assert call["model"] == nv.ULTRA and "response_format" not in call
    assert call["max_tokens"] == 2000 and call["stream"] is False
    assert call["extra_body"] == {"chat_template_kwargs":{"enable_thinking":True,"medium_effort":True},"reasoning_budget":768}
    assert "answer" in call["messages"][0]["content"]
    assert all("images" not in m for m in call["messages"]) and messages[1]["images"]
    assert r.message.content == '{"answer":"C14"}' and r.finish_reason == "stop"
    assert r.usage == {"prompt_tokens":100,"completion_tokens":30,"reasoning_tokens":10}


def test_lightning_review_uses_bounded_reasoning_and_output():
    t = Transport(); ask(t.client(), nv.LIGHTNING)
    call, = t.calls
    assert call["max_tokens"] == 2000 and call["extra_body"] == {"chat_template_kwargs":{"enable_thinking":True},"reasoning_budget":512}
    assert "max_completion_tokens" not in call and "response_format" not in call


def test_ultra_reasoning_off_and_small_budget(monkeypatch):
    monkeypatch.setenv("NVIDIA_ULTRA_REASONING", "none")
    monkeypatch.setenv("NVIDIA_MAX_TOKENS", "200")
    t = Transport(); ask(t.client())
    assert t.calls[0]["max_tokens"] == 200
    assert t.calls[0]["extra_body"] == {"chat_template_kwargs":{"enable_thinking":False}}
    monkeypatch.setenv("NVIDIA_ULTRA_REASONING", "high")
    ask(t.client())
    assert t.calls[-1]["extra_body"] == {"chat_template_kwargs":{"enable_thinking":True},"reasoning_budget":100}


def test_only_final_content_is_returned():
    res = response("")
    res.choices[0].message.reasoning_content = '{"answer":"C14"}'
    t = Transport(res)
    assert ask(t.client()).message.content == ""


def test_reject_oversize_and_implicit_multimodal_without_dispatch():
    t = Transport(); c = t.client()
    with pytest.raises(ValueError):
        c.chat(model=nv.ULTRA, messages=[{"role":"user","content":"x"*50000}])
    with pytest.raises(ValueError):
        c.chat(model=nv.LIGHTNING, messages=[{"role":"user","content":[{"type":"image_url"}]}])
    assert t.calls == []


def test_vision_uses_actual_nvidia_model_and_sanitized_upload_only():
    t = Transport(response(json.dumps(obs(alarm_code="AL-01", equipment_model="Brocade"))))
    meter = Meter(t.client())
    result = nv.make_vision(meter, vision_prompt())(image())
    assert result["alarm_code"] is None and result["equipment_model"] is None
    call, = t.calls
    assert call["model"] == nv.SUPER_VL == meter.calls[0]["model"]
    assert call["max_tokens"] == 768 and call["timeout"] == nv.VISION_TIMEOUT
    assert call["extra_body"] == {"chat_template_kwargs":{"enable_thinking":False}}
    data = call["messages"][-1]["content"][1]["image_url"]["url"]
    assert data.startswith("data:image/jpeg;base64,")
    with Image.open(io.BytesIO(base64.b64decode(data.split(",",1)[1]))) as im:
        assert im.mode == "RGB" and max(im.size) == 1024


@pytest.mark.parametrize("bad", [obs(extra="not allowed"), obs(led_colors=["laser"]), obs(readable="yes")])
def test_vision_schema_rejects_invalid_observations(bad):
    t = Transport(response(json.dumps(bad)))
    with pytest.raises(ValidationError): nv.make_vision(t.client(), vision_prompt())(image())
    assert len(t.calls) == 1


def test_vision_wrong_model_or_multiple_images_never_sent():
    t = Transport(); c=t.client()
    for model, images in [(nv.ULTRA,[b"\xff\xd8x"]), (nv.SUPER_VL,[b"\xff\xd8x"]*2), (nv.SUPER_VL,[b"PNG"])]:
        with pytest.raises(ValueError):
            c.chat(model=model, messages=[{"role":"user","content":"q","images":images}], format={},vision=True)
    assert not t.calls


def test_quota_estimates_images_without_tokenizing_base64():
    request = {"model":nv.SUPER_VL,"max_tokens":768,"messages":[{"role":"user","content":[{"type":"text","text":"q"},
        {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+"A"*100000}}]}]}
    a, img = nq.reservation(request)
    request["messages"][0]["content"][1]["image_url"]["url"] = "data:image/jpeg;base64,A"
    assert img and nq.reservation(request)==(a,True)
    request["messages"][0]["content"] = "q"
    assert nq.reservation(request)[0] == a - nq.IMAGE_QUOTA_ESTIMATE
    request["max_tokens"] = 0
    with pytest.raises(ValueError): nq.reservation(request)


def test_successful_text_usage_reconciled_and_persists_across_models(tmp_path):
    c=Clock(); path=tmp_path/"q.json"; t=Transport()
    with c.quota(path) as q:
        ask(q.wrap(t.client()))
        ask(q.wrap(t.client()), nv.LIGHTNING)
        assert len(q.records)==2 and {r["model"] for r in q.records}=={nq.SHARED_BUCKET}
        assert q.records[0]["tokens"] < q.attempts[0]["reserved_tokens"]
        assert q.attempts[1]["usage_tokens"]==130
    with c.quota(path) as q:
        assert len(q.records)==2
    assert nq.LEDGER.name==".nvidia_quota.json"


def test_shared_daily_allowance_blocks_different_model_before_send(tmp_path):
    c=Clock();t=Transport(response(prompt=1000,completion=1000));path=tmp_path/"q.json"
    with c.quota(path, QuotaLimits(tpm=5000,tpd=4000,rpm=20,rpd=50)) as q:
        ask(q.wrap(t.client()),nv.ULTRA)
        with pytest.raises(QuotaStop): ask(q.wrap(t.client()),nv.LIGHTNING)
        assert q.stop_reason and len(t.calls)==1
    assert len(json.loads(path.read_text()))==1


@pytest.mark.parametrize("status", [429,400,401,402,403,500])
def test_provider_errors_stop_without_retry_or_subsequent_requests(tmp_path,status):
    t=Transport(error=ProviderError(status));c=Clock()
    with c.quota(tmp_path/"q.json") as q:
        client=q.wrap(t.client())
        with pytest.raises(QuotaStop,match=str(status)): ask(client)
        with pytest.raises(QuotaStop): ask(client,nv.LIGHTNING)
        assert len(t.calls)==1 and len(q.records)==1
        assert q.attempts[0]["http_status"]==status and "PRIVATE" not in json.dumps(q.attempts)


def test_vision_and_missing_usage_retain_reservation(tmp_path):
    c=Clock();t=Transport(response(json.dumps(obs())))
    with c.quota(tmp_path/"q.json") as q:
        nv.make_vision(q.wrap(t.client()),vision_prompt())(image())
        assert q.records[0]["tokens"] >= q.attempts[0]["reserved_tokens"]
        t.res.usage=None
        ask(q.wrap(t.client()))
        assert q.records[1]["tokens"] == q.attempts[1]["reserved_tokens"]


def test_groq_ledger_cannot_be_used_as_nvidia_ledger(tmp_path):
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
    s=nv.NvidiaSettings.from_env(); client=Transport().client()
    deps,_,model=nv.build_agent(None,settings=s,client=client,mcp=False,photo_clip=True)
    assert model==nv.ULTRA and deps.args==( "retriever", "synth", None)
    assert not deps.cloud_vision and deps.fetch_tickets is None and deps.claim_judge=="judge"
    assert deps.document_router=="router" and deps.match_photo=={"clip_enabled":True}
    assert seen["judge"][1]==nv.LIGHTNING and seen["synth"][3]=={"images":0}
    assert seen["cfg"]["strict_output"] and seen["cfg"]["adaptive_retrieval"]
    monkeypatch.setenv("MAINTIDOC_NVIDIA_VISION","1")
    deps,_,_=nv.build_agent(None,settings=s,client=client,judge=False,mcp=True,clock=lambda:42)
    assert callable(deps.args[2]) and deps.cloud_vision and deps.claim_judge is None
    assert deps.fetch_tickets=="mcp" and deps.clock()==42


def runner():
    import importlib.util
    sys.path.insert(0,str(ROOT/"eval"))
    spec=importlib.util.spec_from_file_location("nvidia_runner_test",ROOT/"eval/run_nvidia_benchmark.py")
    r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    return r


def test_nvidia_checkpoint_is_provider_specific_and_secret_free(tmp_path,monkeypatch):
    r=runner(); monkeypatch.setenv("NVIDIA_API_KEY","private-nv-token")
    a=NS(suite="text",profile="text",no_judge=False,single_retrieval=False,retrieval_only=False,judge_model=None,timeout=60,pause=0)
    cfg=r.settings(a,["B01"],"data",{},{});
    assert cfg["backend"]=="nvidia" and cfg["synthesis_model"]==nv.ULTRA and cfg["judge_model"]==nv.LIGHTNING
    assert cfg["quota"]["tokens_per_24h"]==300000 and "private-nv-token" not in json.dumps(cfg)
    directory=tmp_path/"run"; initialize_run(directory,cfg,False)
    with pytest.raises(ValueError,match="resume refused"):
        initialize_run(directory,{**cfg,"backend":"groq"},True)
    monkeypatch.setenv("NVIDIA_ULTRA_REASONING","high")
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
    monkeypatch.setattr(r,"settings",lambda a,ids,*_:{"backend":"nvidia","case_ids":ids})
    monkeypatch.setattr(r,"build_runtime",lambda *_:(None,None))
    c=Clock();monkeypatch.setattr(r,"NvidiaQuota",lambda:c.quota(tmp_path/"nv_quota.json"))
    calls=[];stop=True
    def graph_case(case,*args):
        calls.append(case["id"])
        if case["id"]=="B02" and stop:
            try:args[-1].stop("Nvidia provider returned HTTP 429")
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
    spec=importlib.util.spec_from_file_location("cf_smoke",ROOT/"scripts/smoke_nvidia.py")
    smoke=importlib.util.module_from_spec(spec);spec.loader.exec_module(smoke)
    t=Transport();result=smoke.check(t.client(),nv.ULTRA)
    assert result["status"]=="passed" and result["model"]==nv.ULTRA
    assert len(t.calls)==1 and "C14" in t.calls[0]["messages"][-1]["content"]
    t.res=response('{"answer":"wrong"}')
    with pytest.raises(ValueError):smoke.check(t.client(),nv.LIGHTNING)


def test_real_openai_sdk_serialization_without_network():
    openai=pytest.importorskip("openai")
    httpx=pytest.importorskip("httpx")
    seen=[]
    def handler(request):
        payload=json.loads(request.content);seen.append(payload)
        assert request.url.path=="/v1/chat/completions"
        assert request.headers["Authorization"]=="Bearer synthetic-token"
        return httpx.Response(200,json={"id":"mock","object":"chat.completion","created":1,"model":payload["model"],
            "choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"{\"answer\":\"C14\"}"}}],
            "usage":{"prompt_tokens":100,"completion_tokens":30,"total_tokens":130}})
    with openai.OpenAI(api_key="synthetic-token",base_url=nv.BASE_URL,
                       max_retries=0,http_client=httpx.Client(transport=httpx.MockTransport(handler))) as sdk:
        c=nv.NvidiaCompat(sdk,nv.NvidiaSettings.from_env())
        for model in (nv.ULTRA,nv.LIGHTNING):
            r=c.chat(model=model,messages=[{"role":"user","content":"Return JSON"}],format={"type":"object"})
            assert r.usage["prompt_tokens"]==100 and r.finish_reason=="stop"
    assert all(p["max_tokens"]==2000 and "response_format" not in p and p["stream"] is False for p in seen)
    assert seen[0]["reasoning_budget"]==768 and seen[1]["reasoning_budget"]==512


def test_transport_failure_and_empty_choices_preserve_pending_case(tmp_path):
    c = Clock()
    for i, t in enumerate((Transport(error=TimeoutError("PRIVATE")), Transport(NS(choices=[], usage=None)))):
        with c.quota(tmp_path/f"q{i}.json") as q:
            client = q.wrap(t.client())
            with pytest.raises(QuotaStop): ask(client)
            with pytest.raises(QuotaStop): ask(client, nv.LIGHTNING)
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
    assert cfg["vision_model"]==nv.SUPER_VL and cfg["schema_mode"]==nv.SCHEMA_MODE
    assert cfg["request_timeout_s"]=={"text":nv.TEXT_TIMEOUT,"vision":nv.VISION_TIMEOUT}
