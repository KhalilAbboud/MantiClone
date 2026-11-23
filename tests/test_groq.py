"""The Groq backend (added in commit 49eabe2): client factory, the ollama-shaped shim, the page's selector."""
import sys
from types import SimpleNamespace

import pytest

from MantiClone.agent import runtime
from MantiClone.agent.groq_compat import GroqCompat
from MantiClone.agent.timing import TimedClient


class FakeOpenAI:
    created = []

    def __init__(self, api_key, base_url):
        self.api_key, self.base_url, self.calls = api_key, base_url, []
        FakeOpenAI.created.append(self)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"status": "answered"}'))])


@pytest.fixture
def groq_env(monkeypatch):
    FakeOpenAI.created = []
    monkeypatch.setattr(runtime, "load_dotenv", lambda: None)
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    for var in ("GROQ_API_KEY", "GROQ_MODEL", "VLM_MODEL", "OLLAMA_HOST"):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_groq_client_uses_the_key_the_groq_endpoint_and_the_default_model(groq_env):
    groq_env.setenv("GROQ_API_KEY", "gsk_test_key")
    client, model = runtime.make_client("groq")
    oai = FakeOpenAI.created[0]
    assert isinstance(client, GroqCompat) and model == "openai/gpt-oss-120b"
    assert oai.api_key == "gsk_test_key" and oai.base_url == "https://api.groq.com/openai/v1"


def test_the_groq_model_can_be_changed_in_the_environment(groq_env):
    groq_env.setenv("GROQ_API_KEY", "k")
    groq_env.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    assert runtime.make_client("groq")[1] == "llama-3.3-70b-versatile"


@pytest.mark.parametrize("key", [None, ""])
def test_a_missing_key_is_refused_before_any_request(groq_env, key):
    if key is not None:
        groq_env.setenv("GROQ_API_KEY", key)
    with pytest.raises(EnvironmentError, match="GROQ_API_KEY"):
        runtime.make_client("groq")
    assert FakeOpenAI.created == []


def test_a_missing_openai_package_says_what_to_install(groq_env):
    groq_env.setitem(sys.modules, "openai", None)  # makes `from openai import OpenAI` raise ImportError
    groq_env.setenv("GROQ_API_KEY", "k")
    with pytest.raises(ImportError, match="uv add openai"):
        runtime.make_client("groq")


def test_the_default_backend_is_still_local_ollama(groq_env):
    client, model = runtime.make_client()
    assert isinstance(client, TimedClient) and model == "qwen3-vl:4b-instruct" and FakeOpenAI.created == []
    assert runtime.make_client(backend="ollama")[1] == "qwen3-vl:4b-instruct"


def test_the_shim_forwards_model_messages_and_temperature_zero_and_answers_like_ollama():
    oai = FakeOpenAI("k", "u")
    msgs = [{"role": "user", "content": "q"}]
    res = GroqCompat(oai).chat(model="m", messages=msgs, format={"type": "object"}, options={"num_ctx": 4096}, think=False)
    assert oai.calls == [{"model": "m", "messages": msgs, "temperature": 0}]
    assert res.message.content == '{"status": "answered"}'


def test_the_backend_is_passed_down_to_the_agent(monkeypatch, tmp_path):
    import contextlib

    from MantiClone.agent import app_support as s
    from MantiClone.agent.audit import AuditLog
    from MantiClone.generation.schema import AnswerOut
    out = {"final": AnswerOut(status="insufficient_evidence", answer="x"), "trace": [], "llm_calls": 0, "evidence": []}
    seen = {}
    monkeypatch.setattr(s, "connect", lambda: contextlib.nullcontext("conn"))
    monkeypatch.setattr(s, "build_agent", lambda conn, t, judge=True, backend="ollama": seen.update(backend=backend) or ("g", {"version": "v3"}, "m"))
    monkeypatch.setattr(s, "run_agent", lambda *a, **k: out)
    audit = AuditLog(tmp_path / "a.jsonl")
    s.run_request("q", {"id": "u", "groups": ["maintenance"]}, audit)
    assert seen == {"backend": "ollama"}
    s.run_request("q", {"id": "u", "groups": ["maintenance"]}, audit, backend="groq")
    assert seen == {"backend": "groq"}


def test_build_agent_passes_the_backend_to_make_client(monkeypatch):
    monkeypatch.chdir(__import__("pathlib").Path(__file__).parent.parent)
    seen = []
    monkeypatch.setattr(runtime, "make_client", lambda backend="ollama": seen.append(backend) or (object(), "m"))
    monkeypatch.setattr(runtime, "default_embedder", lambda: None)
    monkeypatch.setattr(runtime, "make_retrieve_fn", lambda conn, emb, **kw: (lambda q, g: []))
    monkeypatch.setattr(runtime, "make_fetch_tickets_fn", lambda: (lambda eq, user: []))
    runtime.build_agent(None)
    runtime.build_agent(None, backend="groq")
    assert seen == ["ollama", "groq"]
