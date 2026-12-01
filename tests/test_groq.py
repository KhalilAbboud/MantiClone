"""The Groq backend (added in commit 49eabe2): client factory, the ollama-shaped shim, the page's selector."""
import sys
from types import SimpleNamespace

import pytest

from MantiClone.agent import runtime
from MantiClone.agent.groq_compat import GroqCompat
from MantiClone.agent.timing import TimedClient


class FakeOpenAI:
    created = []

    def __init__(self, api_key, base_url, **kw):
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
    with pytest.raises(runtime.ConfigError, match="GROQ_API_KEY n'est pas défini"):
        runtime.make_client("groq")
    assert FakeOpenAI.created == []


def test_a_missing_openai_package_says_what_to_install(groq_env):
    groq_env.setitem(sys.modules, "openai", None)  # makes `from openai import OpenAI` raise ImportError
    groq_env.setenv("GROQ_API_KEY", "k")
    with pytest.raises(runtime.ConfigError, match="uv add openai"):
        runtime.make_client("groq")


def test_a_setup_error_is_still_an_os_error_for_existing_handlers():
    assert issubclass(runtime.ConfigError, EnvironmentError)


def test_the_default_backend_is_still_local_ollama(groq_env):
    client, model = runtime.make_client()
    assert isinstance(client, TimedClient) and model == "qwen3-vl:4b-instruct" and FakeOpenAI.created == []
    assert runtime.make_client(backend="ollama")[1] == "qwen3-vl:4b-instruct"


def test_the_shim_forwards_model_messages_and_temperature_zero_and_answers_like_ollama():
    oai = FakeOpenAI("k", "u")
    msgs = [{"role": "user", "content": "q"}]
    res = GroqCompat(oai).chat(model="m", messages=msgs, options={"num_ctx": 4096}, think=False)  # no schema: a plain request
    assert oai.calls == [{"model": "m", "messages": msgs, "temperature": 0, "max_completion_tokens": 2000}]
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


# ---- structured output: JSON mode + the schema in the prompt ---------------------------------------------------------------------------------
SCHEMA = {"type": "object", "properties": {"status": {"type": "string"}, "answer": {"type": "string"}}, "required": ["status"]}


def test_a_schema_becomes_json_mode_and_is_written_into_the_system_message_without_touching_the_callers_list():
    oai = FakeOpenAI("k", "u")
    msgs = [{"role": "system", "content": "Règles."}, {"role": "user", "content": "Question ?"}]
    GroqCompat(oai).chat(model="m", messages=msgs, format=SCHEMA)
    call = oai.calls[0]
    assert call["response_format"] == {"type": "json_object"} and call["temperature"] == 0
    system, user = call["messages"]
    assert system["content"].startswith("Règles.") and '"status"' in system["content"] and '"answer"' in system["content"]
    assert "JSON" in system["content"] and user == {"role": "user", "content": "Question ?"}
    assert msgs == [{"role": "system", "content": "Règles."}, {"role": "user", "content": "Question ?"}]  # not mutated


def test_without_a_schema_the_request_is_plain():
    oai = FakeOpenAI("k", "u")
    msgs = [{"role": "user", "content": "q"}]
    GroqCompat(oai).chat(model="m", messages=msgs)
    assert "response_format" not in oai.calls[0] and oai.calls[0]["messages"] == msgs


def test_a_schema_without_a_system_message_gets_one():
    oai = FakeOpenAI("k", "u")
    GroqCompat(oai).chat(model="m", messages=[{"role": "user", "content": "q"}], format=SCHEMA)
    first, second = oai.calls[0]["messages"]
    assert first["role"] == "system" and '"status"' in first["content"] and second["content"] == "q"


def test_an_empty_reply_is_an_empty_string_not_none():
    oai = FakeOpenAI("k", "u")
    oai._create = lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))])
    oai.chat = SimpleNamespace(completions=SimpleNamespace(create=oai._create))
    assert GroqCompat(oai).chat(model="m", messages=[]).message.content == ""


def test_the_real_answer_schema_reaches_groq_with_its_field_names():
    from MantiClone.generation.schema import AnswerOut
    oai = FakeOpenAI("k", "u")
    GroqCompat(oai).chat(model="m", messages=[{"role": "system", "content": "s"}], format=AnswerOut.model_json_schema())
    text = oai.calls[0]["messages"][0]["content"]
    for field in ("status", "answer", "citations", "uncertainties", "clarification_question"):
        assert f'"{field}"' in text


# ---- no pictures on Groq -----------------------------------------------------------------------------------------------------------------------
def test_pictures_are_never_sent_to_groq_and_the_callers_messages_are_untouched():
    oai = FakeOpenAI("k", "u")
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "q", "images": [b"png"]}]
    GroqCompat(oai).chat(model="m", messages=msgs)
    sent = oai.calls[0]["messages"]
    assert sent == [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    assert msgs[1]["images"] == [b"png"]  # not mutated
    GroqCompat(oai).chat(model="m", messages=msgs, format=SCHEMA)  # also with a schema
    assert all("images" not in m for m in oai.calls[1]["messages"])


@pytest.fixture
def wiring(monkeypatch):
    seen = []
    monkeypatch.chdir(__import__("pathlib").Path(__file__).parent.parent)
    monkeypatch.delenv("MAINTIDOC_IMAGES", raising=False)
    monkeypatch.setattr(runtime, "make_client", lambda backend="ollama": (object(), "m"))
    monkeypatch.setattr(runtime, "default_embedder", lambda: None)
    monkeypatch.setattr(runtime, "make_retrieve_fn", lambda conn, emb, **kw: (lambda q, g: []))
    monkeypatch.setattr(runtime, "make_fetch_tickets_fn", lambda: (lambda eq, user: []))
    monkeypatch.setattr(runtime, "make_synthesize_fn", lambda client, model, prompt, images=0: seen.append(images) or (lambda *a: None))
    return seen, monkeypatch


def test_figure_images_are_switched_off_for_groq_whatever_was_asked(wiring):
    seen, monkeypatch = wiring
    runtime.build_agent(None, backend="groq", images=2)
    monkeypatch.setenv("MAINTIDOC_IMAGES", "1")
    runtime.build_agent(None, backend="groq")
    runtime.build_agent(None, backend="ollama")
    runtime.build_agent(None, backend="ollama", images=2)
    assert seen == [0, 0, 1, 2]


# ---- how the generation ended ------------------------------------------------------------------------------------------------------------------
def test_the_finish_reason_and_token_usage_are_exposed_like_ollamas_counters():
    oai = FakeOpenAI("k", "u")
    usage = SimpleNamespace(prompt_tokens=900, completion_tokens=400, completion_tokens_details=SimpleNamespace(reasoning_tokens=350))
    oai._create = lambda **kw: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="{}"), finish_reason="length")], usage=usage)
    oai.chat = SimpleNamespace(completions=SimpleNamespace(create=oai._create))
    res = GroqCompat(oai).chat(model="m", messages=[])
    assert res.finish_reason == "length" and res.usage == {"prompt_tokens": 900, "completion_tokens": 400, "reasoning_tokens": 350}


def test_a_reply_without_those_fields_still_works():
    res = GroqCompat(FakeOpenAI("k", "u")).chat(model="m", messages=[])
    assert res.finish_reason is None and res.usage is None and res.message.content == '{"status": "answered"}'
