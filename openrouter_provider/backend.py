"""Free-only, explicit OpenRouter model selection. No implicit model routing."""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from dotenv import load_dotenv
from MantiClone.agent.groq_compat import (
    GroqBudget, GROQ_VISION_MODEL, REQUEST_HEADROOM, VISION_MAX_COMPLETION,
    VISION_MAX_JPEG_BYTES, _ChatResp, _prepared_messages, estimate_prompt_tokens,
)

ROOT = Path(__file__).resolve().parents[1]
SYNTH = "baidu/ernie-5.5-flash-preview:free"
JUDGE = "google/gemma-4-31b-it:free"
VISION = "nvidia/nemotron-3.5-super-vl:free"
MODELS = frozenset((SYNTH, JUDGE, VISION, "google/gemma-4-26b-a4b-it:free",
                    "nvidia/nemotron-3-ultra-550b-a55b:free", "nvidia/nemotron-3.5-lightning:free"))
VISION_MODELS = frozenset((JUDGE, VISION, "google/gemma-4-26b-a4b-it:free"))
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
TEXT_TIMEOUT = 40.0
VISION_TIMEOUT = 20.0
IMAGE_CONTEXT_ESTIMATE = 2048  # provisional context estimate; not provider billing
SCHEMA_MODE = "prompt_only_local_validation"
EFFORTS = frozenset(("none", "low", "medium", "high"))


class OpenRouterConfigError(EnvironmentError):
    """Sanitized configuration or provider error."""


class OpenRouterHTTPError(OpenRouterConfigError):
    def __init__(self, status):
        self.status_code = status
        super().__init__(f"OpenRouter HTTP {status}")


def checked_model(model):
    if not isinstance(model, str) or model not in MODELS:
        raise OpenRouterConfigError("Select an explicitly supported :free model; paid and automatic routers are disabled.")
    return model


def routing_policy():
    # Fresh object for each request. Never permit a paid route, a model fallback,
    # or a retry to a second hosting provider. No plugins or server tools.
    return {"allow_fallbacks": False, "require_parameters": True,
            "max_price": {"prompt": 0, "completion": 0, "request": 0, "image": 0}}


@dataclass(frozen=True)
class OpenRouterBudget(GroqBudget):
    def report(self, estimated):
        return {**super().report(estimated), "backend": "openrouter"}


@dataclass(frozen=True)
class OpenRouterSettings:
    model: str = SYNTH
    judge_model: str = JUDGE
    vision_model: str = VISION
    synthesis_thinking: str = "medium"
    judge_thinking: str = "low"
    budget: OpenRouterBudget = OpenRouterBudget(3500, 2000, 6000)

    def __post_init__(self):
        for model in (self.model, self.judge_model, self.vision_model):
            checked_model(model)
        if self.vision_model not in VISION_MODELS:
            raise OpenRouterConfigError("Select a supported image-capable free vision model.")
        if self.synthesis_thinking not in EFFORTS or self.judge_thinking not in EFFORTS:
            raise OpenRouterConfigError("OpenRouter reasoning must be none, low, medium or high.")
        if self.model == self.judge_model and self.synthesis_thinking != self.judge_thinking:
            raise OpenRouterConfigError("If synthesis and judge share one model, use the same reasoning setting for both.")

    @classmethod
    def from_env(cls, *, judge_model=None):
        load_dotenv(ROOT / ".env")
        return cls(model=os.environ.get("OPENROUTER_MODEL", SYNTH).strip(),
                   judge_model=judge_model if judge_model is not None else os.environ.get("OPENROUTER_JUDGE_MODEL", JUDGE).strip(),
                   vision_model=os.environ.get("OPENROUTER_VISION_MODEL", VISION).strip(),
                   synthesis_thinking=os.environ.get("OPENROUTER_REASONING", "medium").strip().lower(),
                   judge_thinking=os.environ.get("OPENROUTER_JUDGE_REASONING", "low").strip().lower())


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class NativeTransport:
    def __init__(self, token, opener=None):
        self._token = token
        self._opener = opener or urllib.request.build_opener(_NoRedirect())

    def send(self, payload, timeout):
        checked_model(payload["model"])
        # Recheck at the transport boundary: even a directly constructed request
        # cannot select a paid route or specify other models, tools or plugins.
        if payload.get("provider") != routing_policy() or set(payload) != {
                "model", "messages", "max_tokens", "stream", "temperature", "reasoning", "provider"}:
            raise OpenRouterConfigError("Unexpected OpenRouter request policy.")
        req = urllib.request.Request(BASE_URL, method="POST",
            headers={"Authorization": "Bearer " + self._token, "Content-Type": "application/json"},
            data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        try:
            with self._opener.open(req, timeout=timeout) as response:
                raw = response.read(2_000_001)
        except urllib.error.HTTPError as exc:
            status = exc.code
            exc.close()
            raise OpenRouterHTTPError(status) from None
        if len(raw) > 2_000_000:
            raise OpenRouterConfigError("OpenRouter response too large.")
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise OpenRouterConfigError("Invalid OpenRouter response object.")
        if "error" in obj:
            error = obj["error"]
            code = error.get("code") if isinstance(error, dict) else None
            raise OpenRouterHTTPError(code if type(code) is int and 400 <= code <= 599 else 502)
        return obj


def _same_model(reported, requested):
    # Gateways may report the canonical (unpriced) slug or a dated revision of
    # that same slug. Reject every other model and every other variant suffix.
    if not isinstance(reported, str):
        return False
    base = requested.removesuffix(":free")
    return re.fullmatch(re.escape(base) + r"(?:-[0-9]{8})?(?::free)?", reported) is not None


def parse_response(obj, model):
    checked_model(model)
    if not isinstance(obj, dict) or not _same_model(obj.get("model"), model):
        raise OpenRouterConfigError("Unexpected OpenRouter response model.")
    if "error" in obj:
        raise OpenRouterConfigError("OpenRouter reported a completion error.")
    choices = obj.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise OpenRouterConfigError("OpenRouter returned no single completion.")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict) or choice.get("error"):
        raise OpenRouterConfigError("Invalid OpenRouter completion message.")
    reason = choice.get("finish_reason")
    if reason in ("network_error", "error"):
        raise OpenRouterConfigError("OpenRouter reported a completion error.")
    text = message.get("content")
    # Reasoning, tools and blocked responses are never final answers.
    if not isinstance(text, str) or reason not in ("stop", "length") or message.get("tool_calls") or message.get("refusal"):
        text = ""
    u = obj.get("usage")
    usage = None
    if isinstance(u, dict):
        if "cost" in u and u["cost"] is not None:
            try:
                cost = Decimal(str(u["cost"]))
            except (InvalidOperation, ValueError):
                raise OpenRouterConfigError("Invalid reported OpenRouter cost.") from None
            if not cost.is_finite() or cost != 0:
                raise OpenRouterConfigError("OpenRouter reported a nonzero cost; stop and check account activity.")
        def count(data, key):
            val = data.get(key) if isinstance(data, dict) else None
            return val if type(val) is int and val >= 0 else None
        a, b = count(u, "prompt_tokens"), count(u, "completion_tokens")
        total = count(u, "total_tokens")
        if a is not None and total is not None and total >= a:
            b = max(b or 0, total - a)
        thoughts = count(u.get("completion_tokens_details"), "reasoning_tokens")
        usage = {"prompt_tokens": a, "completion_tokens": b, "reasoning_tokens": thoughts}
    return _ChatResp(text, reason, usage)


class OpenRouterCompat:
    def __init__(self, transport, settings):
        self._transport, self.settings = transport, settings

    def groq_budget(self):
        return self.settings.budget

    def chat(self, model, messages, format=None, options=None, *, vision=False, **_):
        checked_model(model)
        if vision:
            return self._vision(model, messages, format)
        if model not in (self.settings.model, self.settings.judge_model):
            raise OpenRouterConfigError("Model not selected for the text pipeline.")
        if estimate_prompt_tokens(messages, format) > self.groq_budget().prompt_limit:
            raise ValueError("OpenRouter text request exceeds context budget")
        prepared = _prepared_messages(messages, format)
        effort = self.settings.synthesis_thinking if model == self.settings.model else self.settings.judge_thinking
        return self._send(model, prepared, self.groq_budget().completion_tokens, TEXT_TIMEOUT, effort)

    def _send(self, model, messages, reserve, timeout, effort):
        if any(m.get("role") not in ("system", "user", "assistant") for m in messages):
            raise ValueError("Unsupported OpenRouter message role")
        payload = {"model": model, "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
                   "max_tokens": reserve, "stream": False, "temperature": 0,
                   "reasoning": {"effort": effort, "exclude": True}, "provider": routing_policy()}
        # Deliberately use the frozen schema-in-prompt contract across all models.
        # Some free endpoints do not support response_format at all.
        return parse_response(self._transport.send(payload, timeout), model)

    def _vision(self, model, messages, schema):
        if model != self.settings.vision_model or not isinstance(schema, dict):
            raise ValueError("unsupported OpenRouter vision model or schema")
        if any(not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("vision accepts text and one prepared JPEG only")
        images = [(i, x) for i, m in enumerate(messages) for x in (m.get("images") or [])]
        if len(images) != 1:
            raise ValueError("vision requires exactly one image")
        i, image = images[0]
        if (messages[i].get("role") != "user" or not isinstance(image, bytes)
                or not image.startswith(b"\xff\xd8") or len(image) > VISION_MAX_JPEG_BYTES):
            raise ValueError("invalid prepared vision image")
        b = self.groq_budget()
        reserve = min(VISION_MAX_COMPLETION, b.completion_tokens)
        if estimate_prompt_tokens(messages, schema) + IMAGE_CONTEXT_ESTIMATE > min(b.prompt_tokens, b.request_tokens - reserve - REQUEST_HEADROOM):
            raise ValueError("OpenRouter vision request exceeds context budget")
        prepared = _prepared_messages(messages, schema)
        i += len(prepared) - len(messages)
        prepared[i]["content"] = [
            {"type": "text", "text": prepared[i]["content"]},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")}},
        ]
        return self._send(model, prepared, reserve, VISION_TIMEOUT, "low")


def make_client(settings=None):
    load_dotenv(ROOT / ".env")
    token = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not token:
        raise OpenRouterConfigError("OPENROUTER_API_KEY absent dans .env.")
    settings = settings or OpenRouterSettings.from_env()
    return OpenRouterCompat(NativeTransport(token), settings), settings.model


def make_vision(client, prompt):
    """Reuse the frozen strict observation parser; map before metering."""
    from MantiClone.generation.cloud_vision import make_cloud_analyze_fn

    class VisionClient:
        def chat(self, *, model, vision=False, **kwargs):
            if model != GROQ_VISION_MODEL or not vision:
                raise ValueError("unexpected vision contract")
            return client.chat(model=client.settings.vision_model, vision=True, **kwargs)

    return make_cloud_analyze_fn(VisionClient(), prompt)


def build_agent(conn, timeout_s=60, *, judge=True, mcp=True, clip=None,
                adaptive_retrieval=None, photo_clip=None, cloud_vision=None,
                settings=None, client=None, clock=None):
    """Compose the original components without modifying runtime.py.

    Only transport configuration differs. In particular, synthesis remains
    text-only and the existing cloud-vision trust boundary is enabled.
    """
    from MantiClone.agent import runtime as rt
    settings = settings or OpenRouterSettings.from_env()
    if client is None:
        client, _ = make_client(settings)
    if cloud_vision is None:
        cloud_vision = os.environ.get("MAINTIDOC_OPENROUTER_VISION", "0") == "1"
    if clip is None:
        clip = os.environ.get("MAINTIDOC_CLIP", "0") == "1"
    if photo_clip is None:
        photo_clip = os.environ.get("MAINTIDOC_CLIP_PHOTO", "0") == "1"
    if adaptive_retrieval is None:
        adaptive_retrieval = os.environ.get("MAINTIDOC_ADAPTIVE_RETRIEVAL", "1") == "1"
    prompt = rt.load_prompt("answer_v4")
    retrieve = rt.make_retrieve_fn(conn, rt.default_embedder(), clip_text=rt.text_encoder()) if clip else rt.make_retrieve_fn(conn, rt.default_embedder())
    try:
        ocr, _ = rt.tesseract_ocr()
    except (RuntimeError, ImportError):
        ocr = None
    analyze = make_vision(client, rt.load_prompt("visual_analysis_v2")) if cloud_vision else None
    claim_judge = rt.make_claim_judge(client, settings.judge_model, rt.load_prompt("evidence_check_v3")) if judge else None
    deps = rt.Deps(retrieve, rt.make_synthesize_fn(client, settings.model, prompt, images=0), analyze,
                   claim_judge=claim_judge, fetch_tickets=rt.make_fetch_tickets_fn() if mcp else None,
                   ocr=ocr, document_router=rt.route_documents,
                   match_photo=rt.make_photo_match_fn(conn, clip_enabled=photo_clip), cloud_vision=cloud_vision,
                   **({"clock": clock} if clock is not None else {}))
    cfg = rt.AgentConfig(timeout_s=timeout_s, localize_replies=True,
                         adaptive_retrieval=adaptive_retrieval, strict_output=True)
    return rt.build_graph(deps, cfg), prompt, settings.model


def run_request(question, user, audit, *, image=None, equipment_id=None, judge=True,
                timeout_s=60, backend="openrouter", manual_id=None):
    from MantiClone.agent.graph import run_agent
    from MantiClone.ingest.load import connect
    from MantiClone.agent.timing import collect
    from openrouter_provider.quota import OpenRouterQuota
    from MantiClone.evaluation.quota import QuotaStop
    if backend != "openrouter":
        raise OpenRouterConfigError("Backend OpenRouter explicite requis.")
    t0 = time.time()
    settings = OpenRouterSettings.from_env()
    with OpenRouterQuota() as quota, connect() as conn:
        client, _ = make_client(settings)
        graph, prompt, model = build_agent(conn, timeout_s, judge=judge, settings=settings,
                                           client=quota.wrap(client), clock=quota.processing_clock)
        try:
            with collect() as calls:
                out = run_agent(graph, question, user, image=image, equipment_id=equipment_id, manual_id=manual_id)
        except QuotaStop:
            raise OpenRouterConfigError(quota.stop_reason or "OpenRouter request stopped.") from None
        if quota.stop_reason:
            raise OpenRouterConfigError(quota.stop_reason)
    elapsed = time.time() - t0
    rid = audit.log_request(out, user, question, elapsed, prompt=prompt["version"], model=model, judge=judge)
    return {"out": out, "question": question, "elapsed": elapsed, "request_id": rid,
            "prompt": prompt["version"], "model": model, "calls": calls}
