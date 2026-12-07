"""Z.ai free GLM models via the native chat-completions API.

No automatic fallback, paid models, provider tools or hidden retries. Original
retrieval, ACL, approval and strict output validators remain authoritative.
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from MantiClone.agent.groq_compat import (
    GroqBudget, GROQ_VISION_MODEL, REQUEST_HEADROOM, VISION_MAX_COMPLETION,
    VISION_MAX_JPEG_BYTES, _ChatResp, _prepared_messages, estimate_prompt_tokens,
)

ROOT = Path(__file__).resolve().parents[1]
SYNTH = "glm-4.7-flash"
JUDGE = "glm-4.5-flash"
VISION = "glm-4.6v-flash"
MODELS = frozenset((SYNTH, JUDGE, VISION))
BASE_URL = "https://api.z.ai/api/paas/v4/chat/completions"
TEXT_TIMEOUT = 30.0
VISION_TIMEOUT = 20.0
IMAGE_CONTEXT_ESTIMATE = 2048  # provisional, not provider billing data
SCHEMA_MODE = {SYNTH: "json_object_local_validation", JUDGE: "json_object_local_validation",
               VISION: "prompt_only_local_validation"}


class ZaiConfigError(EnvironmentError):
    """Sanitized configuration or provider error."""


class ZaiHTTPError(ZaiConfigError):
    def __init__(self, status, business_code=None):
        self.status_code = status
        self.business_code = business_code
        super().__init__(f"Z.ai HTTP {status}" + (f" (code {business_code})" if business_code is not None else ""))


def checked_model(model):
    if model not in MODELS:
        raise ZaiConfigError("Only the three documented free Z.ai models are allowed.")
    return model


def _business_code(body):
    if not isinstance(body, dict):
        return None
    err = body.get("error", body)
    if not isinstance(err, dict):
        return None
    code = err.get("code")
    if type(code) is int and 1000 <= code <= 9999:
        return code
    if isinstance(code, str) and len(code) == 4 and code.isascii() and code.isdigit():
        return int(code)
    return None


@dataclass(frozen=True)
class ZaiBudget(GroqBudget):
    def report(self, estimated):
        return {**super().report(estimated), "backend": "zai"}


@dataclass(frozen=True)
class ZaiSettings:
    model: str = SYNTH
    judge_model: str = JUDGE
    synthesis_thinking: str = "enabled"
    budget: ZaiBudget = ZaiBudget(3500, 2000, 6000)

    def __post_init__(self):
        if self.model != SYNTH or self.judge_model != JUDGE or self.synthesis_thinking not in ("enabled", "disabled"):
            raise ZaiConfigError("Z.ai profile requires GLM-4.7-Flash synthesis and GLM-4.5-Flash review.")

    @classmethod
    def from_env(cls, *, judge_model=None):
        load_dotenv(ROOT / ".env")
        if judge_model is not None and judge_model != JUDGE:
            raise ZaiConfigError("This profile uses only GLM-4.5-Flash as judge.")
        return cls(synthesis_thinking=os.environ.get("ZAI_THINKING", "enabled").strip().lower())


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class NativeTransport:
    def __init__(self, token, opener=None):
        self._token = token
        self._opener = opener or urllib.request.build_opener(_NoRedirect())

    def send(self, payload, timeout):
        checked_model(payload["model"])
        req = urllib.request.Request(BASE_URL, method="POST",
            headers={"Authorization": "Bearer " + self._token, "Content-Type": "application/json"},
            data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        try:
            with self._opener.open(req, timeout=timeout) as response:
                raw = response.read(2_000_001)
        except urllib.error.HTTPError as exc:
            code = None
            try:
                code = _business_code(json.loads(exc.read(16384)))
            except (ValueError, OSError, TypeError):
                pass
            finally:
                exc.close()
            # Never return the provider message/body, which may contain private input.
            raise ZaiHTTPError(exc.code, code) from None
        if len(raw) > 2_000_000:
            raise ZaiConfigError("Z.ai response too large.")
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ZaiConfigError("Invalid Z.ai response object.")
        if "error" in obj or ("code" in obj and "choices" not in obj):
            raise ZaiHTTPError(200, _business_code(obj))
        return obj


def parse_response(obj, model):
    if not isinstance(obj, dict):
        raise ZaiConfigError("Invalid Z.ai response object.")
    reported_model = obj.get("model")
    if reported_model is not None and (not isinstance(reported_model, str) or reported_model.lower() != model):
        raise ZaiConfigError("Unexpected Z.ai response model.")
    choices = obj.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ZaiConfigError("Z.ai returned no single completion.")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ZaiConfigError("Invalid Z.ai message.")
    reason = choice.get("finish_reason")
    if reason == "network_error":
        raise ZaiConfigError("Z.ai reported a network error.")
    text = message.get("content")
    # Never use reasoning_content, function calls, or blocked results as answers.
    if not isinstance(text, str) or reason not in ("stop", "length") or message.get("tool_calls"):
        text = ""
    u = obj.get("usage")
    usage = None
    if isinstance(u, dict):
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


class ZaiCompat:
    def __init__(self, transport, settings):
        self._transport, self.settings = transport, settings

    def groq_budget(self):
        return self.settings.budget

    def chat(self, model, messages, format=None, options=None, *, vision=False, **_):
        checked_model(model)
        if vision:
            return self._vision(model, messages, format)
        if model == VISION:
            raise ZaiConfigError("Vision model requires the explicit image path.")
        if estimate_prompt_tokens(messages, format) > self.groq_budget().prompt_limit:
            raise ValueError("Z.ai text request exceeds context budget")
        prepared = _prepared_messages(messages, format)
        return self._send(model, prepared, format, self.groq_budget().completion_tokens, TEXT_TIMEOUT)

    def _send(self, model, messages, schema, reserve, timeout):
        # Only role/content, never arbitrary caller metadata or provider tools.
        if any(m.get("role") not in ("system", "user", "assistant") for m in messages):
            raise ValueError("Unsupported Z.ai message role")
        payload = {"model": model, "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
                   "max_tokens": reserve, "stream": False, "do_sample": False,
                   "thinking": {"type": self.settings.synthesis_thinking if model == SYNTH else "disabled"}}
        if isinstance(schema, dict) and model != VISION:
            payload["response_format"] = {"type": "json_object"}
        return parse_response(self._transport.send(payload, timeout), model)

    def _vision(self, model, messages, schema):
        if model != VISION or not isinstance(schema, dict):
            raise ValueError("unsupported Z.ai vision model or schema")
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
            raise ValueError("Z.ai vision request exceeds context budget")
        prepared = _prepared_messages(messages, schema)
        i += len(prepared) - len(messages)
        prepared[i]["content"] = [
            {"type": "text", "text": prepared[i]["content"]},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")}},
        ]
        return self._send(model, prepared, schema, reserve, VISION_TIMEOUT)


def make_client(settings=None):
    load_dotenv(ROOT / ".env")
    token = os.environ.get("ZAI_API_KEY", "").strip()
    if not token:
        raise ZaiConfigError("ZAI_API_KEY absent dans .env.")
    settings = settings or ZaiSettings.from_env()
    return ZaiCompat(NativeTransport(token), settings), settings.model


def make_vision(client, prompt):
    """Reuse the frozen strict observation parser; map before metering."""
    from MantiClone.generation.cloud_vision import make_cloud_analyze_fn

    class VisionClient:
        def chat(self, *, model, vision=False, **kwargs):
            if model != GROQ_VISION_MODEL or not vision:
                raise ValueError("unexpected vision contract")
            return client.chat(model=VISION, vision=True, **kwargs)

    return make_cloud_analyze_fn(VisionClient(), prompt)


def build_agent(conn, timeout_s=60, *, judge=True, mcp=True, clip=None,
                adaptive_retrieval=None, photo_clip=None, cloud_vision=None,
                settings=None, client=None, clock=None):
    """Compose the original components without modifying runtime.py.

    Only transport configuration differs. In particular, synthesis remains
    text-only and the existing cloud-vision trust boundary is enabled.
    """
    from MantiClone.agent import runtime as rt
    settings = settings or ZaiSettings.from_env()
    if client is None:
        client, _ = make_client(settings)
    if cloud_vision is None:
        cloud_vision = os.environ.get("MAINTIDOC_ZAI_VISION", "0") == "1"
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
                timeout_s=60, backend="zai", manual_id=None):
    from MantiClone.agent.graph import run_agent
    from MantiClone.ingest.load import connect
    from MantiClone.agent.timing import collect
    from zai_provider.quota import ZaiQuota
    from MantiClone.evaluation.quota import QuotaStop
    if backend != "zai":
        raise ZaiConfigError("Backend Zai explicite requis.")
    t0 = time.time()
    settings = ZaiSettings.from_env()
    with ZaiQuota() as quota, connect() as conn:
        client, _ = make_client(settings)
        graph, prompt, model = build_agent(conn, timeout_s, judge=judge, settings=settings,
                                           client=quota.wrap(client), clock=quota.processing_clock)
        try:
            with collect() as calls:
                out = run_agent(graph, question, user, image=image, equipment_id=equipment_id, manual_id=manual_id)
        except QuotaStop:
            raise ZaiConfigError(quota.stop_reason or "Z.ai request stopped.") from None
        if quota.stop_reason:
            raise ZaiConfigError(quota.stop_reason)
    elapsed = time.time() - t0
    rid = audit.log_request(out, user, question, elapsed, prompt=prompt["version"], model=model, judge=judge)
    return {"out": out, "question": question, "elapsed": elapsed, "request_id": rid,
            "prompt": prompt["version"], "model": model, "calls": calls}
