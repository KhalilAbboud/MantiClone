"""Cloudflare Workers AI backend. No implicit provider fallback or Groq changes.

The original graph and validators remain the authority for citations, access,
image safety and approval. This module is separate so 8A Groq checkpoints
retain their exact code fingerprint.
"""
from __future__ import annotations

import base64
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from MantiClone.agent.groq_compat import (
    GroqBudget, GROQ_VISION_MODEL, REQUEST_HEADROOM, VISION_MAX_COMPLETION,
    VISION_MAX_JPEG_BYTES, _ChatResp, _prepared_messages, _usage,
    estimate_prompt_tokens,
)

ROOT = Path(__file__).resolve().parents[1]
OSS120 = "@cf/openai/gpt-oss-120b"
OSS20 = "@cf/openai/gpt-oss-20b"
QWEN = "@cf/qwen/qwen3.8-27b"
MODELS = frozenset((OSS120, OSS20, QWEN))
# Provisional context estimate, not a documented CF image-token charge.
IMAGE_CONTEXT_ESTIMATE = 2048
VISION_TIMEOUT = 20.0
TEXT_TIMEOUT = 25.0


class CloudflareConfigError(EnvironmentError):
    """Sanitized local setup or quota error, safe to display."""


def _positive_env(name, default):
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise CloudflareConfigError(f"{name} doit etre un entier positif.")
    return value


def checked_model(model):
    if model not in MODELS:
        raise CloudflareConfigError("Modele Cloudflare non autorise; utilisez un des trois modeles du guide.")
    return model


@dataclass(frozen=True)
class CloudflareBudget(GroqBudget):
    @classmethod
    def from_env(cls):
        budget = cls(_positive_env("CLOUDFLARE_PROMPT_TOKENS", 3500),
                     _positive_env("CLOUDFLARE_MAX_TOKENS", 2000),
                     _positive_env("CLOUDFLARE_REQUEST_TOKENS", 6000))
        if budget.prompt_limit <= 0:
            raise CloudflareConfigError("Budget Cloudflare incoherent.")
        return budget

    def report(self, estimated):
        return {**super().report(estimated), "backend": "cloudflare"}


@dataclass(frozen=True)
class CloudflareSettings:
    model: str
    judge_model: str
    qwen_reasoning: str
    budget: CloudflareBudget

    @classmethod
    def from_env(cls, *, judge_model=None):
        load_dotenv(ROOT / ".env")
        effort = os.environ.get("CLOUDFLARE_QWEN_REASONING", "low").strip().lower()
        if effort not in ("low", "medium", "high"):
            raise CloudflareConfigError("CLOUDFLARE_QWEN_REASONING: low, medium ou high.")
        return cls(checked_model(os.environ.get("CLOUDFLARE_MODEL", OSS120)),
                   checked_model(judge_model or os.environ.get("CLOUDFLARE_JUDGE_MODEL", QWEN)),
                   effort, CloudflareBudget.from_env())


class CloudflareCompat:
    """OpenAI-compatible transport; same .chat contract and evidence budget hook.

    Uses JSON-object requests plus the existing schema-in-prompt/local Pydantic
    validation. The server's JSON/schema adherence is not presumed. No retry,
    hidden fallback, provider-side tools, or implicit image uploads.
    """
    def __init__(self, client, settings):
        self._c, self.settings = client, settings

    def groq_budget(self):  # legacy duck-typed interface used by synthesis/judging
        return self.settings.budget

    def chat(self, model, messages, format=None, options=None, *, vision=False, **_):
        checked_model(model)
        if vision:
            return self._vision(model, messages, format)
        prepared = _prepared_messages(messages, format)
        if estimate_prompt_tokens(messages, format) > self.groq_budget().prompt_limit:
            raise ValueError("Cloudflare text request exceeds context budget")
        return self._send(model, prepared, format, self.groq_budget().completion_tokens, TEXT_TIMEOUT)

    def _send(self, model, messages, schema, reserve, timeout):
        kwargs = {"model": model, "messages": messages, "temperature": 0, "timeout": timeout}
        if isinstance(schema, dict):
            kwargs["response_format"] = {"type": "json_object"}
        # CF's GPT-OSS model card documents max_tokens; Qwen uses max_completion_tokens.
        # Do not pass Groq-specific reasoning switches to the OSS endpoint.
        if model == QWEN:
            kwargs.update(max_completion_tokens=reserve, reasoning_effort=self.settings.qwen_reasoning)
        else:
            kwargs["max_tokens"] = reserve
        res = self._c.chat.completions.create(**kwargs)
        choice = res.choices[0]
        return _ChatResp(choice.message.content or "", getattr(choice, "finish_reason", None), _usage(res))

    def _vision(self, model, messages, schema):
        if model != QWEN or not isinstance(schema, dict):
            raise ValueError("unsupported Cloudflare vision model or schema")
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
            raise ValueError("Cloudflare vision request exceeds context budget")
        prepared = _prepared_messages(messages, schema)
        i += len(prepared) - len(messages)
        prepared[i]["content"] = [
            {"type": "text", "text": prepared[i]["content"]},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")}},
        ]
        return self._send(model, prepared, schema, reserve, VISION_TIMEOUT)


def make_client(settings=None):
    from openai import OpenAI
    load_dotenv(ROOT / ".env")
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{32}", account):
        raise CloudflareConfigError("CLOUDFLARE_ACCOUNT_ID absent ou invalide dans .env.")
    if not token:
        raise CloudflareConfigError("CLOUDFLARE_API_TOKEN absent dans .env.")
    settings = settings or CloudflareSettings.from_env()
    return CloudflareCompat(OpenAI(api_key=token,
                            base_url=f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1",
                            max_retries=0, timeout=TEXT_TIMEOUT), settings), settings.model


def make_vision(client, prompt):
    """Reuse the frozen strict observation parser; map before metering."""
    from MantiClone.generation.cloud_vision import make_cloud_analyze_fn

    class VisionClient:
        def chat(self, *, model, vision=False, **kwargs):
            if model != GROQ_VISION_MODEL or not vision:
                raise ValueError("unexpected vision contract")
            return client.chat(model=QWEN, vision=True, **kwargs)

    return make_cloud_analyze_fn(VisionClient(), prompt)


def build_agent(conn, timeout_s=60, *, judge=True, mcp=True, clip=None,
                adaptive_retrieval=None, photo_clip=None, cloud_vision=None,
                settings=None, client=None, clock=None):
    """Compose the original components without modifying runtime.py.

    Only transport configuration differs. In particular, synthesis remains
    text-only and the existing cloud-vision trust boundary is enabled.
    """
    from MantiClone.agent import runtime as rt
    settings = settings or CloudflareSettings.from_env()
    if client is None:
        client, _ = make_client(settings)
    if cloud_vision is None:
        cloud_vision = os.environ.get("MAINTIDOC_CLOUDFLARE_VISION", "0") == "1"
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
                timeout_s=60, backend="cloudflare", manual_id=None):
    from MantiClone.agent.graph import run_agent
    from MantiClone.ingest.load import connect
    from MantiClone.agent.timing import collect
    from providers.cloudflare_quota import CloudflareQuota
    if backend != "cloudflare":
        raise CloudflareConfigError("Backend Cloudflare explicite requis.")
    t0 = time.time()
    settings = CloudflareSettings.from_env()
    with CloudflareQuota() as quota, connect() as conn:
        client, _ = make_client(settings)
        graph, prompt, model = build_agent(conn, timeout_s, judge=judge, settings=settings,
                                           client=quota.wrap(client))
        with collect() as calls:
            out = run_agent(graph, question, user, image=image, equipment_id=equipment_id, manual_id=manual_id)
        if quota.stop_reason:
            raise CloudflareConfigError(quota.stop_reason)
    elapsed = time.time() - t0
    rid = audit.log_request(out, user, question, elapsed, prompt=prompt["version"], model=model, judge=judge)
    return {"out": out, "question": question, "elapsed": elapsed, "request_id": rid,
            "prompt": prompt["version"], "model": model, "calls": calls}
