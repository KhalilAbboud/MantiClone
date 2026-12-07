"""Native Google text API for Gemma 4 and Flash Lite.

Keep the older Gemini adapter and checkpoints untouched. The original graph,
retrieval, evidence packing and validation remain the source of authority.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from MantiClone.agent.groq_compat import (
    GroqBudget, _ChatResp, _prepared_messages, estimate_prompt_tokens,
)
from gemini_provider import backend as legacy

ROOT = Path(__file__).resolve().parents[1]
GEMMA = "gemma-4-26b-a4b-it"
LITE = "gemini-3.5-flash-lite"
MODELS = frozenset((GEMMA, LITE))
BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models/"
TEXT_TIMEOUT = 30.0
SCHEMA_MODES = {GEMMA: "prompt_local_validation", LITE: "json_mime_prompt_local_validation"}


class GemmaConfigError(legacy.GeminiConfigError):
    """Sanitized configuration or provider stop."""


def checked_model(model):
    if model not in MODELS:
        raise GemmaConfigError("Modele Gemma/Flash Lite non autorise.")
    return model


@dataclass(frozen=True)
class GemmaBudget(GroqBudget):
    def report(self, estimated):
        return {**super().report(estimated), "backend": "gemma"}


@dataclass(frozen=True)
class GemmaSettings:
    model: str = GEMMA
    judge_model: str = LITE
    gemma_reasoning: str = "high"
    budget: GemmaBudget = GemmaBudget(3500, 2000, 6000)

    @classmethod
    def from_env(cls, *, judge_model=None):
        load_dotenv(ROOT / ".env")
        effort = os.environ.get("GEMMA_REASONING", "high").strip().lower()
        if effort not in ("minimal", "high"):
            raise GemmaConfigError("GEMMA_REASONING: minimal ou high.")
        if judge_model is not None and judge_model != LITE:
            raise GemmaConfigError("Ce profil utilise uniquement Flash Lite comme juge.")
        # Fixed comparable budgets and role assignment; old GEMINI_* env values
        # cannot silently change the selected experiment.
        return cls(gemma_reasoning=effort)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # never forward a key to a redirected destination


class NativeTransport:
    def __init__(self, token, opener=None):
        self._token = token
        self._opener = opener or urllib.request.build_opener(_NoRedirect())

    def send(self, model, payload, timeout):
        checked_model(model)
        request = urllib.request.Request(
            BASE_URL + model + ":generateContent",
            data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            headers={"x-goog-api-key": self._token, "Content-Type": "application/json"},
            method="POST",
        )
        with self._opener.open(request, timeout=timeout) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise GemmaConfigError("Gemma response exceeds maximum size.")
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise GemmaConfigError("Gemma response is not an object.")
        return obj


def usage(response):
    u = response.get("usageMetadata")
    if not isinstance(u, dict):
        return None
    def count(name):
        value = u.get(name)
        return value if type(value) is int and value >= 0 else None
    prompt, visible, thoughts = (count(k) for k in ("promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount"))
    # Native REST reports candidate output and thoughts separately. Normalize to
    # completion including thoughts, as expected by the frozen benchmark meter.
    completion = None if visible is None else visible + (thoughts or 0)
    # A reported total may include additional billable output/overhead; retain it
    # conservatively if visible/think metadata are incomplete.
    total = count("totalTokenCount")
    if total is not None and prompt is not None and total >= prompt:
        completion = max(completion or 0, total - prompt)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "reasoning_tokens": thoughts}


def parse_response(response):
    candidates = response.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 1 or not isinstance(candidates[0], dict):
        raise GemmaConfigError("Gemma returned no single completion candidate.")
    c = candidates[0]
    content = c.get("content") or {}
    parts = content.get("parts", []) if isinstance(content, dict) else []
    if not isinstance(parts, list):
        raise GemmaConfigError("Gemma returned invalid completion parts.")
    # Never concatenate internal thoughts, tool calls or non-text content.
    text = "".join(p["text"] for p in parts if isinstance(p, dict)
                   and not p.get("thought") and isinstance(p.get("text"), str))
    raw_reason = c.get("finishReason")
    reason = {"STOP": "stop", "MAX_TOKENS": "length"}.get(raw_reason,
        "other" if raw_reason is not None else None)
    # Do not turn blocked/safety/unknown finish reasons into usable answers.
    if reason == "other":
        text = ""
    return _ChatResp(text, reason, usage(response))


class GemmaCompat:
    def __init__(self, transport, settings):
        self._transport, self.settings = transport, settings

    def groq_budget(self):
        return self.settings.budget

    def chat(self, model, messages, format=None, options=None, *, vision=False, **_):
        checked_model(model)
        if vision:
            raise GemmaConfigError("Ce profil n'autorise pas la vision cloud.")
        if estimate_prompt_tokens(messages, format) > self.groq_budget().prompt_limit:
            raise ValueError("Gemma text request exceeds context budget")
        prepared = _prepared_messages(messages, format)
        system, contents = [], []
        for m in prepared:
            role = m.get("role")
            part = {"text": m["content"]}
            if role == "system" and not contents:
                system.append(part)
            elif role in ("user", "assistant"):
                contents.append({"role": "model" if role == "assistant" else "user", "parts": [part]})
            else:
                raise ValueError("unsupported native Google role/order")
        if not contents or contents[0]["role"] != "user":
            raise ValueError("native Google requires a user message")
        config = {"maxOutputTokens": self.groq_budget().completion_tokens,
                  "thinkingConfig": {"thinkingLevel": self.settings.gemma_reasoning if model == GEMMA else "low"}}
        # Gemma's free API JSON MIME support is not established; require the
        # existing schema-in-prompt and strict local validation instead.
        if model == LITE and isinstance(format, dict):
            config["responseMimeType"] = "application/json"
        payload = {"contents": contents, "generationConfig": config}
        if system:
            payload["systemInstruction"] = {"parts": system}
        return parse_response(self._transport.send(model, payload, TEXT_TIMEOUT))


def make_client(settings=None):
    load_dotenv(ROOT / ".env")
    token = os.environ.get("GEMINI_API_KEY", "").strip()
    if not token:
        raise GemmaConfigError("GEMINI_API_KEY absent dans .env.")
    settings = settings or GemmaSettings.from_env()
    return GemmaCompat(NativeTransport(token), settings), settings.model


def build_agent(conn, timeout_s=60, *, judge=True, mcp=True, clip=None,
                adaptive_retrieval=None, photo_clip=None, cloud_vision=False,
                settings=None, client=None, clock=None):
    if cloud_vision:
        raise GemmaConfigError("Vision cloud non disponible dans le profil Gemma.")
    settings = settings or GemmaSettings.from_env()
    if client is None:
        client, _ = make_client(settings)
    # Reuse the exact same Gemini graph builder, supplying our transport and
    # settings explicitly. Never enter its Hydrogen image path.
    return legacy.build_agent(conn, timeout_s, judge=judge, mcp=mcp, clip=clip,
        adaptive_retrieval=adaptive_retrieval, photo_clip=photo_clip, cloud_vision=False,
        settings=settings, client=client, clock=clock)


def run_request(question, user, audit, *, image=None, equipment_id=None, judge=True,
                timeout_s=60, backend="gemma", manual_id=None):
    from MantiClone.agent.graph import run_agent
    from MantiClone.ingest.load import connect
    from MantiClone.agent.timing import collect
    from gemma_provider.quota import GemmaQuota
    if backend != "gemma":
        raise GemmaConfigError("Backend Gemma explicite requis.")
    t0 = time.time()
    settings = GemmaSettings.from_env()
    with GemmaQuota() as quota, connect() as conn:
        client, _ = make_client(settings)
        graph, prompt, model = build_agent(conn, timeout_s, judge=judge, settings=settings,
                                           client=quota.wrap(client), clock=quota.processing_clock)
        with collect() as calls:
            out = run_agent(graph, question, user, image=image, equipment_id=equipment_id, manual_id=manual_id)
        if quota.stop_reason:
            raise GemmaConfigError(quota.stop_reason)
    elapsed = time.time() - t0
    rid = audit.log_request(out, user, question, elapsed, prompt=prompt["version"], model=model, judge=judge)
    return {"out": out, "question": question, "elapsed": elapsed, "request_id": rid,
            "prompt": prompt["version"], "model": model, "calls": calls}
