"""Thin shim: makes openai.OpenAI look like ollama.Client for the one call site the graph uses (.chat()).
Only temperature=0 is forwarded; options/stream are ignored (output limit and reasoning effort come from GROQ_MAX_TOKENS
and GROQ_REASONING). A 429 is retried after the server's retry-after (2 retries, 75 s of waiting at most); anything else,
413 included, is raised at once. Ollama's `format` (a JSON schema it enforces) becomes JSON
mode plus the schema written into the system message: JSON mode alone guarantees valid JSON, not the field names.
"""
from __future__ import annotations

import json
import os
import time

DEFAULT_MAX_TOKENS, DEFAULT_REASONING = 2000, "low"
MAX_RETRIES, MAX_TOTAL_WAIT = 2, 75.0


class _Msg:
    __slots__ = ("content",)
    def __init__(self, content: str): self.content = content


class _ChatResp:
    """Shaped like ollama's reply, plus what Groq reports about how the generation ended."""
    __slots__ = ("message", "finish_reason", "usage")

    def __init__(self, content: str, finish_reason: str | None = None, usage: dict | None = None):
        self.message, self.finish_reason, self.usage = _Msg(content), finish_reason, usage


def _usage(resp) -> dict | None:
    u = getattr(resp, "usage", None)
    if u is None:
        return None
    details = getattr(u, "completion_tokens_details", None)
    return {"prompt_tokens": getattr(u, "prompt_tokens", None), "completion_tokens": getattr(u, "completion_tokens", None),
            "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details is not None else None}


class GroqCompat:
    """Drop-in for ollama.Client restricted to .chat(model, messages, ...)."""

    def __init__(self, oai_client, sleep=time.sleep):
        self._c, self._sleep = oai_client, sleep

    def _create(self, **kw):
        waited = 0.0
        for attempt in range(MAX_RETRIES + 1):
            try:
                return self._c.chat.completions.create(**kw)
            except Exception as e:
                if getattr(e, "status_code", None) != 429 or attempt == MAX_RETRIES:
                    raise
                wait = _retry_after(e, attempt)
                if waited + wait > MAX_TOTAL_WAIT:
                    raise
                self._sleep(wait)
                waited += wait

    def chat(self, model: str, messages: list[dict], format=None, options=None, **_) -> _ChatResp:
        kwargs = {}
        messages = [{k: v for k, v in m.items() if k != "images"} for m in messages]  # no vision here: never sent
        if isinstance(format, dict):
            kwargs["response_format"] = {"type": "json_object"}
            messages = _with_schema(messages, format)
        kwargs["max_completion_tokens"] = _int_env("GROQ_MAX_TOKENS", DEFAULT_MAX_TOKENS)  # reasoning tokens count too
        if model.startswith("openai/gpt-oss"):
            effort = os.environ.get("GROQ_REASONING", DEFAULT_REASONING).strip().lower()
            kwargs["reasoning_effort"] = effort if effort in ("low", "medium", "high") else DEFAULT_REASONING
        resp = self._create(model=model, messages=messages, temperature=0, **kwargs)
        choice = resp.choices[0]  # "length" in finish_reason means the answer was cut off
        return _ChatResp(choice.message.content or "", getattr(choice, "finish_reason", None), _usage(resp))  # may be empty


def _int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


def _retry_after(e, attempt: int) -> float:
    """Seconds to wait: the retry-after header when it is a number, else 5 s, 10 s... (at least 1 s)."""
    headers = getattr(getattr(e, "response", None), "headers", None) or {}
    try:
        return max(1.0, float(headers.get("retry-after")))
    except (TypeError, ValueError):
        return 5.0 * (attempt + 1)


def _with_schema(messages: list[dict], schema: dict) -> list[dict]:
    """A copy of the messages whose system message also states the JSON schema (the caller's list is left alone)."""
    note = ("\n\nRéponds uniquement par un objet JSON valide conforme à ce schéma JSON, sans texte autour :\n"
            + json.dumps(schema, ensure_ascii=False))
    out = [dict(m) for m in messages]
    for m in out:
        if m.get("role") == "system":
            m["content"] = f"{m['content']}{note}"
            return out
    return [{"role": "system", "content": note.strip()}, *out]
