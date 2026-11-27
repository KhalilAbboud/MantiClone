"""Thin shim: makes openai.OpenAI look like ollama.Client for the one call site the graph uses (.chat()).
Only temperature=0 is forwarded; options/stream are ignored. Ollama's `format` (a JSON schema it enforces) becomes JSON
mode plus the schema written into the system message: JSON mode alone guarantees valid JSON, not the field names.
"""
from __future__ import annotations

import json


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

    def __init__(self, oai_client):
        self._c = oai_client

    def chat(self, model: str, messages: list[dict], format=None, options=None, **_) -> _ChatResp:
        kwargs = {}
        messages = [{k: v for k, v in m.items() if k != "images"} for m in messages]  # no vision here: never sent
        if isinstance(format, dict):
            kwargs["response_format"] = {"type": "json_object"}
            messages = _with_schema(messages, format)
        resp = self._c.chat.completions.create(model=model, messages=messages, temperature=0, **kwargs)
        choice = resp.choices[0]  # "length" in finish_reason means the answer was cut off
        return _ChatResp(choice.message.content or "", getattr(choice, "finish_reason", None), _usage(resp))  # may be empty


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
