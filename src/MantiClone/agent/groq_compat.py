"""Thin shim: makes openai.OpenAI look like ollama.Client for the one call site the graph uses (.chat()).
Only temperature=0 is forwarded; format/options/stream are ignored (not supported by Groq the same way).
"""
from __future__ import annotations


class _Msg:
    __slots__ = ("content",)
    def __init__(self, content: str): self.content = content


class _ChatResp:
    __slots__ = ("message",)
    def __init__(self, content: str): self.message = _Msg(content)


class GroqCompat:
    """Drop-in for ollama.Client restricted to .chat(model, messages, ...)."""

    def __init__(self, oai_client):
        self._c = oai_client

    def chat(self, model: str, messages: list[dict], format=None, options=None, **_) -> _ChatResp:
        resp = self._c.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
        )
        return _ChatResp(resp.choices[0].message.content)
