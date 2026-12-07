"""Per-model rolling safety limits for the two *new* Google model IDs.

These buckets do not overlap the frozen Hydrogen/Flash ledger. No automatic
retry, project rotation or billing changes. UI, smoke, trace and benchmark
share one ledger; uncertain attempts are retained before any dispatch.
"""
from __future__ import annotations

import math
from dataclasses import asdict
from types import SimpleNamespace

from MantiClone.agent.groq_compat import REQUEST_HEADROOM, estimate_prompt_tokens
from MantiClone.evaluation.quota import Quota, QuotaLimits
from gemma_provider import backend as gm

# Dashboard: Gemma 30 RPM, 16k TPM, 14400 RPD; Lite 15 RPM, 250k TPM, 500 RPD.
# Combined tokens conservatively counted. Daily token ceilings are local guards.
LIMITS = {
    gm.GEMMA: QuotaLimits(tpm=12800, tpd=12800 * 1440, rpm=24, rpd=12000),
    gm.LITE: QuotaLimits(tpm=200000, tpd=200000 * 1440, rpm=12, rpd=400),
}
POLICY = "gemma_lite_per_model_rolling_v1"
LEDGER = gm.ROOT / "eval/results/.gemma_quota.json"


def limits_manifest():
    return {model: asdict(lim) for model, lim in LIMITS.items()}


def reservation(payload):
    texts = []
    for role, message in [("system", payload.get("systemInstruction", {})),
                          *((m.get("role"), m) for m in payload["contents"])]:
        parts = message.get("parts", [])
        if any(not isinstance(p.get("text"), str) or set(p) != {"text"} for p in parts):
            raise ValueError("Gemma quota accepts only text parts")
        if parts:
            texts.append({"role": role, "content": "\n".join(p["text"] for p in parts)})
    cap = payload["generationConfig"]["maxOutputTokens"]
    if type(cap) is not int or cap <= 0:
        raise ValueError("unbounded Gemma request")
    return estimate_prompt_tokens(texts) + REQUEST_HEADROOM + cap


class GemmaQuota(Quota):
    def __init__(self, path=LEDGER, *, model_limits=None, **kwargs):
        self.model_limits = dict(LIMITS if model_limits is None else model_limits)
        if set(self.model_limits) != gm.MODELS:
            raise ValueError("invalid Gemma model limits")
        super().__init__(path, self.model_limits[gm.GEMMA], **kwargs)

    def __enter__(self):
        super().__enter__()
        if any(r["model"] not in gm.MODELS for r in self.records):
            self.__exit__(None, None, None)
            raise ValueError("unexpected model bucket in Gemma ledger")
        return self

    def admit(self, model, tokens):
        gm.checked_model(model)
        old = self.limits
        self.limits = self.model_limits[model]
        try:
            return super().admit(model, tokens)
        finally:
            self.limits = old

    def wrap(self, client):
        original = client._transport.send
        def send(model, payload, timeout):
            reserved = reservation(payload)
            record = self.admit(model, reserved)
            attempt = {"model": model, "reserved_tokens": reserved,
                       "usage_tokens": None, "http_status": None}
            self.attempts.append(attempt)
            try:
                response = original(model, payload, timeout)
            except Exception as exc:
                status = getattr(exc, "code", getattr(exc, "status_code", None))
                attempt["http_status"] = status if type(status) is int else None
                self.stop(f"Google provider returned HTTP {status}" if type(status) is int else
                          f"Google transport failed ({type(exc).__name__})")
            try:
                parsed = gm.parse_response(response)
            except (gm.GemmaConfigError, AttributeError, TypeError, ValueError):
                self.stop("Google returned an invalid completion response")
            usage = parsed.usage or {}
            a, b = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if type(a) is int and type(b) is int and a > 0 and b >= 0:
                actual = a + b
                attempt["usage_tokens"] = actual
                record["tokens"] = max(1, math.ceil(actual * 1.1))
                self._save()
            return response
        client._transport = SimpleNamespace(send=send)
        return client
