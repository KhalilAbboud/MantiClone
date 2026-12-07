"""Local GEMINI safety caps, not a claim about GEMINI account entitlements.

One rolling ledger with separate model buckets, shared by app/trace/benchmark.
No automatic retries, billing changes, or provider fallback. Persist a reserve
before sending, reconcile known successful text usage; retain uncertain/image
reserves. API errors interrupt benchmark cases rather than score them.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

from MantiClone.agent.groq_compat import REQUEST_HEADROOM, estimate_prompt_tokens
from MantiClone.evaluation.quota import Quota, QuotaLimits
from gemini_provider.backend import ROOT, MODELS, checked_model

# User dashboard: 5 RPM / 250k input TPM / 20 RPD per model.
# Use 4 / 200k / 18 rolling 24h. tpd is only an internal upper bound,
# not a published daily token allowance. Reserve combined input and output.
LIMITS = QuotaLimits(tpm=200000, tpd=3600000, rpm=4, rpd=18)
POLICY = "gemini_per_model_rolling_v1"
LEDGER = ROOT / "eval/results/.gemini_quota.json"
IMAGE_QUOTA_ESTIMATE = 4096  # estimate, not Google billing information


def reservation(kwargs):
    checked_model(kwargs["model"])
    texts, images = [], 0
    for m in kwargs["messages"]:
        content = m["content"]
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts = []
            for part in content:
                if part.get("type") == "text":
                    parts.append(part["text"])
                elif part.get("type") == "image_url":
                    images += 1
                else:
                    raise ValueError("unexpected GEMINI message part")
            text = "\n".join(parts)
        else:
            raise ValueError("unexpected GEMINI content")
        texts.append({"role": m["role"], "content": text})
    cap = kwargs.get("max_tokens")
    if type(cap) is not int or cap <= 0 or images > 1:
        raise ValueError("unbounded GEMINI request")
    return estimate_prompt_tokens(texts) + REQUEST_HEADROOM + images * IMAGE_QUOTA_ESTIMATE + cap, bool(images)


class GeminiQuota(Quota):
    def __init__(self, path=LEDGER, limits=LIMITS, **kwargs):
        super().__init__(path, limits, **kwargs)

    def __enter__(self):
        super().__enter__()
        if any(r["model"] not in MODELS for r in self.records):
            self.__exit__(None, None, None)
            raise ValueError("unexpected model bucket in GEMINI ledger")
        return self

    def wrap(self, client):
        original = client._c.chat.completions.create

        def create(**kw):
            reserved, image = reservation(kw)
            record = self.admit(kw["model"], reserved)
            attempt = {"model": kw["model"], "reserved_tokens": reserved,
                       "usage_tokens": None, "http_status": None}
            self.attempts.append(attempt)
            try:
                response = original(**kw)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                attempt["http_status"] = status if type(status) is int else None
                self.stop(f"GEMINI provider returned HTTP {status}" if type(status) is int else
                          f"GEMINI transport failed ({type(exc).__name__})")
            if not getattr(response, "choices", None):
                self.stop("GEMINI returned no completion choices (pending or invalid response)")
            usage = getattr(response, "usage", None)
            a, b = getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)
            if type(a) is int and type(b) is int and a > 0 and b >= 0:
                actual = a + b
                attempt["usage_tokens"] = actual
                # Completion includes reasoning where the provider reports it; do not add it twice.
                record["tokens"] = max(reserved if image else 1, math.ceil(actual * 1.1))
                self._save()
            return response

        client._c = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return client
