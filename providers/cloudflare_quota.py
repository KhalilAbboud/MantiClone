"""One shared Cloudflare neuron ledger, independent of the Groq token ledger.

Published prices are estimates for uncached input/output tokens. Reserve before
sending; retain the reserve on uncertain/error/vision responses; reconcile
successful text usage with a 10% cushion. All CF models share one budget.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

from MantiClone.agent.groq_compat import REQUEST_HEADROOM, estimate_prompt_tokens
from MantiClone.evaluation.quota import Quota, QuotaLimits
from providers.cloudflare_backend import ROOT, OSS120, OSS20, QWEN, checked_model

# Neurons per million tokens, Workers AI pricing page (2026-12-07).
RATES = {OSS120: (31818, 68182), OSS20: (18182, 27273), QWEN: (40909, 290909)}
LIMITS = QuotaLimits(tpm=2500, tpd=8000, rpm=20, rpd=500)  # tpm/tpd fields count neurons here
POLICY = "cloudflare_shared_neurons_rolling_v1"
LEDGER = ROOT / "eval/results/.cloudflare_quota.json"
SHARED_BUCKET = "cloudflare-shared"
IMAGE_QUOTA_ESTIMATE = 4096  # deliberately conservative, not an exact provider rate


def neurons(model, input_tokens, output_tokens):
    checked_model(model)
    a, b = RATES[model]
    return max(1, math.ceil((input_tokens * a + output_tokens * b) / 1_000_000))


def reservation(kwargs):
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
                    raise ValueError("unexpected Cloudflare message part")
            text = "\n".join(parts)
        else:
            raise ValueError("unexpected Cloudflare content")
        texts.append({"role": m["role"], "content": text})
    cap = kwargs.get("max_completion_tokens", kwargs.get("max_tokens"))
    if type(cap) is not int or cap <= 0 or images > 1:
        raise ValueError("unbounded Cloudflare request")
    inp = estimate_prompt_tokens(texts) + REQUEST_HEADROOM + images * IMAGE_QUOTA_ESTIMATE
    return neurons(kwargs["model"], inp, cap), bool(images)


class CloudflareQuota(Quota):
    def __init__(self, path=LEDGER, limits=LIMITS, **kwargs):
        super().__init__(path, limits, **kwargs)

    def __enter__(self):
        super().__enter__()
        if any(r["model"] != SHARED_BUCKET for r in self.records):
            self.__exit__(None, None, None)
            raise ValueError("unexpected model bucket in Cloudflare ledger")
        return self

    def wrap(self, client):
        original = client._c.chat.completions.create

        def create(**kw):
            reserved, image = reservation(kw)
            record = self.admit(SHARED_BUCKET, reserved)
            attempt = {"model": kw["model"], "reserved_neurons": reserved,
                       "estimated_usage_neurons": None, "usage_tokens": None, "http_status": None}
            self.attempts.append(attempt)
            try:
                response = original(**kw)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                attempt["http_status"] = status if type(status) is int else None
                # An infrastructure/contract failure is not a benchmark verdict.
                self.stop(f"Cloudflare provider returned HTTP {status}" if type(status) is int else
                          f"Cloudflare transport failed ({type(exc).__name__})")
            usage = getattr(response, "usage", None)
            a, b = getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)
            if type(a) is int and type(b) is int and a > 0 and b >= 0:
                actual = neurons(kw["model"], a, b)
                attempt.update(usage_tokens=a+b, estimated_usage_neurons=actual)
                # Vision token accounting is not verified; do not release image reservations.
                record["tokens"] = max(reserved if image else 1, math.ceil(actual * 1.1))
                self._save()
            return response

        client._c = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return client
