"""Shared local safety caps for Z.ai, not advertised account limits.

Reserve before dispatch, reconcile known text usage, retain uncertain/image
reserves, stop on provider failures and keep interrupted benchmark cases pending.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

from MantiClone.agent.groq_compat import REQUEST_HEADROOM, estimate_prompt_tokens
from MantiClone.evaluation.quota import Quota, QuotaLimits
from zai_provider import backend as za

LIMITS = QuotaLimits(tpm=24000, tpd=240000, rpm=8, rpd=120)
POLICY = "zai_shared_tokens_rolling_v1"
LEDGER = za.ROOT / "eval/results/.zai_quota.json"
SHARED_BUCKET = "zai-shared"
IMAGE_QUOTA_ESTIMATE = 4096  # provisional, not provider billing information


def reservation(payload):
    za.checked_model(payload["model"])
    texts, images = [], 0
    for m in payload["messages"]:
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
                    raise ValueError("unexpected Z.ai message part")
            text = "\n".join(parts)
        else:
            raise ValueError("unexpected Z.ai content")
        texts.append({"role": m["role"], "content": text})
    cap = payload.get("max_tokens")
    if type(cap) is not int or cap <= 0 or images > 1 or (images and payload["model"] != za.VISION):
        raise ValueError("unbounded Z.ai request")
    return estimate_prompt_tokens(texts) + REQUEST_HEADROOM + images * IMAGE_QUOTA_ESTIMATE + cap, bool(images)


class ZaiQuota(Quota):
    def __init__(self, path=LEDGER, limits=LIMITS, **kwargs):
        super().__init__(path, limits, **kwargs)

    def __enter__(self):
        super().__enter__()
        if any(r["model"] != SHARED_BUCKET for r in self.records):
            self.__exit__(None, None, None)
            raise ValueError("unexpected model bucket in Z.ai ledger")
        return self

    def wrap(self, client):
        original = client._transport.send

        def send(payload, timeout):
            reserved, image = reservation(payload)
            model = payload["model"]
            record = self.admit(SHARED_BUCKET, reserved)
            attempt = {"model": model, "reserved_tokens": reserved, "usage_tokens": None, "http_status": None}
            self.attempts.append(attempt)
            try:
                response = original(payload, timeout)
            except za.ZaiHTTPError as exc:
                attempt["http_status"] = exc.status_code
                if exc.business_code is not None:
                    attempt["business_code"] = exc.business_code
                self.stop(str(exc))
            except Exception as exc:
                self.stop(f"Z.ai transport failed ({type(exc).__name__})")
            try:
                parsed = za.parse_response(response, model)
            except (za.ZaiConfigError, ValueError, TypeError, AttributeError):
                self.stop("Z.ai returned an invalid or interrupted completion response")
            usage = parsed.usage or {}
            a, b = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if type(a) is int and type(b) is int and a > 0 and b >= 0:
                actual = a + b
                attempt["usage_tokens"] = actual
                record["tokens"] = max(reserved if image else 1, math.ceil(actual * 1.1))
                self._save()
            return response

        client._transport = SimpleNamespace(send=send)
        return client
