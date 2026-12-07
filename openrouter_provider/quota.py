"""One shared rolling request allowance for all explicit free models.

Use the frozen persistent quota ledger with one unit per attempted request.
Token estimates and actual usage are diagnostic, not a supposed token quota.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

from MantiClone.agent.groq_compat import REQUEST_HEADROOM, estimate_prompt_tokens
from MantiClone.evaluation.quota import Quota, QuotaLimits
from openrouter_provider import backend as op

REQUESTS_PER_MINUTE = 16
REQUESTS_PER_24H = 40
# Both token and request caps in the generic ledger are counted in request units.
LIMITS = QuotaLimits(tpm=REQUESTS_PER_MINUTE, tpd=REQUESTS_PER_24H,
                     rpm=REQUESTS_PER_MINUTE, rpd=REQUESTS_PER_24H)
POLICY = "openrouter_shared_request_rolling_v1"
LEDGER = op.ROOT / "eval/results/.openrouter_quota.json"
SHARED_BUCKET = "openrouter-free-shared"
IMAGE_QUOTA_ESTIMATE = 4096  # diagnostic only, not a provider quota


def reservation(payload):
    op.checked_model(payload["model"])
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
                    raise ValueError("unexpected OpenRouter message part")
            text = "\n".join(parts)
        else:
            raise ValueError("unexpected OpenRouter content")
        texts.append({"role": m["role"], "content": text})
    cap = payload.get("max_tokens")
    if type(cap) is not int or cap <= 0 or images > 1 or (images and payload["model"] not in op.VISION_MODELS):
        raise ValueError("unbounded OpenRouter request")
    return estimate_prompt_tokens(texts) + REQUEST_HEADROOM + images * IMAGE_QUOTA_ESTIMATE + cap


class OpenRouterQuota(Quota):
    def __init__(self, path=LEDGER, limits=LIMITS, **kwargs):
        super().__init__(path, limits, **kwargs)

    def __enter__(self):
        super().__enter__()
        if any(r["model"] != SHARED_BUCKET or r["tokens"] != 1 for r in self.records):
            self.__exit__(None, None, None)
            raise ValueError("unexpected request unit or model bucket in OpenRouter ledger")
        return self

    def wrap(self, client):
        original = client._transport.send

        def send(payload, timeout):
            reserved = reservation(payload)
            model = payload["model"]
            self.admit(SHARED_BUCKET, 1)  # persists BEFORE dispatch, including failed attempts
            attempt = {"model": model, "reserved_tokens": reserved, "usage_tokens": None, "http_status": None}
            self.attempts.append(attempt)
            try:
                response = original(payload, timeout)
            except op.OpenRouterHTTPError as exc:
                attempt["http_status"] = exc.status_code
                self.stop(str(exc))
            except Exception as exc:
                self.stop(f"OpenRouter transport failed ({type(exc).__name__})")
            try:
                parsed = op.parse_response(response, model)
            except op.OpenRouterConfigError as exc:
                self.stop(str(exc))
            except (ValueError, TypeError, AttributeError):
                self.stop("OpenRouter returned an invalid or interrupted completion response")
            # Record validated model revision and a short provider identifier, not
            # arbitrary request/response content or provider error descriptions.
            attempt["resolved_model"] = response["model"]
            provider = response.get("provider")
            if isinstance(provider, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._/-]{0,79}", provider):
                attempt["provider"] = provider
            usage = parsed.usage or {}
            a, b = usage.get("prompt_tokens"), usage.get("completion_tokens")
            if type(a) is int and type(b) is int and a >= 0 and b >= 0:
                attempt["usage_tokens"] = a + b
            # No reconciliation: each request always consumes one request unit.
            return response

        client._transport = SimpleNamespace(send=send)
        return client
