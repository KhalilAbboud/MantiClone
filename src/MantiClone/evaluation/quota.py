"""Benchmark-only, conservative rolling quotas for actual Groq SDK attempts.

Run one benchmark process at a time; the exclusive lock prevents overlapping
benchmark writers. Other applications using the same Groq account are not metered.
Reserve input estimate + output cap + headroom, persist before dispatch, and
retain the reservation on uncertain/error responses. No request content is stored.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

from MantiClone.agent.groq_compat import (
    REQUEST_HEADROOM, VISION_IMAGE_TOKENS, estimate_prompt_tokens,
)


class QuotaStop(RuntimeError):
    """A pacing/configuration/provider stop, not a model-quality verdict."""


@dataclass(frozen=True)
class QuotaLimits:
    tpm: int = 6000
    tpd: int = 160000
    rpm: int = 25
    rpd: int = 800

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in asdict(self).values()):
            raise ValueError("quota limits must be positive integers")


def reservation(kwargs):
    """Estimate already-prepared SDK messages; charge images, not base64 bytes."""
    texts, images = [], 0
    for m in kwargs["messages"]:
        content = m.get("content", "")
        if isinstance(content, str):
            texts.append({"role": m["role"], "content": content})
        elif isinstance(content, list):
            chunks = []
            for item in content:
                if item.get("type") == "text":
                    chunks.append(item["text"])
                elif item.get("type") == "image_url":
                    images += 1
                else:
                    raise ValueError("unexpected multimodal part in quota estimate")
            texts.append({"role": m["role"], "content": "\n".join(chunks)})
        else:
            raise ValueError("unexpected message type in quota estimate")
    cap = kwargs["max_completion_tokens"]
    if type(cap) is not int or cap <= 0:
        raise ValueError("missing bounded completion reserve")
    return estimate_prompt_tokens(texts) + images * VISION_IMAGE_TOKENS + cap + REQUEST_HEADROOM


class Quota:
    def __init__(self, path, limits=QuotaLimits(), *, now=time.time, clock=time.monotonic, sleep=time.sleep):
        self.path = Path(path)
        self.lock = self.path.with_suffix(".lock")
        self.limits, self.now, self.clock, self.sleep = limits, now, clock, sleep
        self.records, self.attempts = [], []
        self.wait_s, self.stop_reason = 0.0, None
        self._entered = False

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with self.lock.open("x", encoding="utf-8") as f:
                f.write(str(os.getpid()))
        except FileExistsError:
            raise ValueError("quota ledger is locked; stop other benchmark processes first") from None
        self._entered = True
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(data, list):
                    raise ValueError("invalid quota ledger")
                for row in data:
                    if (not isinstance(row, dict) or set(row) != {"at", "model", "tokens"}
                            or not isinstance(row["at"], (int, float)) or not math.isfinite(row["at"])
                            or not isinstance(row["model"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,100}", row["model"])
                            or type(row["tokens"]) is not int or row["tokens"] <= 0):
                        raise ValueError("invalid quota ledger entry")
                self.records = data
            self._prune()
            self._save()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        if self._entered:
            self.lock.unlink(missing_ok=True)
            self._entered = False

    def _prune(self):
        now = self.now()
        if any(r["at"] > now + 1 for r in self.records):
            raise ValueError("system clock moved backwards; check quota ledger")
        self.records = [r for r in self.records if r["at"] > now - 86400]

    def _save(self):
        temp = self.path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as f:
            json.dump(self.records, f, allow_nan=False, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        temp.replace(self.path)

    def begin_case(self):
        self.attempts = []
        self.wait_s = 0.0
        # No reset of stop_reason: a provider stop is terminal for the batch.

    def processing_clock(self):
        return self.clock() - self.wait_s

    def stop(self, reason):
        self.stop_reason = reason
        raise QuotaStop(reason)

    def admit(self, model, tokens):
        if not self._entered:
            raise RuntimeError("quota ledger not acquired")
        if self.stop_reason:
            raise QuotaStop(self.stop_reason)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,100}", model):
            raise ValueError("invalid quota model identifier")
        lim = self.limits
        if tokens > min(lim.tpm, lim.tpd):
            self.stop("request reservation exceeds configured quota")
        while True:
            self._prune()
            now = self.now()
            day = [r for r in self.records if r["model"] == model]
            if len(day) + 1 > lim.rpd or sum(r["tokens"] for r in day) + tokens > lim.tpd:
                self.stop("rolling 24-hour benchmark quota reached")
            minute = sorted((r for r in day if r["at"] > now - 60), key=lambda r: r["at"])
            if len(minute) + 1 <= lim.rpm and sum(r["tokens"] for r in minute) + tokens <= lim.tpm:
                break
            delay = max(.05, minute[0]["at"] + 60.05 - now)
            start = self.clock()
            self.sleep(delay)
            self.wait_s += max(0.0, self.clock() - start)
        rec = {"at": self.now(), "model": model, "tokens": tokens}
        self.records.append(rec)
        self._save()  # reserve before the request (including crash/transport failure)
        return rec

    def wrap(self, client):
        """Attach only to the benchmark's GroqCompat instance, at the SDK boundary."""
        original = client._c.chat.completions.create

        def create(**kwargs):
            model = kwargs["model"]
            tokens = reservation(kwargs)
            record = self.admit(model, tokens)
            attempt = {"model": model, "reserved_tokens": tokens, "usage_tokens": None, "http_status": None}
            self.attempts.append(attempt)
            try:
                response = original(**kwargs)
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                attempt["http_status"] = status if type(status) is int else None
                if status == 429:
                    # Stop immediately, without hiding the 429 behind GroqCompat retries.
                    self.stop("provider returned HTTP 429")
                raise
            usage = getattr(response, "usage", None)
            a, b = getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)
            if type(a) is int and type(b) is int and a >= 0 and b >= 0:
                attempt["usage_tokens"] = a + b
                # Preserve the conservative reserve for provider-side accounting;
                # increase it if observed usage exceeded the estimate.
                record["tokens"] = max(tokens, a + b)
                self._save()
            return response

        client._c = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        return client


def record_stop(directory, case_id, quota):
    """Keep interrupted attempts outside the scored rows, so resume retries the case."""
    event = {"id": case_id, "reason": quota.stop_reason, "attempts": quota.attempts,
             "quota_wait_s": round(quota.wait_s, 4), "at": quota.now()}
    with (Path(directory) / "quota_stops.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
