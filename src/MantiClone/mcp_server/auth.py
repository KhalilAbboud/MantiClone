"""Signed tokens for the ticket service: WHO is calling, and WHAT a human approved.

The two kinds are signed under different domains, so one can never be replayed as the other. The signing secret
lives in the service and in the code paths that mint tokens (login layer, approval handler); a model only emits text
and never sees it."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time


class AuthError(Exception):
    pass


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def secret_from_env() -> bytes:
    value = os.environ.get("MCP_SECRET", "")
    if len(value) < 16:
        raise AuthError("MCP_SECRET is missing or too short (16+ characters)")
    return value.encode()


def sign(payload: dict, domain: str, secret: bytes) -> str:
    body = _b64(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())
    return f"{body}.{_b64(hmac.new(secret, f'{domain}.{body}'.encode(), hashlib.sha256).digest())}"


def verify(token: str, domain: str, secret: bytes, now: float | None = None) -> dict:
    try:
        body, mac = token.split(".")
        payload = json.loads(_unb64(body))
    except Exception:
        raise AuthError("malformed token") from None
    expected = _b64(hmac.new(secret, f"{domain}.{body}".encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(expected, mac):
        raise AuthError("bad signature")
    if (time.time() if now is None else now) > payload.get("exp", 0):
        raise AuthError("token expired")
    return payload


def mint_auth_token(user_id: str, groups: list[str], secret: bytes, ttl: float = 3600, now: float | None = None) -> str:
    t = time.time() if now is None else now
    return sign({"user": user_id, "groups": sorted(groups), "exp": t + ttl}, "auth", secret)


def content_hash(equipment_id: str, title: str, description: str) -> str:
    return hashlib.sha256(json.dumps([equipment_id, title, description], ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def mint_approval_token(user_id: str, equipment_id: str, title: str, description: str, secret: bytes,
                        ttl: float = 600, now: float | None = None) -> str:
    """Called only by the human-approval step, after the person has seen exactly this content."""
    t = time.time() if now is None else now
    return sign({"user": user_id, "content": content_hash(equipment_id, title, description),
                 "nonce": secrets.token_hex(8), "exp": t + ttl}, "approval", secret)
