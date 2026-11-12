"""Login: identity and groups come from a user store with salted PBKDF2 hashes, never from a command-line flag.
Local file store (data/users.json, git-ignored); a failed-login lockout slows guessing."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path

ITERATIONS = 600_000
MAX_ITERATIONS = 5_000_000  # a tampered file must not make us hash for minutes
NAME = re.compile(r"[A-Za-z0-9_.-]{1,40}")


class LoginError(Exception):
    def __init__(self, message: str, kind: str = "invalid"):
        super().__init__(message)
        self.kind = kind  # "invalid" | "locked"


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def hash_password(password: str, iterations: int = ITERATIONS, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    return f"pbkdf2_sha256${iterations}${_b64(salt)}${_b64(dk)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, it, salt, dk = stored.split("$")
        iterations = int(it)
        if algo != "pbkdf2_sha256" or not 1 <= iterations <= MAX_ITERATIONS:
            return False
        salt, expected = base64.b64decode(salt), base64.b64decode(dk)
    except Exception:
        return False
    return hmac.compare_digest(hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations), expected)


class UserStore:
    MAX_FAILURES = 5
    LOCK_SECONDS = 300

    def __init__(self, path: str | Path | None = None, iterations: int = ITERATIONS, clock=time.time):
        self.path = Path(path or os.environ.get("USERS_FILE", "data/users.json"))
        self.iterations, self.clock = iterations, clock

    def _load(self) -> dict:
        if not self.path.exists():
            return {"users": {}}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)  # atomic: a crash never leaves a half-written store

    def add_user(self, user: str, password: str, groups: list[str], replace: bool = False) -> None:
        if not NAME.fullmatch(user):
            raise ValueError("invalid user name")
        if len(password) < 8:
            raise ValueError("password too short (8+ characters)")
        if not groups or not all(NAME.fullmatch(g) for g in groups):
            raise ValueError("at least one valid group is required")
        data = self._load()
        if user in data["users"] and not replace:
            raise ValueError("user already exists")
        data["users"][user] = {"hash": hash_password(password, self.iterations), "groups": sorted(set(groups)),
                               "failures": 0, "locked_until": 0}
        self._save(data)

    def remove_user(self, user: str) -> bool:
        data = self._load()
        found = data["users"].pop(user, None) is not None
        if found:
            self._save(data)
        return found

    def list_users(self) -> dict[str, list[str]]:
        return {u: r["groups"] for u, r in sorted(self._load()["users"].items())}

    def authenticate(self, user: str, password: str) -> dict:
        data = self._load()
        rec, now = data["users"].get(user), self.clock()
        if rec and rec.get("locked_until", 0) > now:
            raise LoginError("trop d'échecs : réessayez plus tard", "locked")
        # unknown user: hash anyway so the response time does not reveal which names exist
        ok = verify_password(password, rec["hash"] if rec else hash_password("x", self.iterations))
        if not rec or not ok:
            if rec:
                rec["failures"] = rec.get("failures", 0) + 1
                if rec["failures"] >= self.MAX_FAILURES:
                    rec["failures"], rec["locked_until"] = 0, now + self.LOCK_SECONDS
                self._save(data)
            raise LoginError("identifiants invalides")
        if rec.get("failures") or rec.get("locked_until"):
            rec["failures"], rec["locked_until"] = 0, 0
            self._save(data)
        return {"id": user, "groups": list(rec["groups"])}
