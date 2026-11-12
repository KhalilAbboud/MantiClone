"""Login: groups come from the store, passwords are hashed, guessing is slowed, no way to claim a group by flag."""
import json
from pathlib import Path

import pytest

from MantiClone.agent.login import LoginError, UserStore, hash_password, verify_password

IT = 1000  # fast hashes for tests; production default is 600k


class Clock:
    now = 1_000.0

    def __call__(self):
        return self.now


@pytest.fixture
def store(tmp_path):
    return UserStore(tmp_path / "users.json", iterations=IT, clock=Clock())


def test_hash_roundtrip_salted_and_tamper_safe():
    h1, h2 = hash_password("correct horse", IT), hash_password("correct horse", IT)
    assert h1 != h2 and verify_password("correct horse", h1) and not verify_password("wrong", h1)
    for bad in ("", "x", "md5$1$a$b", "pbkdf2_sha256$99999999999$AA==$AA==", "pbkdf2_sha256$0$AA==$AA=="):
        assert not verify_password("correct horse", bad)


def test_groups_come_from_the_store_and_password_is_not_stored(store):
    store.add_user("tech-1", "s3cret-pass", ["maintenance", "maintenance"])
    assert store.authenticate("tech-1", "s3cret-pass") == {"id": "tech-1", "groups": ["maintenance"]}
    assert "s3cret-pass" not in store.path.read_text(encoding="utf-8")
    assert store.list_users() == {"tech-1": ["maintenance"]}


def test_wrong_password_and_unknown_user_look_the_same(store):
    store.add_user("tech-1", "s3cret-pass", ["maintenance"])
    msgs = set()
    for u, p in (("tech-1", "nope"), ("ghost", "s3cret-pass")):
        with pytest.raises(LoginError) as e:
            store.authenticate(u, p)
        msgs.add(str(e.value))
    assert len(msgs) == 1


def test_lockout_after_repeated_failures_then_expires_and_success_resets(store):
    store.add_user("tech-1", "s3cret-pass", ["maintenance"])
    clock = store.clock
    for _ in range(UserStore.MAX_FAILURES):
        with pytest.raises(LoginError):
            store.authenticate("tech-1", "bad")
    with pytest.raises(LoginError) as e:  # locked: even the right password is refused
        store.authenticate("tech-1", "s3cret-pass")
    assert e.value.kind == "locked"
    clock.now += UserStore.LOCK_SECONDS + 1
    assert store.authenticate("tech-1", "s3cret-pass")["id"] == "tech-1"
    data = json.loads(store.path.read_text(encoding="utf-8"))["users"]["tech-1"]
    assert data["failures"] == 0 and data["locked_until"] == 0
    clock.now = 1_000.0


@pytest.mark.parametrize("args", [("bad name", "longenough1", ["g"]), ("u", "short", ["g"]), ("u", "longenough1", []),
                                  ("u", "longenough1", ["bad group"])])
def test_add_user_validates(store, args):
    with pytest.raises(ValueError):
        store.add_user(*args)


def test_duplicate_needs_replace_and_remove_works(store):
    store.add_user("u", "longenough1", ["a"])
    with pytest.raises(ValueError):
        store.add_user("u", "longenough2", ["a"])
    store.add_user("u", "longenough2", ["b"], replace=True)
    assert store.authenticate("u", "longenough2")["groups"] == ["b"]
    assert store.remove_user("u") and not store.remove_user("u") and store.list_users() == {}


def test_store_persists_across_instances(tmp_path):
    UserStore(tmp_path / "u.json", iterations=IT).add_user("u", "longenough1", ["a"])
    assert UserStore(tmp_path / "u.json", iterations=IT).authenticate("u", "longenough1")["groups"] == ["a"]


def test_cli_has_no_group_flag_and_authenticates():
    src = (Path(__file__).resolve().parents[1] / "src/MantiClone/agent/cli.py").read_text(encoding="utf-8")
    assert "--group" not in src and "args.group" not in src
    assert "UserStore().authenticate" in src
