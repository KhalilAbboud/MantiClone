"""heldout2 is the CLEAN test set: well-formed, disjoint from every set used for tuning, and frozen by hash.
If a test below fails because the file changed, do not update the hash: write heldout3 instead."""
import hashlib
import json
from pathlib import Path

from MantiClone.agent.graph import triage

EVAL = Path(__file__).resolve().parents[1] / "eval"
STATUSES = {"answered", "needs_clarification", "insufficient_evidence", "refused", "escalate"}


def load(name):
    return [json.loads(l) for l in (EVAL / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


def test_heldout2_is_frozen():
    raw = (EVAL / "heldout2_set.jsonl").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == (EVAL / "heldout2_set.sha256").read_text().strip(), \
        "heldout2_set.jsonl changed after it was frozen: it is no longer a clean test set"


def test_heldout2_is_well_formed_and_disjoint_from_tuning_sets():
    clean = load("heldout2_set")
    assert len(clean) == 10 and len({i["id"] for i in clean}) == 10
    for other in ("answer_set", "heldout_set"):
        used = load(other)
        assert not {i["id"] for i in clean} & {i["id"] for i in used}
        assert not {i["question"].strip().lower() for i in clean} & {i["question"].strip().lower() for i in used}
    for i in clean:
        assert i["category"] and i["question"] and set(i["expected_status"]) <= STATUSES
        if "answered" in i["expected_status"]:
            assert i.get("must_include") and i.get("max_cites") == 4 and (i.get("cite_any") or i.get("cite_pages")), i["id"]


def test_deterministic_items_route_as_intended():
    expected = {"H21": ("clarify", "needs_clarification"), "H30": ("escalate", "escalate")}
    for i in load("heldout2_set"):
        kind = (triage(i["question"], None) or {}).get("kind")
        assert kind == expected.get(i["id"], (None,))[0], i["id"]
        if i["id"] in expected:
            assert i["expected_status"] == [expected[i["id"]][1]]
