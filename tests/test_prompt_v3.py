"""answer_v3 = answer_v2 + one citation-budget line, nothing else; its examples respect the budget."""
import importlib.util
from pathlib import Path

import yaml

from MantiClone.generation.schema import AnswerOut

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_prompt_v3", ROOT / "scripts" / "make_prompt_v3.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
V2 = (ROOT / "prompts" / "answer_v2.yaml").read_bytes().decode("utf-8")


def test_v3_adds_exactly_one_rule_line():
    d2, d3 = yaml.safe_load(V2), yaml.safe_load(mod.make_v3(V2))
    assert d3["version"] == "v3" and d3["name"] == d2["name"] and d3["examples"] == d2["examples"]
    l2, l3 = d2["system"].splitlines(), d3["system"].splitlines()
    added = [x for x in l3 if x not in l2]
    assert len(added) == 1 and mod.RULE in added[0] and "au plus 4" in added[0]
    assert [x for x in l2 if x not in l3] == []


def test_windows_line_endings_survive():
    crlf = V2.replace("\r\n", "\n").replace("\n", "\r\n")
    out = mod.make_v3(crlf)
    assert out.count("\r\n") == out.count("\n") and yaml.safe_load(out)["version"] == "v3"


def test_examples_are_valid_and_within_the_budget():
    for ex in yaml.safe_load(mod.make_v3(V2))["examples"]:
        assert len(AnswerOut(**ex["output"]).citations) <= 4
