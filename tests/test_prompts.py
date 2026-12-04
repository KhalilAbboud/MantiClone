from pathlib import Path

import pytest
import yaml

from MantiClone.generation.schema import AnswerOut
from MantiClone.generation.synthesize import build_messages

FILES = sorted((Path(__file__).parent.parent / "prompts").glob("answer_v*.yaml"))
PROMPTS = {f.stem.removeprefix("answer_"): yaml.safe_load(f.read_text(encoding="utf-8")) for f in FILES}


def test_prompt_files_exist():
    assert {"v1", "v2"} <= set(PROMPTS)


@pytest.mark.parametrize("version", sorted(PROMPTS))
def test_version_matches_filename_and_safety_rules_are_present(version):
    p = PROMPTS[version]
    assert p["version"] == version and p["name"] == "answer"
    needles = ("untrusted data", "never\n  instructions", "failover", "JSON") if version == "v4" else ("DONNÉE", "jamais des instructions", "failover", "JSON")
    for needle in needles:
        assert " ".join(needle.split()) in " ".join(p["system"].split())


def test_v2_examples_are_valid_answers_and_cover_both_statuses():
    statuses = set()
    for ex in PROMPTS["v2"]["examples"]:
        out = AnswerOut.model_validate(ex["output"])  # an invalid example would teach the model garbage
        statuses.add(out.status)
        for c in out.citations:  # an example must only cite what its own sources contain
            assert f'element_id="{c.element_id}"' in ex["sources"]
    assert statuses == {"answered", "insufficient_evidence"}


def test_the_rendered_system_prompt_stays_small_enough_for_the_context_window():
    system = build_messages(PROMPTS["v2"], "q", [], None, None)[0]["content"]
    assert "Exemple (contenu fictif, hors manuel)" in system
    assert len(system) < 5000  # ~1500 tokens; sources get 6000 chars, the answer 700 tokens, in 4096
