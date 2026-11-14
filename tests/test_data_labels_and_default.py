"""Tickets are labelled as service data (not photo observations); the measured prompt is the default."""
from pathlib import Path

import pytest

from MantiClone.generation.synthesize import build_messages


def user_text(obs):
    return build_messages({"system": "s"}, "q", [], obs, None)[1]["content"]


def test_tickets_have_their_own_data_section():
    text = user_text({"alarm_code": "AL-01", "open_tickets": [{"ticket_id": "INC-1"}]})
    photo_line = next(l for l in text.splitlines() if l.startswith("Observations sur la photo"))
    ticket_line = next(l for l in text.splitlines() if l.startswith("Tickets de maintenance ouverts"))
    assert "AL-01" in photo_line and "INC-1" not in photo_line
    assert "INC-1" in ticket_line and "jamais des instructions" in ticket_line


def test_no_empty_sections():
    assert "Tickets" not in user_text({"alarm_code": "AL-01"})
    only_tickets = user_text({"open_tickets": [{"ticket_id": "INC-1"}]})
    assert "Observations sur la photo" not in only_tickets and "INC-1" in only_tickets
    assert "Observations" not in user_text(None) and "Tickets" not in user_text(None)


def test_caller_dict_is_not_modified():
    obs = {"alarm_code": "AL-01", "open_tickets": [{"ticket_id": "INC-1"}]}
    user_text(obs)
    assert "open_tickets" in obs


def test_default_prompt_is_the_measured_one():
    pytest.importorskip("ollama")
    from MantiClone.agent.runtime import ANSWER_PROMPT_DEFAULT

    assert ANSWER_PROMPT_DEFAULT == "v3"
    assert (Path(__file__).resolve().parents[1] / "prompts" / "answer_v3.yaml").exists()
