import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from MantiClone.agent import runtime
from MantiClone.generation import synthesize as syn
from MantiClone.generation.schema import AnswerOut
from MantiClone.retrieval.evidence import Evidence

ROOT = Path(__file__).parent.parent
PROMPT = {"system": "s", "examples": []}


def ev(eid, modality="text", text="t", page=3, path=None):
    return Evidence(eid, "SAN-MAN-001", "1.1", page, modality, text, None, path, [], "r")


@pytest.fixture
def figs(tmp_path):
    out = {}
    for name, color, size in (("FIG-A", "red", (2000, 1000)), ("FIG-B", "blue", (300, 200))):
        p = tmp_path / f"{name}.png"
        Image.new("RGB", size, color).save(p)
        out[name] = str(p)
    return out


def png_size(data: bytes):
    return Image.open(io.BytesIO(data)).size


# ---- which figures, how big ------------------------------------------------------------------------------------------
def test_the_first_figure_among_the_sources_is_attached_and_shrunk(figs):
    evidence = [ev("T-1"), ev("FIG-A", "figure", path=figs["FIG-A"]), ev("FIG-B", "figure", path=figs["FIG-B"])]
    one = syn.figure_images(evidence, 1)
    assert [e.element_id for e, _ in one] == ["FIG-A"] and png_size(one[0][1]) == (640, 320)  # aspect ratio kept
    two = syn.figure_images(evidence, 2)
    assert [e.element_id for e, _ in two] == ["FIG-A", "FIG-B"] and png_size(two[1][1]) == (300, 200)  # never enlarged
    assert syn.figure_images(evidence, 0) == []


def test_the_side_is_a_parameter_with_a_default_of_640(figs):
    evidence = [ev("FIG-A", "figure", path=figs["FIG-A"])]
    assert png_size(syn.figure_images(evidence, 1)[0][1])[0] == 640
    assert png_size(syn.figure_images(evidence, 1, max_side=200)[0][1])[0] == 200


def test_a_missing_file_a_text_element_and_a_figure_without_path_are_skipped(figs):
    evidence = [ev("FIG-X", "figure", path="/nonexistent/x.png"), ev("FIG-N", "figure"), ev("T-1", path=figs["FIG-A"]),
                ev("FIG-B", "figure", path=figs["FIG-B"])]
    assert [e.element_id for e, _ in syn.figure_images(evidence, 2)] == ["FIG-B"]


def test_a_figure_cut_from_the_prompt_is_not_attached_either(figs):
    evidence = [ev("T-1", text="x" * (syn.MAX_SOURCE_CHARS + 100)), ev("FIG-A", "figure", path=figs["FIG-A"])]
    assert [e.element_id for e in syn.shown_evidence(evidence)] == ["T-1"]
    assert syn.figure_images(evidence, 1) == []  # same rule as citations: only what the model is shown


# ---- the message --------------------------------------------------------------------------------------------------------------
def test_the_picture_travels_with_the_user_message_and_is_announced(figs):
    evidence = [ev("FIG-A", "figure", path=figs["FIG-A"], page=9)]
    figures = syn.figure_images(evidence, 1)
    system, user = syn.build_messages(PROMPT, "Que montre le schéma ?", evidence, None, None, figures)
    assert "images" not in system and user["images"] == [figures[0][1]]
    assert "Image jointe : schéma FIG-A (page 9), image originale du manuel ; si tu t'en sers, cite FIG-A." in user["content"]
    assert user["content"].index("Image jointe") < user["content"].index("SOURCES")


def test_without_figures_the_message_is_what_it_was():
    msgs = syn.build_messages(PROMPT, "Question ?", [ev("T-1")], None, None)
    assert "images" not in msgs[1] and "Image jointe" not in msgs[1]["content"]
    assert msgs == syn.build_messages(PROMPT, "Question ?", [ev("T-1")], None, None, [])


class Client:
    def __init__(self):
        self.messages = None

    def chat(self, **kw):
        self.messages = kw["messages"]
        good = '{"status": "insufficient_evidence", "answer": "x"}'
        return SimpleNamespace(message=SimpleNamespace(content=good), prompt_eval_count=100)


def test_the_synthesize_function_attaches_images_only_when_asked(figs):
    evidence = [ev("FIG-A", "figure", path=figs["FIG-A"])]
    off, on = Client(), Client()
    assert isinstance(syn.make_synthesize_fn(off, "m", PROMPT)("q", evidence, None, None), AnswerOut)
    syn.make_synthesize_fn(on, "m", PROMPT, images=1)("q", evidence, None, None)
    assert "images" not in off.messages[1] and len(on.messages[1]["images"]) == 1
    nothing = Client()
    syn.make_synthesize_fn(nothing, "m", PROMPT, images=1)("q", [ev("T-1")], None, None)  # no figure among the sources
    assert "images" not in nothing.messages[1]


# ---- the agent: off until measured -----------------------------------------------------------------------------------------------
@pytest.fixture
def wiring(monkeypatch):
    calls = []
    monkeypatch.chdir(ROOT)
    for var in ("MAINTIDOC_IMAGES", "MAINTIDOC_CLIP", "ANSWER_PROMPT", "VLM_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(runtime, "make_client", lambda backend="ollama": (object(), "fake-model"))
    monkeypatch.setattr(runtime, "default_embedder", lambda: None)
    monkeypatch.setattr(runtime, "make_retrieve_fn", lambda conn, emb, **kw: (lambda q, g: []))
    monkeypatch.setattr(runtime, "make_fetch_tickets_fn", lambda: (lambda eq, user: []))
    monkeypatch.setattr(runtime, "make_synthesize_fn", lambda client, model, prompt, images=0: calls.append(images) or (lambda *a: None))
    return calls, monkeypatch


def test_figures_are_off_by_default_on_with_the_env_switch_capped_at_two_and_the_argument_wins(wiring):
    calls, monkeypatch = wiring
    runtime.build_agent(None)
    monkeypatch.setenv("MAINTIDOC_IMAGES", "1")
    runtime.build_agent(None)
    monkeypatch.setenv("MAINTIDOC_IMAGES", "5")
    runtime.build_agent(None)
    runtime.build_agent(None, images=0)
    monkeypatch.setenv("MAINTIDOC_IMAGES", "-3")
    runtime.build_agent(None)
    monkeypatch.delenv("MAINTIDOC_IMAGES")
    runtime.build_agent(None, images=2)
    assert calls == [0, 1, 2, 0, 0, 2]
