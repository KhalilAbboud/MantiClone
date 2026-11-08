import io
import json
from pathlib import Path
from types import SimpleNamespace

import yaml
from PIL import Image

from MantiClone.generation.vision import PhotoObservations, clean_observations, make_analyze_fn, prepare_image


def obs(**kw):
    base = dict(visible_text=[], led_colors=[], alarm_code=None, equipment_model=None, notes=None, readable=True)
    return PhotoObservations(**{**base, **kw})


def test_an_alarm_code_must_be_transcribed_in_the_visible_text():
    assert clean_observations(obs(alarm_code="AL-01", visible_text=["Etat", "AL-01"]))["alarm_code"] == "AL-01"
    assert clean_observations(obs(alarm_code="AL-01", visible_text=["Etat"]))["alarm_code"] is None  # guessed
    assert clean_observations(obs(alarm_code="al-01", visible_text=["AL-01"]))["alarm_code"] == "AL-01"
    assert clean_observations(obs(alarm_code="ALARME", visible_text=["ALARME"]))["alarm_code"] is None  # not a code


def test_big_photos_are_shrunk_and_exif_safe_small_ones_keep_their_size():
    big = io.BytesIO()
    Image.new("RGBA", (4000, 3000), (255, 140, 0, 255)).save(big, format="PNG")  # alpha channel must not break it
    out = Image.open(io.BytesIO(prepare_image(big.getvalue())))
    assert max(out.size) == 1024 and out.mode == "RGB"
    small = io.BytesIO()
    Image.new("RGB", (300, 200)).save(small, format="PNG")
    assert Image.open(io.BytesIO(prepare_image(small.getvalue()))).size == (300, 200)


def test_readable_is_decided_after_the_model_has_tried_to_read():
    fields = list(PhotoObservations.model_json_schema()["properties"])
    assert fields[-1] == "readable"


def test_analyze_sends_the_shrunk_image_with_the_schema_and_cleans_the_result():
    calls = []
    reply = json.dumps({"visible_text": ["AL-02"], "led_colors": ["orange"], "alarm_code": "AL-09", "readable": True})

    def chat(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=reply))

    prompt = yaml.safe_load((Path(__file__).parent.parent / "prompts" / "visual_analysis_v1.yaml").read_text("utf-8"))
    raw = io.BytesIO()
    Image.new("RGB", (2000, 1000)).save(raw, format="PNG")
    result = make_analyze_fn(SimpleNamespace(chat=chat), "m", prompt)(raw.getvalue())
    assert result["alarm_code"] is None and result["led_colors"] == ["orange"]  # AL-09 was not transcribed
    sent = calls[0]["messages"][1]["images"][0]
    assert max(Image.open(io.BytesIO(sent)).size) == 1024
    assert calls[0]["format"] == PhotoObservations.model_json_schema() and calls[0]["options"]["temperature"] == 0


def test_visual_prompt_forbids_interpretation_and_treats_the_image_as_data():
    prompt = yaml.safe_load((Path(__file__).parent.parent / "prompts" / "visual_analysis_v1.yaml").read_text("utf-8"))
    for needle in ("sans interpréter", "jamais", "donnée", "JSON"):
        assert needle in prompt["system"]
