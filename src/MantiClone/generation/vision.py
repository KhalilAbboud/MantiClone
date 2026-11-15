"""Photo analysis: the vision model reports what it SEES, never what it means."""
from __future__ import annotations

import io
import re

from PIL import Image, ImageOps
from pydantic import BaseModel

ALARM = re.compile(r"AL-\d{2}")


class PhotoObservations(BaseModel):
    # `readable` comes last: the model judges legibility after it has tried to read the image.
    visible_text: list[str] = []
    led_colors: list[str] = []
    alarm_code: str | None = None
    equipment_model: str | None = None
    notes: str | None = None
    readable: bool


def prepare_image(data: bytes, max_side: int = 1024) -> bytes:
    """Phone photos are huge: fix the orientation and shrink, which also makes the CPU run much faster."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    im.thumbnail((max_side, max_side))
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=90)
    return out.getvalue()


def clean_observations(obs: PhotoObservations) -> dict:
    """An alarm code counts only if it is well formed AND appears in the text the model transcribed."""
    d = obs.model_dump()
    code = (obs.alarm_code or "").strip().upper()
    transcribed = " ".join(obs.visible_text).upper()
    seen = re.search(rf"(?<![A-Z0-9-]){re.escape(code)}(?![A-Z0-9])", transcribed) if code else None  # not inside AL-013
    d["alarm_code"] = code if ALARM.fullmatch(code) and seen else None
    return d


def make_analyze_fn(client, model: str, prompt: dict):
    schema = PhotoObservations.model_json_schema()

    def analyze(image: bytes) -> dict:
        res = client.chat(
            model=model, format=schema, options={"temperature": 0, "num_ctx": 4096, "num_predict": 400},
            messages=[{"role": "system", "content": prompt["system"]},
                      {"role": "user", "content": prompt["user"], "images": [prepare_image(image)]}])
        return clean_observations(PhotoObservations.model_validate_json(res.message.content or ""))

    return analyze
