"""Opt-in Qwen visual observations. Pixels and transcriptions are untrusted data.
Only the operator's uploaded image is sent; no document, ticket or user metadata.
"""
from __future__ import annotations

import io
from typing import Annotated, Literal

from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from MantiClone.agent.groq_compat import GROQ_VISION_MODEL
from .vision import PhotoObservations, clean_observations

MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 25_000_000
MAX_SIDE = 1024
ShortText = Annotated[str, StringConstraints(max_length=180)]


class CloudPhotoObservations(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    visible_text: list[ShortText] = Field(max_length=20)
    led_colors: list[Literal["green", "amber", "orange", "red", "blue", "yellow", "white", "unknown"]] = Field(max_length=12)
    alarm_code: Annotated[str, StringConstraints(max_length=12)] | None
    equipment_model: Annotated[str, StringConstraints(max_length=80)] | None
    notes: Annotated[str, StringConstraints(max_length=300)] | None
    readable: bool


def prepare_cloud_image(data: bytes) -> bytes:
    """Re-encode a bounded, single-frame image; discard metadata and composite transparency."""
    if not isinstance(data, bytes) or not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("invalid image size")
    with Image.open(io.BytesIO(data)) as source:
        if source.format not in {"JPEG", "PNG", "WEBP"} or getattr(source, "n_frames", 1) != 1:
            raise ValueError("unsupported photo format")
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("image pixel limit exceeded")
        oriented = ImageOps.exif_transpose(source)
        rgba = oriented.convert("RGBA")
        rgba.thumbnail((MAX_SIDE, MAX_SIDE))
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=90)
        return out.getvalue()


def make_cloud_analyze_fn(client, prompt: dict):
    schema = CloudPhotoObservations.model_json_schema()

    def analyze(image: bytes) -> dict:
        res = client.chat(model=GROQ_VISION_MODEL, format=schema, vision=True,
                          messages=[{"role": "system", "content": prompt["system"]},
                                    {"role": "user", "content": prompt["user"],
                                     "images": [prepare_cloud_image(image)]}])
        if (getattr(res, "finish_reason", None) or getattr(res, "done_reason", None)) not in (None, "stop"):
            raise ValueError("vision output did not finish normally")
        parsed = CloudPhotoObservations.model_validate_json(res.message.content or "")
        result = clean_observations(PhotoObservations.model_validate(parsed.model_dump()))
        # A model guess must not become an equipment identifier.
        model = (result.get("equipment_model") or "").strip()
        if not model or not any(model.casefold() in line.casefold() for line in result["visible_text"]):
            result["equipment_model"] = None
        return result

    return analyze
