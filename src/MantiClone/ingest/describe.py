"""Describe each figure once with the local VLM and index the description (dense search only).

The description is a machine-generated observation: it lives in elements.meta, never in elements.text,
so citations still quote the manual's own caption.
"""
from __future__ import annotations

import hashlib
import os
import re
import time
from pathlib import Path

import yaml
from dotenv import load_dotenv
from psycopg.types.json import Jsonb

from .extract import Element
from .load import connect, default_embedder, embedding_input

DEFAULT_VLM_MODEL = "qwen3-vl:4b-instruct"  # plain qwen3-vl:4b is a thinking model: empty output under a token cap
PROMPT_FILE = Path("prompts/figure_description_v1.yaml")
CACHE_DIR = Path("data/processed/descriptions")


def run(conn, describe_fn, embed=None, model="vlm", prompt_version="v1", cache_dir=CACHE_DIR, commit=False) -> dict:
    """Returns counts: described (VLM called), cached (cache file reused), skipped (already up to date)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    counts = {"described": 0, "cached": 0, "skipped": 0}
    model_tag = re.sub(r"\W+", "_", model)  # ':' is not allowed in Windows file names
    rows = conn.execute("SELECT id, element_id, page, text, image_path, meta FROM elements "
                        "WHERE modality='figure' ORDER BY id").fetchall()
    for pk, eid, page, text, image_path, meta in rows:
        image = Path(image_path).read_bytes()
        key = f"{hashlib.sha256(image).hexdigest()[:16]}.{prompt_version}.{model_tag}"
        if meta.get("vlm_description_key") == key:
            counts["skipped"] += 1
            continue
        cache = cache_dir / f"{key}.txt"
        if cache.exists():
            description, source = cache.read_text(encoding="utf-8"), "cached"
        else:
            t0 = time.time()
            description = describe_fn(image).strip()
            if not description:
                raise RuntimeError(f"empty description for {eid}")
            cache.write_text(description, encoding="utf-8")  # saved before the DB update: an interruption loses nothing
            source = "described"
            print(f"{eid}: described in {time.time() - t0:.0f}s")
        counts[source] += 1
        meta = {**meta, "vlm_description": description, "vlm_description_key": key, "vlm_generated": True}
        embed = embed or default_embedder()
        vec = embed([embedding_input(Element(eid, page, "figure", text, meta=meta))])[0]
        conn.execute("UPDATE elements SET meta=%s WHERE id=%s", (Jsonb(meta), pk))
        conn.execute("UPDATE text_embeddings SET embedding=%s WHERE element_pk=%s", (vec, pk))
        if commit:
            conn.commit()
    return counts


def ollama_describer(client, model: str, prompt_text: str):
    """Qwen3-VL is a thinking model: hidden reasoning tokens count against num_predict and can leave
    `content` empty. Thinking is switched off for this extraction task."""

    def describe(image: bytes) -> str:
        kwargs = dict(model=model, messages=[{"role": "user", "content": prompt_text, "images": [image]}],
                      options={"temperature": 0, "num_ctx": 4096, "num_predict": 700})
        try:
            res = client.chat(think=False, **kwargs)
        except Exception as e:  # a model that rejects the flag: retry without it
            if "think" not in str(e).lower():
                raise
            res = client.chat(**kwargs)
        content = (res.message.content or "").strip()
        if not content:
            thinking = len(getattr(res.message, "thinking", None) or "")
            raise RuntimeError(f"VLM returned no content (done_reason={getattr(res, 'done_reason', None)}, "
                               f"thinking_chars={thinking})")
        return content

    return describe


if __name__ == "__main__":
    from ollama import Client

    load_dotenv()
    prompt = yaml.safe_load(PROMPT_FILE.read_text(encoding="utf-8"))
    model = os.environ.get("VLM_MODEL", DEFAULT_VLM_MODEL)
    client = Client(host=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"), timeout=1200)
    describe_fn = ollama_describer(client, model, prompt["text"])

    with connect() as conn:
        print(run(conn, describe_fn, None, model, prompt["version"], commit=True))
