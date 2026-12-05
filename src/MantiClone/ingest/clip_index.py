"""Encode every figure with CLIP into image_embeddings (the visual index). Run alone: python -m MantiClone.ingest.clip_index"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from MantiClone.retrieval.clip import DIM, IMAGE_MODEL, TEXT_MODEL, image_encoder, text_encoder, image_key

from .load import connect


def run(conn, encode_images, engine: str = IMAGE_MODEL, commit: bool = False) -> dict:
    """Returns counts: encoded, skipped (same image and engine, vector already stored)."""
    counts = {"encoded": 0, "skipped": 0}
    rows = conn.execute("SELECT e.id, e.image_path, e.meta, i.element_pk IS NOT NULL FROM elements e "
                        "LEFT JOIN image_embeddings i ON i.element_pk = e.id WHERE e.modality='figure' ORDER BY e.id").fetchall()
    for pk, image_path, meta, stored in rows:
        image = Path(image_path).read_bytes()
        key = image_key(image, engine)
        if stored and meta.get("clip_key") == key:
            counts["skipped"] += 1
            continue
        vec = np.asarray(encode_images([image]))[0].astype(np.float32)
        if vec.shape != (DIM,):
            raise ValueError(f"the image encoder returned {vec.shape}, image_embeddings expects ({DIM},)")
        if not np.isfinite(vec).all() or not np.any(vec):
            raise ValueError("the image encoder returned a non-finite or zero vector")
        conn.execute("INSERT INTO image_embeddings (element_pk, embedding) VALUES (%s, %s) "
                     "ON CONFLICT (element_pk) DO UPDATE SET embedding = EXCLUDED.embedding", (pk, vec))
        conn.execute("UPDATE elements SET meta = meta || jsonb_build_object('clip_key', %s::text) WHERE id=%s", (key, pk))
        counts["encoded"] += 1
        if commit:
            conn.commit()
    return counts


if __name__ == "__main__":
    load_dotenv()
    encode, ask = image_encoder(), text_encoder()
    probe = np.asarray(ask(["schéma"]))
    assert probe.shape == (1, DIM), f"the text encoder returned {probe.shape}, expected (1, {DIM})"  # fail fast, both cached
    with connect() as conn:
        print(f"{IMAGE_MODEL} + {TEXT_MODEL}", run(conn, encode, IMAGE_MODEL, commit=True))
