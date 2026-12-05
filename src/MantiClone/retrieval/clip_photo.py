"""Optional image-to-image CLIP search. Similarity is not identity or diagnosis.

Use the existing 512-dimensional figure index; never encode another user's
figures on demand. Only a complete compatible authorized scope is searched.
Thresholds are provisional until evaluated on positive and negative photos.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

from .clip import DIM, IMAGE_MODEL, image_encoder, image_key
from .evidence import COLS, _evidence
from .visual_match import VisualMatch, make_visual_match_fn, same_page_context, signature

MIN_COSINE = 0.85
MIN_MARGIN = 0.04
MODEL_KEY_PATTERN = r"^[0-9a-f]{16}\." + re.escape(re.sub(r"\W+", "_", IMAGE_MODEL)) + "$"
_MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def _encoder():
    return image_encoder()


def encode_photo(images):
    # Streamlit builds a graph for every request. Load the CPU model only for a
    # photo needing CLIP and serialize access to the cached encoder.
    with _MODEL_LOCK:
        return _encoder()(images)


def _scope(groups, document_ids):
    sql = "e.modality='figure' AND e.acl_groups && %s"
    args = (list(groups),)
    if document_ids is not None:
        sql += " AND e.document_id = ANY(%s)"
        args += (list(document_ids),)
    return sql, args


def compatible_counts(conn, groups, *, document_ids=None):
    """Total visible figures and figures with an embedding from this encoder."""
    if not groups or (document_ids is not None and not document_ids):
        return 0, 0
    scope, args = _scope(groups, document_ids)
    return conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE i.element_pk IS NOT NULL "
        "AND (e.meta->>'clip_key') ~ %s) FROM elements e "
        "LEFT JOIN image_embeddings i ON i.element_pk=e.id WHERE " + scope,
        (MODEL_KEY_PATTERN, *args)).fetchone()


def query_vector(encode, image):
    vec = np.asarray(encode([image]), dtype=np.float32)
    if vec.shape != (1, DIM) or not np.isfinite(vec).all():
        raise ValueError("invalid CLIP query vector")
    norm = float(np.linalg.norm(vec[0]))
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("empty CLIP query vector")
    return vec[0] / norm


def _fresh(row):
    # A changed file cannot inherit a previously computed vector. The refresh
    # pipeline also removes vectors on pixel changes; this is a second check.
    try:
        return bool(row[7]) and row[6].get("clip_key") == image_key(Path(row[7]).read_bytes(), IMAGE_MODEL)
    except (OSError, TypeError):
        return False


def make_clip_photo_fn(conn, encode=encode_photo):
    def match(image: bytes, groups: list[str], *, document_ids=None, diagnostics=None) -> VisualMatch | None:
        report = diagnostics if diagnostics is not None else {}
        report.clear()
        report["decision"] = "no authorized scope"
        if not groups or (document_ids is not None and not document_ids):
            return None
        report["decision"] = "invalid or low-contrast image"
        try:
            if signature(image) is None:
                return None
        except (OSError, ValueError, Image.DecompressionBombError):
            return None
        total, ready = compatible_counts(conn, groups, document_ids=document_ids)
        report.update(figures=total, compatible_vectors=ready, decision="insufficient or incompatible index")
        # A single result or an incomplete index cannot establish a useful margin.
        if total < 2 or ready != total:
            return None
        vector = query_vector(encode, image)
        scope, args = _scope(groups, document_ids)
        # Exact cosine sort on the small authorized figure set, not a global top-k
        # that is post-filtered by ACL. No arbitrary distance from another model.
        rows = conn.execute(
            f"SELECT {COLS}, 1 - (i.embedding <=> %s) AS similarity "
            "FROM elements e JOIN image_embeddings i ON i.element_pk=e.id WHERE " + scope +
            " AND (e.meta->>'clip_key') ~ %s ORDER BY similarity DESC NULLS LAST, e.id LIMIT 2",
            (vector, *args, MODEL_KEY_PATTERN)).fetchall()
        report["decision"] = "invalid ranking"
        if len(rows) != 2 or any(r[4] != "figure" or (document_ids is not None and r[1] not in document_ids) for r in rows):
            return None
        if any(r[-1] is None or not math.isfinite(float(r[-1])) for r in rows):
            return None
        score, runner_up = (float(r[-1]) for r in rows)
        report.update(candidates=[{"document_id": r[1], "element_id": r[0], "page": r[3],
                                   "cosine": round(float(r[-1]), 4)} for r in rows],
                      decision="low or ambiguous similarity")
        if not (MIN_COSINE <= score <= 1.000001 and -1.000001 <= runner_up <= score
                and score - runner_up >= MIN_MARGIN):
            return None
        if not all(_fresh(r) for r in rows):
            report["decision"] = "stale or missing image file"
            return None
        report["decision"] = "tentative reference, not confirmed identity"
        figure = _evidence(rows[0][:-1], "CLIP visual reference (not an identified image)")
        return VisualMatch(figure, same_page_context(conn, figure, groups, tentative=True), score, method="clip")
    return match


def make_photo_match_fn(conn, *, clip_enabled=False, encode=encode_photo):
    exact = make_visual_match_fn(conn)
    if not clip_enabled:
        return exact
    approximate = make_clip_photo_fn(conn, encode)

    def match(image, groups, *, document_ids=None):
        result = exact(image, groups, document_ids=document_ids)
        if result is not None:
            return result  # no model load or embedding for near-duplicate diagrams
        return approximate(image, groups, document_ids=document_ids)
    return match
