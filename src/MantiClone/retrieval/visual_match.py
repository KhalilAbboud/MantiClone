"""Conservative near-duplicate lookup for uploaded copies of manual figures.

This is not CLIP or a classifier. It identifies nearly identical pictures, not
arbitrary photos of equipment. SQL scope and ACL precede any file access.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .evidence import COLS, Evidence, _evidence

MIN_SCORE = 0.94
MIN_MARGIN = 0.07
MAX_FIGURES = 256
MAX_PIXELS = 25_000_000


@dataclass(frozen=True)
class VisualMatch:
    figure: Evidence
    context: list[Evidence]
    score: float
    method: str = "near_duplicate"


def signature(data: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    """Contrast-normalized shape plus absolute colour, with white margins removed."""
    with Image.open(io.BytesIO(data)) as original:
        if original.width * original.height > MAX_PIXELS:
            return None
        im = ImageOps.exif_transpose(original).convert("RGBA")
        bg = Image.new("RGBA", im.size, "white")
        bg.alpha_composite(im)
        im = bg.convert("RGB")
        im.thumbnail((1200, 1200))
    gray = np.asarray(im.convert("L"))
    yy, xx = np.where(gray < 215)
    if len(xx) < 32:
        return None
    box = (int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1)
    if min(box[2] - box[0], box[3] - box[1]) < 24:
        return None
    normalized = im.crop(box).resize((128, 128), Image.Resampling.LANCZOS)
    color = np.asarray(normalized, dtype=np.float32) / 255.0
    ink = (255 - np.asarray(normalized.convert("L"), dtype=np.float32)).ravel()
    ink -= ink.mean()
    length = float(np.linalg.norm(ink))
    if length < 150:  # blank, solid colour, or almost no contrast
        return None
    return ink / length, color


def similarity(a, b) -> float:
    """Require both similar geometry and similar colours (not just luminance)."""
    if a is None or b is None:
        return 0.0
    shape = float(a[0] @ b[0])
    color_delta = float(np.mean(np.abs(a[1] - b[1])))
    return min(shape, 1.0 - color_delta)


def best_visual_match(image: bytes, figures: list[Evidence]) -> tuple[Evidence, float] | None:
    try:
        query = signature(image)
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
    if query is None or not figures or len(figures) > MAX_FIGURES:
        return None
    scores = []
    for figure in figures:
        if figure.modality != "figure" or not figure.image_path:
            continue
        try:
            candidate = signature(Path(figure.image_path).read_bytes())
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
        scores.append((similarity(query, candidate), figure))
    scores.sort(key=lambda x: -x[0])
    if not scores or scores[0][0] < MIN_SCORE:
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < MIN_MARGIN:
        return None  # duplicate/ambiguous drawings are not a unique match
    score, figure = scores[0]
    return figure, score


def make_visual_match_fn(conn):
    def match(image: bytes, groups: list[str], *, document_ids=None) -> VisualMatch | None:
        if not groups or (document_ids is not None and not document_ids):
            return None
        scope = "" if document_ids is None else " AND document_id = ANY(%s)"
        args = () if document_ids is None else (list(document_ids),)
        rows = conn.execute(
            f"SELECT {COLS} FROM elements WHERE modality='figure' AND acl_groups && %s" + scope +
            " ORDER BY id LIMIT %s", (list(groups), *args, MAX_FIGURES + 1)).fetchall()
        if len(rows) > MAX_FIGURES:
            return None  # don't declare uniqueness after inspecting only part of the scope
        figures = [_evidence(row, "visual near-duplicate match") for row in rows
                   if document_ids is None or row[1] in document_ids]
        result = best_visual_match(image, figures)
        if result is None:
            return None
        figure, score = result
        return VisualMatch(figure, same_page_context(conn, figure, groups), score)
    return match


def same_page_context(conn, figure, groups, *, tentative=False):
    """Same authorized document/revision/page only; reusable by CLIP lookup."""
    nearby = conn.execute(
        f"SELECT {COLS} FROM elements WHERE document_id=%s AND revision=%s AND page=%s "
        "AND modality IN ('text','table_row') AND acl_groups && %s ORDER BY id LIMIT 6",
        (figure.document_id, figure.revision, figure.page, list(groups))).fetchall()
    return [_evidence(r, f"same page as {'visual reference' if tentative else 'matched'} {figure.element_id}") for r in nearby
            if r[1] == figure.document_id and r[2] == figure.revision and r[3] == figure.page
            and r[4] in ("text", "table_row")]
