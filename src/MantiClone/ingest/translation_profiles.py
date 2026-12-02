"""Reviewed translation-only regions in known PDF editions (PDF points, original pages).

Never guess a language from a warning label: French and English both use DANGER.
Match the original PDF bytes, not its filename. Unknown editions stay unfiltered.
"""
from hashlib import sha256
from pathlib import Path

# Brocade G620 Hardware Installation Guide, 53-1003990-07, 25 May 2017.
# The English warning paragraphs sit OUTSIDE the translation tables. Pages 85/87
# have a separate translated regulatory paragraph; pages 89/91 have translated
# definitions. Retain all English text, including the DC cautions on pages 93/94.
# Bounds were reviewed on the original PDF; a small margin covers the table edges.
_PROFILES = {
    "5d0f3e47d1ef20a673380032af3fecfad8818243ba5f024cf53030e5bf7340f7": {
        85: ((473, 487),),
        87: ((208, 222),),
        89: ((240, 330), (412, 459), (511, 588), (669, 712)),
        90: ((85, 103), (154, 232), (274, 322), (365, 432), (475, 533), (584, 692)),
        91: ((148, 216), (296, 344), (425, 514), (605, 683)),
        92: ((148, 206), (257, 315), (404, 482), (533, 621), (672, 701)),
        93: ((85, 137), (189, 266), (318, 395), (460, 597), (662, 700)),
        94: ((85, 157), (209, 306), (349, 417)),
    },
}


def translation_bands(path: str | Path) -> dict:
    """Page -> reviewed vertical bands. No effect on an unreviewed PDF."""
    return _PROFILES.get(sha256(Path(path).read_bytes()).hexdigest(), {})


def translated_region(rect, bands) -> bool:
    """Only fully contained blocks/rows can be removed; keep uncertain overlaps."""
    return any(lo <= rect[1] <= rect[3] <= hi for lo, hi in bands)
