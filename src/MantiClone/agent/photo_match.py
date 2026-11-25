"""Is the attached picture somewhere in the documents? Its OCR text is compared with what retrieval found."""
import re

from MantiClone.retrieval.evidence import Evidence
from MantiClone.retrieval.search import normalize

MATCH_MIN = 0.5  # share of the picture's words that one retrieved element must contain
_WORD = re.compile(r"[a-z0-9]{3,}")


def tokens(text: str) -> set[str]:
    """Words of three letters or more, lowercase, without accents: OCR and the manual spell things differently."""
    return set(_WORD.findall(normalize(text or "")))


def element_text(e: Evidence) -> str:
    return " ".join(x for x in (e.text, e.description, e.ocr_text, e.heading) if x)


def coverage(photo_words: set[str], e: Evidence) -> float:
    return len(photo_words & tokens(element_text(e))) / len(photo_words) if photo_words else 0.0


def best_match(photo_text: str, evidence: list[Evidence], codes: set[str] = frozenset()) -> tuple[Evidence | None, float]:
    """The retrieved element that contains most of the picture's words. An alarm code printed on the picture and found in
    an element counts as a match by itself (a photo of the real panel never repeats the manual's wording)."""
    words = tokens(photo_text)
    scored = sorted(((coverage(words, e), i, e) for i, e in enumerate(evidence)), key=lambda t: (-t[0], t[1]))
    if codes:
        for e in evidence:
            if any(c in normalize(element_text(e)) for c in codes):
                return e, max(MATCH_MIN, scored[0][0] if scored else 0.0)
    if not scored or scored[0][0] < MATCH_MIN:
        return None, scored[0][0] if scored else 0.0
    return scored[0][2], scored[0][0]
