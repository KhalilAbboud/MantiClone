"""Structural citation check: every citation must point at evidence that was actually retrieved.
Whether the cited element SUPPORTS the claim is a separate, semantic check (done later by a judge step)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..retrieval.evidence import Evidence
from ..retrieval.search import STOPWORDS, normalize
from .schema import AnswerOut, Citation


@dataclass
class CitationCheck:
    citation: Citation
    ok: bool
    reason: str


def check_citations(answer: AnswerOut, evidence: list[Evidence]) -> list[CitationCheck]:
    by_key = {(e.document_id, e.element_id): e for e in evidence}  # ids are unique per document only
    out = []
    for c in answer.citations:
        e = by_key.get((c.document_id, c.element_id))
        if e is None:
            other = next((x for x in evidence if x.element_id == c.element_id), None)
            reason = (f"wrong document (element is in {other.document_id})" if other
                      else "element was not in the retrieved evidence")
            out.append(CitationCheck(c, False, reason))
        elif e.page != c.page:
            out.append(CitationCheck(c, False, f"wrong page (element is on page {e.page})"))
        else:
            out.append(CitationCheck(c, True, "ok"))
    return out


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalize(text)) if t not in STOPWORDS and len(t) > 2}


def trim_citations(answer: AnswerOut, evidence: list[Evidence], k: int = 4) -> AnswerOut:
    """Keeps the k cited sources that share the most distinctive words with the answer (ties: original order).
    A small model cites everything it was shown; this runs AFTER validation, so an invalid citation is never trimmed away."""
    if len(answer.citations) <= k:
        return answer
    by_key = {(e.document_id, e.element_id): e for e in evidence}
    mine = _tokens(answer.answer)

    def score(i: int) -> tuple[int, int]:
        c = answer.citations[i]
        e = by_key.get((c.document_id, c.element_id))
        return (len(mine & _tokens(f"{e.text} {e.description or ''}")) if e else 0, -i)

    keep = sorted(sorted(range(len(answer.citations)), key=score, reverse=True)[:k])
    return answer.model_copy(update={"citations": [answer.citations[i] for i in keep]})
