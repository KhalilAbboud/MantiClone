"""Structural citation check: every citation must point at evidence that was actually retrieved.
Whether the cited element SUPPORTS the claim is a separate, semantic check (done later by a judge step)."""
from __future__ import annotations

from dataclasses import dataclass

from ..retrieval.evidence import Evidence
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
