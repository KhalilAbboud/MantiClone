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
    by_id = {e.element_id: e for e in evidence}
    out = []
    for c in answer.citations:
        e = by_id.get(c.element_id)
        if e is None:
            out.append(CitationCheck(c, False, "element was not in the retrieved evidence"))
        elif e.document_id != c.document_id:
            out.append(CitationCheck(c, False, f"wrong document (element is in {e.document_id})"))
        elif e.page != c.page:
            out.append(CitationCheck(c, False, f"wrong page (element is on page {e.page})"))
        else:
            out.append(CitationCheck(c, True, "ok"))
    return out
