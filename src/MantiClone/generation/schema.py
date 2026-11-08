"""Structured answer the model must return (validated, never trusted as free text)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, model_validator


class Citation(BaseModel):
    document_id: str
    page: int
    element_id: str


class AnswerOut(BaseModel):
    # Field order matters: constrained decoding writes the fields in this order. `status` comes last so the
    # model decides it AFTER writing the answer; first, it committed to "insufficient_evidence" and then
    # wrote a correct answer anyway (measured on v1 of the prompt).
    answer: str
    citations: list[Citation] = []
    uncertainties: list[str] = []
    clarification_question: str | None = None
    status: Literal["answered", "needs_clarification", "insufficient_evidence", "refused", "escalate"]

    @model_validator(mode="after")
    def _consistent(self):
        if self.status == "answered" and not self.citations:
            raise ValueError("an answered response needs at least one citation")
        if self.status == "needs_clarification" and not self.clarification_question:
            raise ValueError("needs_clarification requires a clarification_question")
        return self
