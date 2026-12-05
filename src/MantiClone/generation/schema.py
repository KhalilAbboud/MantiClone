"""Structured answer the model must return (validated, never trusted as free text)."""
from __future__ import annotations

from typing import Literal

import unicodedata

from MantiClone.equipment import asset_id

from pydantic import BaseModel, Field, field_validator, model_validator


class Citation(BaseModel):
    document_id: str
    page: int
    element_id: str


class ProposedTicket(BaseModel):
    """Proposed by the model: untrusted. Shape is validated here, content is shown to a human before any use."""
    equipment_id: str
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=2000)

    @field_validator("title", "description")
    @classmethod
    def _no_control_chars(cls, v: str, info) -> str:
        """Shown on the approval screen: no escape sequences, no hidden characters (newlines only in the description)."""
        allowed = "\n\t" if info.field_name == "description" else ""
        if not v.strip():
            raise ValueError("ticket title and description cannot be blank")
        if any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} and c not in allowed for c in v):
            raise ValueError("control characters are not allowed in a ticket")
        return v

    @field_validator("equipment_id")
    @classmethod
    def _equipment(cls, v: str) -> str:
        v = asset_id(v)
        if v is None:
            raise ValueError("unknown equipment id format")
        return v


class AnswerOut(BaseModel):
    # Field order matters: constrained decoding writes the fields in this order. `status` comes last so the
    # model decides it AFTER writing the answer; first, it committed to "insufficient_evidence" and then
    # wrote a correct answer anyway (measured on v1 of the prompt).
    answer: str
    citations: list[Citation] = []
    uncertainties: list[str] = []
    clarification_question: str | None = None
    proposed_ticket: ProposedTicket | None = None
    status: Literal["answered", "partial", "needs_clarification", "insufficient_evidence", "refused", "escalate", "failed"]  # "failed": set by the pipeline only

    @model_validator(mode="after")
    def _consistent(self):
        if self.status in ("answered", "partial") and not self.citations:
            raise ValueError("a sourced response needs at least one citation")
        if self.status == "partial" and not any(u.strip() for u in self.uncertainties):
            raise ValueError("a partial response needs explicit missing information in uncertainties")
        if self.status == "partial" and self.proposed_ticket is not None:
            raise ValueError("a partial response cannot propose a ticket")
        if self.status == "needs_clarification" and not self.clarification_question:
            raise ValueError("needs_clarification requires a clarification_question")
        return self


def answer_schema(*, allow_partial: bool = False) -> dict:
    """Keep historical prompt schemas stable; v4 opts into partial. Failed is pipeline-only."""
    schema = AnswerOut.model_json_schema()
    status = schema["properties"]["status"]
    status["enum"] = [s for s in status["enum"] if s != "failed" and (allow_partial or s != "partial")]
    return schema
