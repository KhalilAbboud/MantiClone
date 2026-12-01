"""Structured answer the model must return (validated, never trusted as free text)."""
from __future__ import annotations

from typing import Literal

import re

from pydantic import BaseModel, Field, field_validator, model_validator


class Citation(BaseModel):
    document_id: str
    page: int
    element_id: str


_EQUIPMENT = re.compile(r"(SAN|SW|BAIE)-[A-Z0-9-]{1,40}")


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
        if any((ord(c) < 32 and c not in allowed) or ord(c) == 127 for c in v):
            raise ValueError("control characters are not allowed in a ticket")
        return v

    @field_validator("equipment_id")
    @classmethod
    def _equipment(cls, v: str) -> str:
        v = v.strip().upper()
        if not _EQUIPMENT.fullmatch(v):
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
    status: Literal["answered", "needs_clarification", "insufficient_evidence", "refused", "escalate", "failed"]  # "failed": set by the pipeline only

    @model_validator(mode="after")
    def _consistent(self):
        if self.status == "answered" and not self.citations:
            raise ValueError("an answered response needs at least one citation")
        if self.status == "needs_clarification" and not self.clarification_question:
            raise ValueError("needs_clarification requires a clarification_question")
        return self


def answer_schema() -> dict:
    """The schema sent to the model: "failed" is a pipeline status (technical failure), never a model choice."""
    schema = AnswerOut.model_json_schema()
    status = schema["properties"]["status"]
    status["enum"] = [s for s in status["enum"] if s != "failed"]
    return schema
