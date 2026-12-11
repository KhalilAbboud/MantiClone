import operator
from typing import Annotated, TypedDict

from MantiClone.generation.schema import AnswerOut
from MantiClone.retrieval.evidence import Evidence


class AgentState(TypedDict, total=False):
    question: str
    user: dict  # {"id": str, "groups": list[str]}
    image: bytes | None  # the technician's photo
    observations: dict | None  # what the photo shows, unverified; e.g. {"alarm_code": "AL-01"}
    visual_match: dict  # document-qualified, server-generated visual result (near_duplicate or tentative clip)
    vision_status: str  # cloud request status; no pixels in the audit/trace
    cloud_photo_text: str  # unverified cloud transcription, never local OCR
    cloud_photo_hint: str  # filtered search hint only
    cloud_photo_reference: bool  # tentative match cannot authorize a ticket
    photo_text: str  # text read on the photo (OCR and, when a vision model is available, its transcription)
    reported_observation_text: str  # safety-only: observations before photo analysis overwrites fields
    deadline: float
    llm_calls: int
    retries: int
    no_retry: bool  # set when the failure is not the answer's fault (e.g. the judge broke)
    feedback: str | None  # why the last draft was rejected; handed to the next attempt
    triage: dict | None  # gate decision: {"kind": "clarify" | "escalate", ...}
    manual_id: str | None  # optional operator-selected manual, not an equipment ID
    document_ids: list[str]  # selected manual scope, not a permission grant
    document_route: str  # diagnostic reason for the selection
    semantic_status: str
    semantic_intent: str
    semantic_reason: str
    semantic_terms: list[str]
    semantic_attempted: bool
    semantic_elapsed_s: float
    semantic_input_count: int | None
    semantic_output_count: int | None
    retrieval_profile_used: str  # actual wide/rerank choice for an adaptive request
    complex_answer_policy_used: bool  # compact synthesis packet was prepared
    retrieval_queries: list[dict]  # query and authorized candidate keys, for diagnostics
    retrieval_error: str  # technical failure during bounded multi-query retrieval
    evidence: list[Evidence]
    shown_evidence: list[Evidence]  # exact complete sources in the latest synthesis request
    context_budget: dict | None  # estimated Groq prompt usage and configured reserves; None for Ollama
    equipment_id: str | None  # identified equipment (e.g. SAN-LAB-2000)
    tickets: list[dict] | None  # history or open tickets fetched from MCP
    mcp_calls: int  # MCP calls used for this request (budget: AgentConfig.max_mcp_calls)
    guard_notes: list[str]  # untrusted items dropped by the injection guard; shown to the operator
    mcp_error: str | None  # why the MCP enrichment failed; shown to the operator, never silent
    draft: AnswerOut | None
    claim_reviews: list[dict]  # one entry per completed claim review
    review_errors: list[str]  # invalid review contracts (one extra review allowed per request)
    repair_topics: list[str]  # bounded retrieval hints, not instructions
    judge_notes: list[str]  # claims the automatic check could not confirm: advisory, may be false alarms
    final: AnswerOut
    trace: Annotated[list[str], operator.add]  # node names in the order they ran
