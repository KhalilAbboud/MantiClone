import operator
from typing import Annotated, TypedDict

from MantiClone.generation.schema import AnswerOut
from MantiClone.retrieval.evidence import Evidence


class AgentState(TypedDict, total=False):
    question: str
    user: dict  # {"id": str, "groups": list[str]}
    image: bytes | None  # the technician's photo
    observations: dict | None  # what the photo shows, unverified; e.g. {"alarm_code": "AL-01"}
    deadline: float
    llm_calls: int
    retries: int
    no_retry: bool  # set when the failure is not the answer's fault (e.g. the judge broke)
    feedback: str | None  # why the last draft was rejected; handed to the next attempt
    triage: dict | None  # gate decision: {"kind": "clarify" | "escalate", ...}
    evidence: list[Evidence]
    draft: AnswerOut | None
    judge_notes: list[str]  # claims the automatic check could not confirm: advisory, may be false alarms
    final: AnswerOut
    trace: Annotated[list[str], operator.add]  # node names in the order they ran
