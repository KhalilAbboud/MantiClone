import operator
from typing import Annotated, TypedDict

from MantiClone.generation.schema import AnswerOut
from MantiClone.retrieval.evidence import Evidence


class AgentState(TypedDict, total=False):
    question: str
    user: dict  # {"id": str, "groups": list[str]}
    observations: dict | None  # what the photo shows (slice 3); e.g. {"alarm_code": "AL-01"}
    deadline: float
    llm_calls: int
    retries: int
    feedback: str | None  # why the last draft was rejected; handed to the next attempt
    clarification: dict | None  # {"question": str, "uncertainty": str}
    evidence: list[Evidence]
    draft: AnswerOut | None
    final: AnswerOut
    trace: Annotated[list[str], operator.add]  # node names in the order they ran
