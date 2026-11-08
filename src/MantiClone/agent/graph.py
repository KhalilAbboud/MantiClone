"""The MaintiDoc workflow. Routing, budgets and refusals are plain code; only `synthesize` calls a model."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from MantiClone.generation.citations import check_citations
from MantiClone.generation.schema import AnswerOut
from MantiClone.retrieval.evidence import Evidence
from MantiClone.retrieval.search import normalize

from .state import AgentState

LED_WORDS = re.compile(r"\b(voyants?|leds?|diodes?)\b")
ALARM_CODE = re.compile(r"\bal-\d{2}\b")


@dataclass
class AgentConfig:
    max_llm_calls: int = 6  # the spec's targets; a slow laptop raises timeout_s, not the call count
    max_retries: int = 1
    timeout_s: float = 60.0


@dataclass
class Deps:
    retrieve: Callable[[str, list[str]], list[Evidence]]  # (question, groups) -> evidence
    synthesize: Callable[[str, list[Evidence], dict | None, str | None], AnswerOut]  # + observations, feedback
    clock: Callable[[], float] = field(default=time.monotonic)


def needs_clarification(question: str, observations: dict | None) -> dict | None:
    """A lit LED alone never identifies the cause: without an alarm code the assistant must ask."""
    if not LED_WORDS.search(normalize(question)):
        return None
    if ALARM_CODE.search(normalize(question)) or (observations or {}).get("alarm_code"):
        return None
    return {"question": "Pouvez-vous indiquer le code d'alarme affiché (par exemple AL-01), le modèle de "
                        "l'équipement et le contexte du panneau (photo large de la face avant) ?",
            "uncertainty": "Un voyant seul ne permet pas d'identifier la cause."}


def build_graph(deps: Deps, cfg: AgentConfig = AgentConfig()):
    def authz(state: AgentState):
        return {"trace": ["authz"], "deadline": deps.clock() + cfg.timeout_s, "llm_calls": 0, "retries": 0,
                "feedback": None, "clarification": None, "draft": None}

    def refuse(state: AgentState):
        return {"trace": ["refuse"], "final": AnswerOut(
            status="refused", answer="Accès refusé : aucun groupe d'accès n'est autorisé pour cet utilisateur.")}

    def gate(state: AgentState):
        return {"trace": ["gate"], "clarification": needs_clarification(state["question"], state.get("observations"))}

    def clarify(state: AgentState):
        c = state["clarification"]
        return {"trace": ["clarify"], "final": AnswerOut(
            status="needs_clarification", answer="Information insuffisante pour répondre de façon fiable.",
            uncertainties=[c["uncertainty"]], clarification_question=c["question"])}

    def retrieve(state: AgentState):
        return {"trace": ["retrieve"], "evidence": deps.retrieve(state["question"], state["user"]["groups"])}

    def synthesize(state: AgentState):
        if state["llm_calls"] >= cfg.max_llm_calls:
            return {"trace": ["synthesize"], "draft": None, "feedback": "budget d'appels au modèle atteint"}
        if deps.clock() > state["deadline"]:
            return {"trace": ["synthesize"], "draft": None, "feedback": "délai de traitement dépassé"}
        update = {"trace": ["synthesize"], "llm_calls": state["llm_calls"] + 1, "feedback": None}
        try:
            update["draft"] = deps.synthesize(state["question"], state["evidence"], state.get("observations"),
                                              state.get("feedback"))
        except (ValidationError, ValueError) as e:  # the model broke the answer schema
            update.update(draft=None, feedback=f"réponse invalide : {e}")
        return update

    def verify(state: AgentState):
        draft = state["draft"]
        if draft.status != "answered":  # a clarification or an abstention has nothing to cite
            return {"trace": ["verify"]}
        bad = [c for c in check_citations(draft, state["evidence"]) if not c.ok]
        if bad:
            why = "; ".join(f"{c.citation.element_id} ({c.reason})" for c in bad)
            return {"trace": ["verify"], "draft": None, "feedback": f"citations invalides : {why}"}
        return {"trace": ["verify"]}

    def retry(state: AgentState):
        return {"trace": ["retry"], "retries": state["retries"] + 1}

    def respond(state: AgentState):
        return {"trace": ["respond"], "final": state["draft"]}

    def abstain(state: AgentState):
        reason = state.get("feedback") or "aucune source pertinente accessible"
        return {"trace": ["abstain"], "final": AnswerOut(
            status="insufficient_evidence", uncertainties=[reason],
            answer="Je ne peux pas répondre de façon fiable à partir des sources disponibles.")}

    def failed_or_next(state: AgentState, ok: str):
        if state.get("draft") is not None:
            return ok
        budget_left = state["llm_calls"] < cfg.max_llm_calls and deps.clock() <= state["deadline"]
        return "retry" if state["retries"] < cfg.max_retries and budget_left else "abstain"

    g = StateGraph(AgentState)
    for name, fn in [("authz", authz), ("refuse", refuse), ("gate", gate), ("clarify", clarify),
                     ("retrieve", retrieve), ("synthesize", synthesize), ("verify", verify),
                     ("retry", retry), ("respond", respond), ("abstain", abstain)]:
        g.add_node(name, fn)
    g.add_edge(START, "authz")
    g.add_conditional_edges("authz", lambda s: "gate" if s["user"].get("groups") else "refuse")
    g.add_conditional_edges("gate", lambda s: "clarify" if s["clarification"] else "retrieve")
    g.add_conditional_edges("retrieve", lambda s: "synthesize" if s["evidence"] else "abstain")
    g.add_conditional_edges("synthesize", lambda s: failed_or_next(s, "verify"))
    g.add_conditional_edges("verify", lambda s: failed_or_next(s, "respond"))
    g.add_edge("retry", "synthesize")
    for end in ("refuse", "clarify", "respond", "abstain"):
        g.add_edge(end, END)
    return g.compile()


def run_agent(graph, question: str, user: dict, observations: dict | None = None) -> AgentState:
    return graph.invoke({"question": question, "user": user, "observations": observations, "trace": []})
