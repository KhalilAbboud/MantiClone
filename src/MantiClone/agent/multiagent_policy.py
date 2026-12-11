"""Step 10B: bounded semantic-node policy, independent of model and UI SDKs.

The Step 10A classifier is the ACL-aware advisory router. This adapter is a
second contract check at the graph boundary, not a permission grant. It does
not issue model calls for images, choose assets, or authorize any action.
"""
from __future__ import annotations

from MantiClone.retrieval.scope import PRIMARY, SECONDARY

ROUTER_MODEL = "@cf/openai/gpt-oss-20b"
INTENTS = frozenset(("lookup", "incident", "ticket_request", "comparison", "other", "unclear"))
STATUSES = frozenset(("routed", "clarify", "out_of_scope", "denied", "escalate", "failed"))
REASONS = frozenset(("identity_required", "invalid_question", "invalid_input", "critical_signal", "scope_conflict",
                     "no_authorized_manual", "scope_not_authorized", "local_preflight_failed", "classifier_unavailable",
                     "incomplete_classifier_output", "invalid_classifier_output", "local_postflight_failed",
                     "led_clarification_required", "validated_classifier_output"))


def semantic_text_request(state):
    return not state.get("image") and not state.get("observations")


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _failed(update, reason):
    return {**update, "semantic_status": "failed", "semantic_intent": "unclear", "semantic_reason": reason,
            "semantic_terms": [], "document_ids": [], "document_route": "semantic_failed", "evidence": [],
            "retrieval_error": "semantic_router_failed", "feedback": reason}


def route_update(state, classifier, *, clock, budget_error=None, english=False):
    """Run only after authz, hard stops and deterministic scope conflict checks."""
    start = clock()
    update = {"trace": ["semantic_route"], "llm_calls": state["llm_calls"], "semantic_attempted": False,
              "semantic_elapsed_s": 0.0, "semantic_terms": [], "semantic_input_count": None,
              "semantic_output_count": None}
    if budget_error or start > state["deadline"]:
        return _failed(update, "router_budget_exhausted")
    if not state.get("user", {}).get("id") or not state["user"].get("groups") or not semantic_text_request(state):
        return _failed(update, "invalid_router_state")
    try:
        decision = classifier(state["question"], state["user"], manual_id=state.get("manual_id"),
                              equipment_id=state.get("equipment_id"))
    except Exception:
        update.update(semantic_attempted=True, llm_calls=state["llm_calls"] + 1,
                      semantic_elapsed_s=max(0.0, clock()-start))
        return _failed(update, "classifier_unavailable")
    update["semantic_elapsed_s"] = max(0.0, clock()-start)
    try:
        attempted = decision.classifier_attempted
        if type(attempted) is not bool:
            raise ValueError("invalid attempt")
        update.update(semantic_attempted=attempted, llm_calls=state["llm_calls"] + int(attempted),
                      semantic_input_count=_count(decision.prompt_tokens), semantic_output_count=_count(decision.completion_tokens))
        status, intent, reason = decision.status, decision.intent, decision.reason
        docs, terms = decision.document_ids, decision.search_terms
        if (status not in STATUSES or intent not in INTENTS or reason not in REASONS
                or not isinstance(docs, tuple) or not isinstance(terms, tuple)):
            raise ValueError("invalid decision")
        if status == "routed":
            locked = tuple(state.get("document_ids") or ()) if state.get("document_route") != "primary default" else ()
            if (not attempted or not docs or len(docs) > 2 or len(set(docs)) != len(docs)
                    or any(d not in (PRIMARY, SECONDARY) for d in docs)
                    or (locked and set(docs) != set(locked)) or (not locked and len(docs) != 1)
                    or intent not in ("lookup", "incident", "ticket_request", "comparison")
                    or not 1 <= len(terms) <= 6 or any(not isinstance(t, str) or not t.strip() or len(t) > 60
                        or any(ord(c) < 32 or ord(c) == 127 for c in t) for t in terms)):
                raise ValueError("invalid routed scope")
        elif docs or terms:
            raise ValueError("non-routed decision has scope")
    except (AttributeError, TypeError, ValueError):
        # A malformed response may have cost a call. Conservatively count it.
        update.update(semantic_attempted=True, llm_calls=state["llm_calls"]+1)
        return _failed(update, "invalid_classifier_output")
    if clock() > state["deadline"]:
        return _failed(update, "router_budget_exhausted")
    if status == "failed":
        return _failed(update, reason)
    update.update(semantic_status=status, semantic_intent=intent, semantic_reason=reason,
                  document_ids=list(docs), document_route="semantic_"+status,
                  semantic_terms=list(terms))
    if status == "clarify":
        update["triage"] = {"kind": "clarify", "question": (
            "Which equipment model, component, LED state or alarm code does this request concern?" if english else
            "Quel modèle d'équipement, composant, état de voyant ou code d'alarme concerne votre demande ?"),
            "uncertainty": ("The equipment or request is ambiguous." if english else "La demande ou l'équipement est ambigu.")}
    elif status == "escalate":
        update["triage"] = {"kind": "escalate", "message": (
            "Stop automated diagnosis and contact an authorized technician. No action was performed." if english else
            "Arrêtez le diagnostic automatisé et contactez un technicien habilité. Aucune action n'a été effectuée."),
            "uncertainty": "Signal critique détecté."}
    elif status == "out_of_scope":
        update.update(evidence=[], feedback=("Outside the authorized indexed corpus." if english else
                                             "Demande hors du corpus documentaire autorisé."))
    return update


def next_after_semantic(state):
    return {"routed": "retrieve", "clarify": "clarify", "escalate": "escalate", "denied": "refuse",
            "out_of_scope": "abstain", "failed": "abstain"}.get(state.get("semantic_status"), "abstain")


def add_semantic_query(queries, state, *, safe_text):
    """One additional scoped local lookup only for otherwise single-query requests.

    Original questions and existing multi-facet plans are always preserved;
    classifier terms are never substituted into the synthesis question.
    """
    if (state.get("semantic_status") != "routed" or len(queries) != 1
            or len(state.get("document_ids") or ()) != 1 or not semantic_text_request(state)):
        return queries
    terms = state.get("semantic_terms") or []
    if not 1 <= len(terms) <= 6:
        return queries
    hint = " ".join(t for t in terms if isinstance(t, str) and len(t) <= 60 and safe_text(t)).strip()
    if not hint or not safe_text(hint) or hint.casefold() == queries[0].strip().casefold():
        return queries
    return (hint, *queries)


def semantic_ticket_intent(out):
    """None means the legacy path is unchanged; False suppresses suggestions."""
    status = out.get("semantic_status")
    if status in (None, "not_applicable"):
        return None
    return status == "routed" and out.get("semantic_intent") in ("incident", "ticket_request") and len(out.get("document_ids") or ()) == 1


def audit_metadata(out):
    """No raw question, search terms, provider errors or private excerpts."""
    status = out.get("semantic_status") or "guard_stop"
    return {"backend": "multiagent", "router_model": ROUTER_MODEL, "router_status": status,
            "router_intent": out.get("semantic_intent", "unclear"), "router_reason": out.get("semantic_reason", "guard_stop"),
            "router_attempted": bool(out.get("semantic_attempted")), "router_seconds": round(out.get("semantic_elapsed_s", 0.0), 3),
            "router_input_count": out.get("semantic_input_count"), "router_output_count": out.get("semantic_output_count"),
            "router_documents": list(out.get("document_ids") or ())}
