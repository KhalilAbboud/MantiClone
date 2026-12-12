"""The MaintiDoc workflow. Routing, budgets, refusals and hard stops are plain code; models only read and write."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from MantiClone.equipment import ASSET_RE, resolve_asset
from MantiClone.generation.citations import check_citations, trim_citations
from MantiClone.generation.claim_review import ClaimReview, ReviewContractError, rejected_claims, safe_review_text, source_key, validate_review
from MantiClone.generation.output_checks import output_errors
from MantiClone.generation.judge import JudgeFailed, JudgeOut, apply_verdicts
from MantiClone.generation.schema import AnswerOut
from MantiClone.generation.synthesize import OutputTruncated, PromptTooLong, Synthesis, shown_evidence
from MantiClone.retrieval.evidence import Evidence
from MantiClone.retrieval.planning import evidence_key, merge_results, merge_repair_results, plan_queries, prioritize_facet_hits
from MantiClone.retrieval.profile import complex_answer_enabled, complex_question
from MantiClone.retrieval.scope import DocumentScope, equipment_documents, route_documents, select_manual, is_uploaded_id
from MantiClone.retrieval.visual_match import VisualMatch

from .guard import filter_evidence, filter_observations, filter_tickets
from .photo_match import best_match, element_text, tokens
from .reply_language import english_reply
from .state import AgentState
from .multiagent_policy import (add_semantic_query, next_after_semantic, route_update, semantic_text_request)
from .safety import alarm_codes, hard_stop, led_clarification, observation_text, triage

EQUIPMENT_RE = ASSET_RE  # historical evaluation import

_UNSAFE = re.compile(r"[<>\x00-\x1f]")


def _clean_ticket(t: dict) -> dict:
    """Ticket text comes from a service, not from us: strip markup/control chars and cap length before the prompt."""
    return {k: (_UNSAFE.sub(" ", v)[:200] if isinstance(v, str) else v) for k, v in t.items()}


def _notes(state, new: list[str]) -> list[str]:
    return list(dict.fromkeys([*state.get("guard_notes", []), *new]))


def _clean_value(v):
    """Photo observations come from a model that read untrusted pixels: same treatment as ticket text."""
    if isinstance(v, str):
        return _UNSAFE.sub(" ", v)[:300]
    if isinstance(v, dict):
        return {str(k)[:60]: _clean_value(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_clean_value(x) for x in v[:20]]
    return v


@dataclass
class AgentConfig:
    max_llm_calls: int = 6  # the spec's targets; a slow laptop raises timeout_s, not the call count
    max_retries: int = 1
    max_citations: int = 4  # a small model cites everything it saw; keep the ones closest to the answer
    max_mcp_calls: int = 3  # the spec's budget per request
    timeout_s: float = 60.0
    block_on_unsupported_claims: bool = False  # claim-level flags of a small judge are noisy: advisory by default
    localize_replies: bool = False  # enabled by the v4 runtime; legacy graph callers retain French messages
    adaptive_retrieval: bool = False  # v4 runtime opts in; legacy callers retain a single search
    strict_output: bool = False  # v4 runtime: validate format and do not silently trim citations


@dataclass
class Deps:
    retrieve: Callable[[str, list[str]], list[Evidence]]  # (query, groups) -> evidence
    synthesize: Callable[[str, list[Evidence], dict | None, str | None], AnswerOut]  # + observations, feedback
    analyze: Callable[[bytes], dict] | None = None  # photo -> observations (needed only when a photo is sent)
    clock: Callable[[], float] = field(default=time.monotonic)
    judge: Callable[[AnswerOut, list[Evidence]], JudgeOut] | None = None  # None = structural check only
    fetch_tickets: Callable[[str, dict], list[dict]] | None = None  # (equipment_id, user_dict) -> tickets
    ocr: Callable[[bytes], str] | None = None  # photo -> text printed on it
    document_router: Callable[[str, str | None, dict | None], DocumentScope] | None = None
    claim_judge: Callable[..., ClaimReview] | None = None
    match_photo: Callable[..., VisualMatch | None] | None = None
    cloud_vision: bool = False  # model-derived text is a hint, never a scope or asset identifier
    semantic_classifier: Callable[..., object] | None = None  # opt-in text-only classifier


def build_graph(deps: Deps, cfg: AgentConfig = AgentConfig()):
    complex_enabled = complex_answer_enabled()

    def use_compact(state):
        return (complex_enabled and cfg.strict_output and isinstance(deps.synthesize, Synthesis)
                and callable(getattr(deps.synthesize.client, "groq_budget", None))
                and not state.get("image")
                and not state.get("observations") and not state.get("tickets")
                and complex_question(state["question"]))

    def request_retriever(state):
        selector = getattr(deps.retrieve, "for_request", None)
        if not callable(selector):
            return None, deps.retrieve
        return selector(state["question"], has_image=bool(state.get("image")),
                        observations=state.get("observations"))

    def english(state: AgentState) -> bool:
        return cfg.localize_replies and english_reply(state["question"])

    def out_of_budget(state: AgentState) -> str | None:
        if state["llm_calls"] >= cfg.max_llm_calls:
            return "budget d'appels au modèle atteint"
        if deps.clock() > state["deadline"]:
            return "délai de traitement dépassé"
        return None

    def authz(state: AgentState):
        return {"trace": ["authz"], "deadline": deps.clock() + cfg.timeout_s, "llm_calls": 0, "retries": 0,
                "feedback": None, "triage": None, "draft": None, "no_retry": False, "judge_notes": [],
                "mcp_calls": 0, "mcp_error": None, "guard_notes": [], "claim_reviews": [], "review_errors": [], "repair_topics": []}

    def refuse(state: AgentState):
        return {"trace": ["refuse"], "final": AnswerOut(
            status="refused", answer=("Access denied: this user has no authorized access group." if english(state) else
                                      "Accès refusé : aucun groupe d'accès n'est autorisé pour cet utilisateur."))}

    def analyze_image(state: AgentState):
        """Whatever the picture is, try to read it: OCR always (it needs no model), the vision model when there is one.
        A failure of either is a note, never a stop: the picture is then looked for in the documents with what was read."""
        update, notes, texts = {"trace": ["analyze_image"], "llm_calls": state["llm_calls"]}, [], []
        obs = dict(state.get("observations") or {})
        # Keep pre-analysis signals even if the vision model overwrites its fields.
        reported = observation_text(obs)
        if deps.ocr:
            try:
                texts.append(deps.ocr(state["image"]))
            except Exception as e:
                notes.append(f"lecture OCR de la photo impossible ({type(e).__name__})")
        # Avoid uploading a photo when we already know the safety gate will stop.
        # Keep the local Ollama path unchanged. Cloud observations stay separate
        # from OCR and operator evidence, and cannot silently re-route a request.
        cloud_stop = deps.cloud_vision and hard_stop(state["question"], obs,
                        extra_observed_text="\n".join(t or "" for t in texts), english=english(state))
        cloud_allowed = not deps.cloud_vision or (state["user"].get("id") and not cloud_stop)
        if deps.cloud_vision:
            update["vision_status"] = "skipped"
        if deps.analyze and cloud_allowed and not out_of_budget(state):
            update["llm_calls"] += 1
            try:
                vlm = deps.analyze(state["image"])
                if deps.cloud_vision:
                    # Preserve raw critical signals even if the injection guard removes them.
                    reported = "\n".join((reported, observation_text(vlm)))
                    clean, rejected = filter_observations(vlm)
                    notes.extend(rejected)
                    clean = _clean_value(clean)
                    obs["cloud_vision"] = clean
                    visible = "\n".join(clean.get("visible_text") or [])
                    update["cloud_photo_text"] = visible
                    update["cloud_photo_hint"] = " ".join((visible, clean.get("notes") or ""))[:300]
                    update["vision_status"] = "completed"
                else:
                    obs.update(vlm)
                    texts += [t for t in vlm.get("visible_text") or [] if isinstance(t, str)]
            except Exception as e:  # model, transport or schema failure
                notes.append(f"analyse de la photo par le modèle impossible ({type(e).__name__})")
                if deps.cloud_vision:
                    update["vision_status"] = "failed"
        lines = dict.fromkeys(line.strip() for t in texts for line in (t or "").splitlines() if line.strip())
        photo_text = "\n".join(lines)
        if photo_text:
            obs["visible_text"] = list(lines)[:20]
            codes = alarm_codes(photo_text)
            if not obs.get("alarm_code") and len(codes) == 1:
                obs["alarm_code"] = next(iter(codes)).upper()
        return {**update, "observations": obs, "photo_text": photo_text, "reported_observation_text": reported, "guard_notes": _notes(state, notes)}

    def photo_gate(state: AgentState):
        """Is the picture in the documents? If nothing retrieved contains it, say so and ask: it may come from another
        document, or be only a fragment."""
        text = state.get("photo_text") or ""
        visual = state.get("visual_match") or {}
        if visual and any(evidence_key(e) == (visual["document_id"], visual["element_id"])
                          and e.modality == "figure" for e in state["evidence"]):
            obs = dict(state.get("observations") or {})
            if visual.get("method") == "clip":
                # Approximate similarity supplies a reference, never an identified
                # asset or confirmed interpretation of the technician's pixels.
                for key in ("matched_element", "matched_document"):
                    obs.pop(key, None)
                obs.update(match_method="clip similarity", visual_reference={
                    "document_id": visual["document_id"], "element_id": visual["element_id"],
                    "page": visual["page"], "confirmed": False})
            else:
                obs.update(matched_element=visual["element_id"], matched_document=visual["document_id"],
                           match_method="visual near-duplicate")
            return {"trace": ["photo_gate"], "observations": obs}
        found, _ = best_match(text, state["evidence"], alarm_codes(text))
        if found is not None:
            return {"trace": ["photo_gate"], "observations": {**(state.get("observations") or {}), "matched_element": found.element_id}}
        # A transcription made by a cloud model can supply a *tentative* reference
        # when local OCR and visual matching failed. A description alone is not
        # a match; require an actual transcribed code or multiple matching words.
        cloud_text = state.get("cloud_photo_text") or ""
        cloud_codes = alarm_codes(cloud_text)
        if cloud_codes or len(tokens(cloud_text)) >= 2:
            candidate, score = best_match(cloud_text, state["evidence"], cloud_codes)
            if candidate is not None and (cloud_codes & alarm_codes(element_text(candidate)) or
                    (score >= .75 and len(tokens(cloud_text) & tokens(element_text(candidate))) >= 2)):
                return {"trace": ["photo_gate"], "cloud_photo_reference": True,
                        "evidence": [candidate, *[e for e in state["evidence"] if evidence_key(e) != evidence_key(candidate)]],
                        "observations": {**(state.get("observations") or {}), "cloud_reference": {
                            "document_id": candidate.document_id, "element_id": candidate.element_id,
                            "confirmed": False}}}
        if english(state):
            if not tokens(text):
                question = ("I cannot read text on this image to find it in the documents. "
                            "Can you identify the equipment or alarm code, or provide a wider photo?")
                uncertainty = "No readable text in the image."
            else:
                question = ("I cannot match this image to the authorized documents. Can you identify its origin, "
                            "the equipment or what you are looking for?")
                uncertainty = "The image does not match any authorized passage or figure."
            return {"trace": ["photo_gate"], "triage": {"kind": "clarify", "question": question,
                    "uncertainty": uncertainty}}
        if not tokens(text):
            return {"trace": ["photo_gate"], "triage": {"kind": "clarify", "question":
                    "Je n'arrive pas à lire de texte sur cette image, donc je ne peux pas la retrouver dans les documents. "
                    "Pouvez-vous préciser ce qu'elle montre (équipement, code d'alarme) ou en envoyer une plus complète ?",
                    "uncertainty": "Aucun texte lisible sur l'image."}}
        return {"trace": ["photo_gate"], "triage": {"kind": "clarify", "question":
                "Je ne retrouve pas cette image dans les documents autorisés. Vient-elle d'un autre document, ou est-elle "
                "incomplète ? Pouvez-vous indiquer d'où elle vient ou ce que vous cherchez ?",
                "uncertainty": "L'image ne correspond à aucun passage ni schéma des documents autorisés."}}

    def gate(state: AgentState):
        # Safety wins over conflicts, document defaults and documentary wording.
        # Check raw signals before filtering; filtering cannot erase a critical code.
        raw = state.get("observations") or {}
        extra = "\n".join((state.get("reported_observation_text") or "", state.get("photo_text") or ""))
        decision = hard_stop(state["question"], raw, extra_observed_text=extra, english=english(state))
        update = {"trace": ["gate"], "triage": decision}
        if decision is not None:
            return update
        if is_uploaded_id(state.get("manual_id")) and state.get("image"):
            update["triage"] = {"kind": "clarify", "question": (
                "Ask a text-only question about the selected uploaded PDF." if english(state) else
                "Posez une question textuelle sur le PDF importe, sans photo."),
                "uncertainty": "Uploaded PDFs are indexed as text only."}
            return update
        obs, notes = filter_observations(dict(raw))
        router = deps.document_router or route_documents
        route = select_manual(router(state["question"], state.get("equipment_id"), obs), state.get("manual_id"))
        update["guard_notes"] = _notes(state, notes)
        if deps.document_router is not None or state.get("manual_id") is not None:
            update.update(document_ids=list(route.document_ids), document_route=route.reason)
            if route.conflict:
                update["triage"] = {"kind": "clarify", "question":
                                    ("Which manual or equipment model does this request concern?" if english(state) else
                                     "Quel manuel ou modèle d'équipement concerne la demande ?"),
                                    "uncertainty": ("The equipment information conflicts." if english(state) else
                                                    "Les indications d'équipement sont contradictoires.")}
                return update
        if deps.semantic_classifier is not None:
            if is_uploaded_id(state.get("manual_id")):
                update.update(semantic_status="not_applicable", semantic_reason="uploaded_manual")
            elif semantic_text_request(state):
                # The semantic node uses the current ACL catalog and the existing LED
                # guard. The hard stop and explicit conflicts above always win.
                update.update(document_ids=list(route.document_ids), document_route=route.reason)
                return update
            else:
                update.update(semantic_status="not_applicable", semantic_reason="photo_or_observations")
        update["triage"] = led_clarification(state["question"], obs, route, has_image=bool(state.get("image")), english=english(state))
        return update

    def semantic_route(state: AgentState):
        return route_update(state, deps.semantic_classifier, clock=deps.clock,
                            budget_error=out_of_budget(state), english=english(state))

    def escalate(state: AgentState):
        t = state["triage"]
        return {"trace": ["escalate"], "final": AnswerOut(
            status="escalate", answer=t["message"], uncertainties=[t["uncertainty"]])}

    def clarify(state: AgentState):
        t = state["triage"]
        return {"trace": ["clarify"], "final": AnswerOut(
            status="needs_clarification", answer=("More information is needed for a reliable answer." if english(state) else
                                                  "Information insuffisante pour répondre de façon fiable."),
            uncertainties=[t["uncertainty"]], clarification_question=t["question"])}

    def retrieve(state: AgentState):
        code = (state.get("observations") or {}).get("alarm_code")
        query = " ".join(x for x in (state["question"], code, (state.get("photo_text") or "")[:300]) if x)  # the photo's text is a query too
        if state.get("cloud_photo_hint"):
            query += " " + state["cloud_photo_hint"]
        scope = state.get("document_ids")
        kw = {} if scope is None else {"document_ids": scope}
        visual, visual_hits, visual_notes = {}, [], []
        if state.get("image") and deps.match_photo is not None and deps.clock() <= state["deadline"]:
            try:
                match = deps.match_photo(state["image"], state["user"]["groups"], **kw)
                if match is not None and (scope is None or match.figure.document_id in scope):
                    candidates, visual_notes = filter_evidence([match.figure, *match.context])
                    visual_hits = [e for e in candidates if e.document_id == match.figure.document_id
                                   and e.revision == match.figure.revision]
                    if any(evidence_key(e) == evidence_key(match.figure) for e in visual_hits):
                        visual = {"document_id": match.figure.document_id, "element_id": match.figure.element_id,
                                  "page": match.figure.page, "score": round(match.score, 4),
                                  "method": match.method}
                        query = f"{query} {match.figure.text[:200]}"
                    else:
                        visual_hits = []
            except Exception as exc:
                visual_notes.append(f"visual matching failed ({type(exc).__name__})")
        selected_profile, search = request_retriever(state)
        profile_update = {"retrieval_profile_used": selected_profile} if selected_profile else {}
        queries = (plan_queries(query, document_ids=scope or ())
                   if cfg.adaptive_retrieval and not state.get("image") and not code else (query,))
        queries = add_semantic_query(queries, state, safe_text=safe_review_text)
        results, notes, report = [], visual_notes, []
        for part in queries:
            # Bound the additional local retrieval work by the existing deadline.
            if len(queries) > 1 and deps.clock() > state["deadline"]:
                return {"trace": ["retrieve"], "evidence": [], "retrieval_error": "retrieval deadline exceeded",
                        "retrieval_queries": report, "guard_notes": _notes(state, notes), **profile_update}
            try:
                hits, rejected = filter_evidence(search(part, state["user"]["groups"], **kw))
            except Exception as exc:
                if len(queries) == 1:
                    raise  # retain historical single-search exception behavior
                return {"trace": ["retrieve"], "evidence": [],
                        "retrieval_error": f"retrieval failed ({type(exc).__name__})",
                        "retrieval_queries": report, "guard_notes": _notes(state, notes), **profile_update}
            notes.extend(rejected)
            if scope is not None:
                # Defence in depth on EVERY search; a subquery cannot re-route.
                hits = [e for e in hits if e.document_id in scope]
            if len(queries) > 1 and len(report) < len(queries) - 1:
                hits = prioritize_facet_hits(part, hits)
            results.append(hits)
            report.append({"query": part, "keys": [evidence_key(e) for e in hits],
                           "direct": [evidence_key(e) for e in hits if e.why.startswith("retrieved")],
                           "kind": "single" if len(queries) == 1 else
                           ("original" if len(report) == len(queries) - 1 else "facet")})
        if len(queries) > 1 and deps.clock() > state["deadline"]:
            return {"trace": ["retrieve"], "evidence": [], "retrieval_error": "retrieval deadline exceeded",
                    "retrieval_queries": report, "guard_notes": _notes(state, notes), **profile_update}
        kept = merge_results(results)
        if visual_hits:
            # A known figure and its local explanatory context outrank generic
            # question hits; preserve distinct document-qualified keys.
            unique = {}
            for item in [*visual_hits, *kept]:
                unique.setdefault(evidence_key(item), item)
            kept = list(unique.values())[:24]
        update = {"trace": ["retrieve"], "evidence": kept, "guard_notes": _notes(state, notes),
                  "retrieval_queries": report, **profile_update}
        if visual:
            update["visual_match"] = visual
        if scope is not None and set(scope) - {e.document_id for e in kept}:
            # A requested manual may be absent or inaccessible. Do not fall back
            # to another manual or claim a complete comparison from one side.
            update.update(evidence=[], feedback="sources pertinentes insuffisantes dans les documents demandés")
        elif notes and not kept:
            update["feedback"] = "toutes les sources récupérées contenaient des instructions suspectes"
        return update

    def enrich_mcp(state: AgentState):
        base = {"trace": ["enrich_mcp"]}
        if any(is_uploaded_id(d) for d in state.get("document_ids") or []):
            return {**base, "equipment_id": None, "tickets": []}
        if not deps.fetch_tickets or len(state.get("document_ids") or []) > 1:
            return base
        eq_id = resolve_asset(state["question"], state.get("equipment_id"))
        if not eq_id:
            return {**base, "equipment_id": None}
        equipment_scope = equipment_documents(eq_id)
        if equipment_scope and state.get("document_ids") and not set(equipment_scope).issubset(state["document_ids"]):
            return {**base, "equipment_id": None}  # never attach another family's history
        used = state.get("mcp_calls", 0)
        if used >= cfg.max_mcp_calls:
            return {**base, "mcp_error": "budget d'appels MCP atteint"}
        update = {**base, "equipment_id": eq_id, "mcp_calls": used + 1}
        try:
            tix = deps.fetch_tickets(eq_id, state["user"])
            ok, notes = filter_tickets([t for t in tix[:10] if isinstance(t, dict)])
            return {**update, "tickets": [_clean_ticket(t) for t in ok], "guard_notes": _notes(state, notes)}
        except Exception as e:  # keep answering without ticket context, but say why
            return {**update, "tickets": [], "mcp_error": type(e).__name__ + (f": {str(e)[:150]}" if isinstance(e, PermissionError) else "")}

    def synthesize(state: AgentState):
        if reason := out_of_budget(state):
            return {"trace": ["synthesize"], "draft": None, "feedback": reason}
        update = {"trace": ["synthesize"], "llm_calls": state["llm_calls"] + 1, "feedback": None}
        raw_obs, obs_notes = filter_observations(dict(state.get("observations") or {}))
        obs = _clean_value(raw_obs)
        update["guard_notes"] = _notes(state, obs_notes)
        if state.get("tickets"):
            obs["open_tickets"] = state["tickets"]
        try:
            if isinstance(deps.synthesize, Synthesis):
                # Reset on every attempt. A preflight rejection must not reuse the previous packet.
                update.update(shown_evidence=[], context_budget=None, llm_calls=state["llm_calls"])
                compact_kw = ({"compact": use_compact(state)}
                              if complex_enabled or type(deps.synthesize) is Synthesis else {})
                prepared = deps.synthesize.prepare(state["question"], state["evidence"], obs or None, state.get("feedback"), **compact_kw)
                if use_compact(state) and prepared.context_budget is not None:
                    update["complex_answer_policy_used"] = True
                update.update(shown_evidence=prepared.evidence, context_budget=prepared.context_budget)
                scope = state.get("document_ids") or []
                visual = state.get("visual_match") or {}
                if visual and not any(evidence_key(e) == (visual["document_id"], visual["element_id"])
                                      for e in prepared.evidence):
                    raise PromptTooLong("matched figure does not fit in the synthesis context")
                cloud_ref = (obs or {}).get("cloud_reference") or {}
                if state.get("cloud_photo_reference") and not any(
                        evidence_key(e) == (cloud_ref.get("document_id"), cloud_ref.get("element_id")) for e in prepared.evidence):
                    raise PromptTooLong("tentative visual reference does not fit in the synthesis context")
                if set(scope) - {e.document_id for e in prepared.evidence}:
                    raise PromptTooLong("le contexte ne contient pas toutes les sources documentaires demandées")
                update["llm_calls"] = state["llm_calls"] + 1
                update["draft"] = deps.synthesize.generate(prepared)
            else:  # injected synthesis functions use the original evidence contract
                update["draft"] = deps.synthesize(state["question"], state["evidence"], obs or None,
                                                  state.get("feedback"))
        except PromptTooLong as e:  # the same prompt would fail again: do not burn a retry on it
            update.update(draft=None, no_retry=True, feedback=f"contexte saturé : {e}")
        except OutputTruncated as e:
            if use_compact(state):
                # A single shorter resynthesis can repair an overlong draft;
                # never parse or expose the truncated output. Existing call,
                # time and retry limits still apply.
                update.update(draft=None, feedback="Previous output was truncated. Return a shorter complete JSON answer; "
                              "use concise bullets or table cells, no repetition, and preserve all supported requested parts.")
            else:
                update.update(draft=None, no_retry=True, feedback=str(e))
        except (ValidationError, ValueError) as e:  # the model broke the answer schema
            update.update(draft=None, feedback=f"réponse invalide : {e}")
        return update

    def verify(state: AgentState):
        draft = state["draft"]
        if draft.status not in ("answered", "partial"):  # a clarification or an abstention has nothing to cite
            return {"trace": ["verify"]}
        shown = state.get("shown_evidence")
        if shown is None:  # injected legacy synthesis functions
            shown = shown_evidence(state["evidence"])
        bad = [c for c in check_citations(draft, shown) if not c.ok]
        if bad:
            why = "; ".join(f"{c.citation.element_id} ({c.reason})" for c in bad)
            return {"trace": ["verify"], "draft": None, "feedback": f"citations invalides : {why}"}
        if cfg.strict_output or deps.claim_judge is not None:
            errors = output_errors(state["question"], draft, shown, cfg.max_citations)
            if errors:
                return {"trace": ["verify"], "draft": None, "feedback": " ".join(errors), "repair_topics": []}
        else:
            draft = trim_citations(draft, state["evidence"], cfg.max_citations)  # historical path
        scope = set(state.get("document_ids") or [])
        if len(scope) > 1 and scope - {c.document_id for c in draft.citations}:
            return {"trace": ["verify"], "draft": None,
                    "feedback": "la réponse comparative doit citer chaque manuel demandé"}
        visual = state.get("visual_match") or {}
        if visual.get("method") == "clip" and not any(
                e.document_id == visual["document_id"] and e.element_id == visual["element_id"]
                and e.modality == "figure" for e in shown):
            return {"trace": ["verify"], "draft": None,
                    "feedback": "The tentative visual reference was not in the answer context."}
        if deps.claim_judge is not None:
            return review_claims(state, draft, shown)
        if deps.judge is None:
            return {"trace": ["verify"], "draft": draft}
        if reason := out_of_budget(state):  # citations cannot be checked in time: do not answer unchecked
            return {"trace": ["verify"], "draft": None, "feedback": reason}
        cited = {(c.document_id, c.element_id) for c in draft.citations}
        update = {"trace": ["verify"], "llm_calls": state["llm_calls"] + 1}
        try:
            verdict = deps.judge(draft, [e for e in state["evidence"] if (e.document_id, e.element_id) in cited])
        except Exception as e:  # unusable output, model or transport failure: retrying the ANSWER cannot repair it
            detail = str(e) if isinstance(e, JudgeFailed) else type(e).__name__
            return {**update, "draft": None, "no_retry": True,
                    "feedback": f"vérification des citations impossible ({detail})"}
        new_draft, why = apply_verdicts(draft, verdict, cfg.block_on_unsupported_claims)
        if new_draft is not None and len(scope) > 1 and scope - {c.document_id for c in new_draft.citations}:
            new_draft, why = None, "la vérification ne soutient pas chaque manuel demandé"
        return {**update, "draft": new_draft, "feedback": why, "judge_notes": verdict.unsupported_claims}

    def review_claims(state, draft, shown):
        if reason := out_of_budget(state):
            return {"trace": ["verify"], "draft": None, "no_retry": True, "feedback": reason}
        cited_keys = {source_key(c) for c in draft.citations}
        cited = [e for e in shown if source_key(e) in cited_keys]
        update = {"trace": ["verify"], "llm_calls": state["llm_calls"] + 1, "repair_topics": []}
        # A malformed judge response is not the draft's fault. Retry only the
        # review contract, once per request, within the same call/time budget.
        errors = list(state.get("review_errors", []))
        compact_kw = ({"compact": True} if use_compact(state) and
                      getattr(deps.claim_judge, "supports_compact_review", False) is True else {})
        try:
            try:
                verdict = validate_review(deps.claim_judge(state["question"], draft, cited, **compact_kw), draft, cited)
            except ReviewContractError as exc:
                can_retry_review = (not errors and update["llm_calls"] < cfg.max_llm_calls
                                    and deps.clock() <= state["deadline"])
                errors.append(str(exc))
                update["review_errors"] = errors
                if not can_retry_review:
                    raise
                update["llm_calls"] += 1
                try:
                    verdict = validate_review(deps.claim_judge(state["question"], draft, cited, repair=True, **compact_kw), draft, cited)
                except ReviewContractError as second:
                    errors.append(str(second))
                    raise
        except Exception as exc:
            detail = str(exc) if isinstance(exc, JudgeFailed) else type(exc).__name__
            return {**update, "draft": None, "no_retry": True,
                    "feedback": f"claim verification failed ({detail})"}
        rejected = rejected_claims(verdict)
        missing = list(dict.fromkeys(verdict.missing))
        supported_keys = {k for c in verdict.claims if c.verdict == "supported" for k in c.sources}
        unused = cited_keys - supported_keys
        notes = [f"{c.verdict}: {_UNSAFE.sub(' ', c.claim)}: {c.reason}" for c in rejected]
        history = [*state.get("claim_reviews", []), verdict.model_dump()]
        update.update(claim_reviews=history, judge_notes=notes)
        # One bounded repair must leave room for both a synthesis and a fresh review.
        can_repair = (state["retries"] < cfg.max_retries and
                      update["llm_calls"] + 2 <= cfg.max_llm_calls and deps.clock() <= state["deadline"])
        if rejected or unused:
            # Never expose rejected claims as a partial answer. Only a newly reviewed draft can pass.
            feedback = "Unsupported or contradicted claims: " + "; ".join(notes[:6]) if rejected else "Some citations do not support any verified claim."
            if missing:
                feedback += " Missing topics: " + "; ".join(missing)
            return {**update, "draft": None, "feedback": feedback[:1000],
                    "repair_topics": missing[:2], "no_retry": not can_repair}
        if missing:
            if can_repair:
                return {**update, "draft": None, "feedback": "Missing requested information: " + "; ".join(missing)[:800],
                        "repair_topics": missing[:2]}
            # All reviewed claims supported, but incomplete. Never create a ticket from it.
            partial = AnswerOut.model_validate({**draft.model_dump(), "status": "partial", "proposed_ticket": None,
                        "uncertainties": list(dict.fromkeys([*draft.uncertainties, *missing]))})
            return {**update, "draft": partial, "feedback": None}
        return {**update, "draft": draft, "feedback": None}

    def retry(state: AgentState):
        update = {"trace": ["retry"], "retries": state["retries"] + 1}
        topics = state.get("repair_topics") or []
        if not topics or state.get("image"):
            return update
        # Review text is untrusted: it is a search hint only, never a scope or ACL grant.
        scope = state.get("document_ids")
        kw = {} if scope is None else {"document_ids": scope}
        notes, groups, reports = [], [], list(state.get("retrieval_queries") or [])
        _, search = request_retriever(state)
        for topic in list(dict.fromkeys(topics))[:2]:
            if deps.clock() > state["deadline"] or not safe_review_text(topic) or len(topic) > 200:
                break
            try:
                hits, rejected = filter_evidence(search(topic, state["user"]["groups"], **kw))
            except Exception as exc:
                notes.append(f"correction retrieval failed ({type(exc).__name__})")
                continue
            notes.extend(rejected)
            if scope is not None:
                hits = [e for e in hits if e.document_id in scope]
            groups.append(hits)
            reports.append({"query": topic, "keys": [evidence_key(e) for e in hits],
                            "direct": [evidence_key(e) for e in hits if e.why.startswith("retrieved")], "kind": "repair"})
        if groups:
            # Prioritize newly searched topics, preserve the previous packet and fill from the original candidates.
            previous = state.get("shown_evidence") or state["evidence"]
            if use_compact(state):
                # Supported keys from the previous review are prioritization
                # hints only. A fresh full review is still mandatory.
                history = state.get("claim_reviews") or []
                supported = {k for c in (history[-1]["claims"] if history else [])
                             if c["verdict"] == "supported" for k in c["sources"]}
                previous = sorted(previous, key=lambda e: source_key(e) not in supported)
                merged = merge_repair_results(groups, previous, state["evidence"])
            else:
                merged = merge_results([*groups, previous, state["evidence"]])
            if scope is None or set(scope).issubset({e.document_id for e in merged}):
                update["evidence"] = merged
        return {**update, "guard_notes": _notes(state, notes), "retrieval_queries": reports, "repair_topics": []}

    def respond(state: AgentState):
        draft = state["draft"]
        if any(is_uploaded_id(d) for d in state.get("document_ids") or []):
            return {"trace": ["respond"], "equipment_id": None,
                    "final": draft.model_copy(update={"proposed_ticket": None})}
        cloud_reference = state.get("cloud_photo_reference", False)
        if ((state.get("visual_match") or {}).get("method") == "clip" or cloud_reference) and draft.status in ("answered", "partial"):
            # A successful fact check of reference text does not verify the photo.
            # Keep the caveat visible and block ticket preparation from a candidate.
            note = ("CLIP returned a visually similar reference; the identity and state of the uploaded equipment are not confirmed."
                    if english(state) else
                    "CLIP a trouvé une référence visuellement similaire ; l'identité et l'état de l'équipement photographié ne sont pas confirmés.")
            if cloud_reference:
                note = ("The vision model transcribed a possible reference; the identity and state of the uploaded equipment are not confirmed."
                        if english(state) else
                        "Le modèle de vision a transcrit une référence possible ; l'identité et l'état de l'équipement photographié ne sont pas confirmés.")
            draft = AnswerOut.model_validate({**draft.model_dump(), "status": "partial",
                "answer": note + "\n\n" + draft.answer, "proposed_ticket": None,
                "uncertainties": list(dict.fromkeys([*draft.uncertainties, note]))})
            return {"trace": ["respond"], "equipment_id": None, "final": draft}
        if len(state.get("document_ids") or []) > 1:
            # A comparison is not an incident on one asset. No cross-manual ticket.
            return {"trace": ["respond"], "equipment_id": None,
                    "final": state["draft"].model_copy(update={"proposed_ticket": None})}
        return {"trace": ["respond"], "final": state["draft"]}

    def abstain(state: AgentState):
        if state.get("retrieval_error"):
            return {"trace": ["abstain"], "final": AnswerOut(status="failed",
                    answer=("Technical retrieval failure. Please retry." if english(state) else
                            "Échec technique de la recherche. Réessayez."),
                    uncertainties=[state["retrieval_error"]])}
        if english(state):
            if state.get("evidence"):
                return {"trace": ["abstain"], "final": AnswerOut(
                    status="failed", uncertainties=[state.get("feedback") or "Unknown technical failure."],
                    answer="Technical failure, not missing evidence. Please retry or inspect the diagnostic reason.")}
            return {"trace": ["abstain"], "final": AnswerOut(
                status="insufficient_evidence", uncertainties=["No relevant authorized evidence was available for the request."],
                answer="I cannot answer reliably from the available evidence.")}
        if state.get("evidence"):  # sources exist: the pipeline failed (truncation, invalid output, judge, time...), the manual is not at fault
            return {"trace": ["abstain"], "final": AnswerOut(
                status="failed", uncertainties=[state.get("feedback") or "échec technique"],
                answer="Échec technique : la réponse n'a pas pu être produite ou vérifiée. "
                       "Ce n'est pas une absence de sources ; réessayez ou voir la raison indiquée.")}
        reason = state.get("feedback") or "aucune source pertinente accessible"
        return {"trace": ["abstain"], "final": AnswerOut(
            status="insufficient_evidence", uncertainties=[reason],
            answer="Je ne peux pas répondre de façon fiable à partir des sources disponibles.")}

    def failed_or_next(state: AgentState, ok: str):
        if state.get("draft") is not None:
            return ok
        if state.get("no_retry"):
            return "abstain"
        if deps.claim_judge is not None and state["llm_calls"] + 2 > cfg.max_llm_calls:
            return "abstain"  # no corrective synthesis without room for its review
        return "retry" if state["retries"] < cfg.max_retries and not out_of_budget(state) else "abstain"

    def after_authz(state: AgentState):
        if not state["user"].get("groups") or (deps.semantic_classifier is not None and not state["user"].get("id")):
            return "refuse"
        return "analyze_image" if state.get("image") else "gate"

    def after_gate(state: AgentState):
        stop = {"escalate": "escalate", "clarify": "clarify"}.get((state["triage"] or {}).get("kind"))
        if stop:
            return stop
        if (deps.semantic_classifier is not None and semantic_text_request(state)
                and not is_uploaded_id(state.get("manual_id"))):
            return "semantic_route"
        return "retrieve"

    g = StateGraph(AgentState)
    nodes = [("authz", authz), ("refuse", refuse), ("analyze_image", analyze_image), ("gate", gate),
             ("escalate", escalate), ("clarify", clarify), ("retrieve", retrieve), ("photo_gate", photo_gate),
             ("synthesize", synthesize), ("verify", verify), ("retry", retry), ("respond", respond),
             ("abstain", abstain)]
    if deps.semantic_classifier is not None:
        nodes.append(("semantic_route", semantic_route))
    if deps.fetch_tickets is not None:
        nodes.append(("enrich_mcp", enrich_mcp))
    for name, fn in nodes:
        g.add_node(name, fn)
    g.add_edge(START, "authz")
    g.add_conditional_edges("authz", after_authz)
    g.add_edge("analyze_image", "gate")
    g.add_conditional_edges("gate", after_gate)
    if deps.semantic_classifier is not None:
        g.add_conditional_edges("semantic_route", next_after_semantic)
    nxt = "enrich_mcp" if deps.fetch_tickets is not None else "synthesize"
    if deps.fetch_tickets is not None:
        g.add_edge("enrich_mcp", "synthesize")
    # with a picture, "nothing retrieved" is a question for the user (photo_gate), not an abstention
    g.add_conditional_edges("retrieve", lambda s: "photo_gate" if s.get("image") else (nxt if s["evidence"] else "abstain"))
    g.add_conditional_edges("photo_gate", lambda s: "clarify" if (s.get("triage") or {}).get("kind") == "clarify" else nxt)
    g.add_conditional_edges("synthesize", lambda s: failed_or_next(s, "verify"))
    g.add_conditional_edges("verify", lambda s: failed_or_next(s, "respond"))
    g.add_edge("retry", "synthesize")
    for end in ("refuse", "escalate", "clarify", "respond", "abstain"):
        g.add_edge(end, END)
    return g.compile()


def run_agent(graph, question: str, user: dict, observations: dict | None = None,
              image: bytes | None = None, equipment_id: str | None = None, *, manual_id: str | None = None) -> AgentState:
    initial = {"question": question, "user": user, "observations": observations, "image": image,
               "equipment_id": equipment_id, "trace": []}
    if manual_id is not None:
        initial["manual_id"] = manual_id
    return graph.invoke(initial)
