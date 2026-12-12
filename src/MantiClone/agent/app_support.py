"""Everything the Streamlit page needs that is not drawing: background run, ACL-checked element lookup, approval.
Kept free of Streamlit so it can be tested without it."""
from dataclasses import dataclass
import threading
import time
from pathlib import Path

from MantiClone.equipment import asset_id, resolve_asset
from MantiClone.generation.schema import ProposedTicket
from MantiClone.ingest.load import connect
from MantiClone.mcp_server.auth import content_hash, mint_auth_token, secret_from_env
from MantiClone.mcp_server import tickets as ticket_service
from MantiClone.retrieval.scope import PRIMARY, SECONDARY, equipment_documents, is_uploaded_id

from .graph import run_agent
from .mcp_client import approve_and_create_ticket, proposal_is_safe
from .runtime import build_agent
from .ticket_draft import build_ticket_draft, ticket_answer_context
from .timing import collect

DEMO_PHOTOS = {"Aucune": None, "Panneau AL-01": "data/demo/panel_AL-01.png",
               "Photo floue": "data/demo/panel_blurry.png", "Voyant sans code": "data/demo/panel_no_code.png"}


class Job:
    """One agent run in a background thread: Streamlit reruns on every click and must not kill a minutes-long run."""

    def __init__(self, fn):
        self.result, self.error, self.started, self.finished = None, None, time.time(), None
        threading.Thread(target=self._run, args=(fn,), daemon=True).start()

    def _run(self, fn):
        try:
            self.result = fn()
        except Exception as e:  # shown as its type only: messages can carry server internals
            self.error = e
        finally:
            self.finished = time.time()

    @property
    def done(self) -> bool:
        return self.finished is not None


def run_request(question: str, user: dict, audit, *, image: bytes | None = None, equipment_id: str | None = None,
                judge: bool | None = None, timeout_s: float = 900, backend: str = "ollama",
                manual_id: str | None = None) -> dict:
    """Runs the whole graph for an authenticated user and writes the audit record. Returns what the page shows."""
    # Preserve the local laptop path; verify Groq answers by default.
    if backend not in ("ollama", "groq", "multiagent"):
        from .runtime import ConfigError
        raise ConfigError("Backend inconnu ou retire.")
    multiagent = backend == "multiagent"
    if multiagent:
        import os
        from .runtime import ConfigError
        if os.environ.get("MAINTIDOC_MULTIAGENT") != "1":
            raise ConfigError("Le profil multiagent est desactive.")
        if judge is False:
            raise ConfigError("La verification est obligatoire en mode multiagent.")
        from providers.semantic_router import classify_indexed
        judge = True
    if judge is None:
        judge = backend == "groq"
    t0 = time.time()
    with connect() as conn:
        if multiagent:
            graph, prompt, model = build_agent(conn, timeout_s, judge=True, backend="groq",
                semantic_classifier=lambda question, user, **scope: classify_indexed(conn, question, user, **scope))
        else:
            graph, prompt, model = build_agent(conn, timeout_s, judge=judge, backend=backend)
        with collect() as calls:
            scope = {} if manual_id is None else {"manual_id": manual_id}
            out = run_agent(graph, question, user, image=image, equipment_id=equipment_id, **scope)
    elapsed = time.time() - t0
    meta = {}
    if multiagent:
        from .multiagent_policy import audit_metadata
        meta = audit_metadata(out)
    rid = audit.log_request(out, user, question, elapsed, prompt=prompt["version"], model=model, judge=judge, **meta)
    return {"out": out, "question": question, "elapsed": elapsed, "request_id": rid, "prompt": prompt["version"],
            "model": model, "calls": calls}


def list_manuals(conn, groups: list[str]) -> dict[str, str]:
    """Only supported, indexed manuals with at least one ACL-visible element."""
    if not groups:
        return {}
    rows = conn.execute(
        "SELECT DISTINCT d.document_id, d.title FROM documents d "
        "WHERE (d.document_id = ANY(%s) OR (d.equipment_type='uploaded_pdf' AND d.document_id ~ '^PDF-[A-F0-9]{24}$')) "
        "AND EXISTS (SELECT 1 FROM elements e "
        "WHERE e.document_id=d.document_id AND e.revision=d.revision AND e.acl_groups && %s::text[]) "
        "ORDER BY d.document_id, d.title", ([PRIMARY, SECONDARY], list(groups))).fetchall()
    by_id = dict(rows)
    ordered = {doc: by_id[doc] for doc in (PRIMARY, SECONDARY) if doc in by_id}
    ordered.update({doc: by_id[doc] for doc in sorted(by_id) if is_uploaded_id(doc)})
    return ordered


def manual_catalog(user: dict) -> dict[str, str]:
    if not user.get("id") or not user.get("groups"):
        return {}
    with connect() as conn:
        return list_manuals(conn, user["groups"])


def may_read_tickets(user: dict) -> bool:
    groups = user.get("groups")
    return bool(user.get("id") and isinstance(groups, (list, tuple, set, frozenset))
                and set(groups) & ticket_service.READ_GROUPS)


def ticket_catalog(user: dict) -> list[dict]:
    """Server-side authenticated read, not a new agent tool or a write path."""
    if not may_read_tickets(user):
        raise PermissionError("ticket history access denied")
    secret = secret_from_env()
    token = mint_auth_token(user["id"], list(user["groups"]), secret)
    with connect() as conn:
        return ticket_service.list_tickets(conn, secret, token)


def fetch_element(conn, groups: list[str], document_id: str, element_id: str) -> dict | None:
    """The text of a cited element, only if the user's groups may see it (the ACL applies on open, not only on search)."""
    row = conn.execute(
        "SELECT page, modality, text, image_path, meta->>'vlm_description' FROM elements "
        "WHERE document_id=%s AND element_id=%s AND acl_groups && %s::text[] LIMIT 1",
        (document_id, element_id, list(groups))).fetchone()
    if not row:
        return None
    page, modality, text, image_path, description = row
    return {"page": page, "modality": modality, "text": text or "", "image_path": image_path,
            "description": description}


def ticket_document(result: dict | None, user: dict) -> str | None:
    """A completed, single-manual answer is required before assigning an asset."""
    if not result or not result.get("request_id") or not may_create_ticket(user):
        return None
    out, final = result["out"], result["out"]["final"]
    from .multiagent_policy import semantic_ticket_intent
    semantic = semantic_ticket_intent(out)
    if semantic is not None:
        from .ticket_draft import ticket_declined
        if not semantic or ticket_declined(result.get("question", "")):
            return None
    docs = set(out.get("document_ids") or ()) | {c.document_id for c in final.citations}
    if final.status != "answered" or not final.citations or len(docs) != 1:
        return None
    doc = next(iter(docs))
    return doc if doc in (PRIMARY, SECONDARY) else None


def bind_ticket_asset(result: dict, user: dict, equipment_id: str) -> dict | None:
    """Attach an operator-confirmed asset to a ticket-only copy of an answer.

    A PDF identifies a manual, not an installed device. Never manufacture an
    asset from a manual ID, override an existing asset, or reuse another asset's
    ticket history. The original answer and its audited request are unchanged.
    """
    doc = ticket_document(result, user)
    if doc is None:
        return None
    out = result["out"]
    eq = resolve_asset(result["question"], equipment_id) if equipment_id else None
    if not eq or equipment_documents(eq) != (doc,):
        return None
    original = out.get("equipment_id")
    if original is not None and asset_id(original) != eq:
        return None
    bound = {**result, "out": {**out, "equipment_id": eq,
                              "tickets": out.get("tickets") if original is not None else []}}
    return bound if draft_for(bound, user) else None


def draft_for(result: dict, user: dict | None = None):
    """The ticket a person is asked to approve, or None (needs an answered request about a known equipment)."""
    out, final = result["out"], result["out"]["final"]
    eq = asset_id(out.get("equipment_id"))
    if user is not None and not may_create_ticket(user):
        return None
    docs = set(out.get("document_ids") or ()) | {c.document_id for c in final.citations}
    if docs - {PRIMARY, SECONDARY}:
        return None
    target = equipment_documents(eq)
    if final.status != "answered" or not final.citations or not eq or len(docs) != 1 or (target and not docs.issubset(target)):
        return None
    obs = out.get("observations") or {}
    try:
        draft = build_ticket_draft(eq, question=result["question"], alarm_code=obs.get("alarm_code"),
                                   citations=final.citations, ticket_ids=[t.get("ticket_id") for t in out.get("tickets") or []],
                                   documentary_context=ticket_answer_context(result))
    except Exception:  # invalid equipment id
        return None
    return draft if proposal_is_safe(draft, eq) else None


def content_sha(draft) -> str:
    return content_hash(draft.equipment_id, draft.title, draft.description)


def approve_ticket(draft, shown_sha: str, user: dict, audit, request_id: str, create=None) -> dict:
    """Called only from the Approve click. `shown_sha` is the hash of what the person was shown: any difference refuses."""
    create = create or approve_and_create_ticket
    if not may_create_ticket(user):
        raise PermissionError("maintenance group required")
    checked = ProposedTicket.model_validate(draft.model_dump())
    if checked.model_dump() != draft.model_dump() or content_sha(checked) != shown_sha:
        raise ValueError("ticket content changed after it was shown")
    audit.log_event("ticket_approved", user, request_id=request_id, sha=shown_sha[:16])
    try:
        res = create(equipment_id=checked.equipment_id, title=checked.title, description=checked.description,
                     user_id=user["id"], groups=user["groups"])
        if not isinstance(res, dict) or not isinstance(res.get("ticket_id"), str) or not res["ticket_id"].strip():
            raise RuntimeError("ticket service did not confirm creation")
    except Exception as e:
        audit.log_event("ticket_failed", user, request_id=request_id, error=type(e).__name__)
        raise
    audit.log_event("ticket_created", user, request_id=request_id, ticket_id=res.get("ticket_id"),
                    duplicate=bool(res.get("duplicate")))
    return res


def may_create_ticket(user: dict) -> bool:
    groups = user.get("groups")
    return bool(user.get("id") and isinstance(groups, (list, tuple, set, frozenset)) and "maintenance" in groups)


@dataclass(frozen=True)
class TicketReview:
    """Immutable, server-side snapshot of the exact reviewed content and its context."""
    request_id: str
    user_id: str
    groups: tuple[str, ...]
    equipment_id: str
    title: str
    description: str
    sha: str

    def draft(self) -> ProposedTicket:
        return ProposedTicket(equipment_id=self.equipment_id, title=self.title, description=self.description)


def review_ticket(result: dict, user: dict, title: str, description: str) -> TicketReview:
    """Editing/reviewing is not approval and never calls MCP."""
    base = draft_for(result, user)
    if base is None or not result.get("request_id"):
        raise ValueError("no eligible result for this ticket")
    draft = ProposedTicket(equipment_id=base.equipment_id, title=title, description=description)
    return TicketReview(result["request_id"], user["id"], tuple(sorted(user["groups"])),
                        draft.equipment_id, draft.title, draft.description, content_sha(draft))


def approve_review(review: TicketReview, result: dict, user: dict, audit, create=None) -> dict:
    """Only the explicit confirmation of the displayed snapshot can reach MCP.
    Re-check the user, request and equipment; edits must be reviewed again.
    The UI consumes the snapshot before making the call to prevent rerun replay.
    """
    base = draft_for(result, user)
    if (base is None or review.request_id != result.get("request_id") or review.user_id != user.get("id")
            or review.groups != tuple(sorted(user.get("groups") or [])) or review.equipment_id != base.equipment_id):
        raise ValueError("ticket review is no longer valid for this request")
    draft = review.draft()
    return approve_ticket(draft, review.sha, user, audit, review.request_id, create=create)


def demo_photo(name: str) -> bytes | None:
    path = DEMO_PHOTOS.get(name)
    return Path(path).read_bytes() if path and Path(path).exists() else None
