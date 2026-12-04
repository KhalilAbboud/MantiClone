"""Everything the Streamlit page needs that is not drawing: background run, ACL-checked element lookup, approval.
Kept free of Streamlit so it can be tested without it."""
import hashlib
import threading
import time
from pathlib import Path

from MantiClone.ingest.load import connect

from .graph import run_agent
from .mcp_client import approve_and_create_ticket, proposal_is_safe
from .runtime import build_agent
from .ticket_draft import build_ticket_draft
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
                judge: bool | None = None, timeout_s: float = 900, backend: str = "ollama") -> dict:
    """Runs the whole graph for an authenticated user and writes the audit record. Returns what the page shows."""
    # Preserve the local laptop path; verify Groq answers by default.
    if judge is None:
        judge = backend == "groq"
    t0 = time.time()
    with connect() as conn:
        graph, prompt, model = build_agent(conn, timeout_s, judge=judge, backend=backend)
        with collect() as calls:
            out = run_agent(graph, question, user, image=image, equipment_id=equipment_id)
    elapsed = time.time() - t0
    rid = audit.log_request(out, user, question, elapsed, prompt=prompt["version"], model=model, judge=judge)
    return {"out": out, "question": question, "elapsed": elapsed, "request_id": rid, "prompt": prompt["version"],
            "model": model, "calls": calls}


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


def draft_for(result: dict):
    """The ticket a person is asked to approve, or None (needs an answered request about a known equipment)."""
    out, final = result["out"], result["out"]["final"]
    eq = out.get("equipment_id")
    if final.status != "answered" or not eq:
        return None
    obs = out.get("observations") or {}
    try:
        draft = build_ticket_draft(eq, question=result["question"], alarm_code=obs.get("alarm_code"),
                                   citations=final.citations, ticket_ids=[t.get("ticket_id") for t in out.get("tickets") or []])
    except Exception:  # invalid equipment id
        return None
    return draft if proposal_is_safe(draft, eq) else None


def content_sha(draft) -> str:
    return hashlib.sha256("\x00".join((draft.equipment_id, draft.title, draft.description)).encode()).hexdigest()


def approve_ticket(draft, shown_sha: str, user: dict, audit, request_id: str, create=None) -> dict:
    """Called only from the Approve click. `shown_sha` is the hash of what the person was shown: any difference refuses."""
    create = create or approve_and_create_ticket
    if content_sha(draft) != shown_sha:
        raise ValueError("ticket content changed after it was shown")
    audit.log_event("ticket_approved", user, request_id=request_id, sha=shown_sha[:16])
    try:
        res = create(equipment_id=draft.equipment_id, title=draft.title, description=draft.description,
                     user_id=user["id"], groups=user["groups"])
    except Exception as e:
        audit.log_event("ticket_failed", user, request_id=request_id, error=type(e).__name__)
        raise
    audit.log_event("ticket_created", user, request_id=request_id, ticket_id=res.get("ticket_id"),
                    duplicate=bool(res.get("duplicate")))
    return res


def demo_photo(name: str) -> bytes | None:
    path = DEMO_PHOTOS.get(name)
    return Path(path).read_bytes() if path and Path(path).exists() else None
