"""Install the opt-in semantic LangGraph path without replacing local project files."""
from __future__ import annotations

import argparse
import ast
import os
from pathlib import Path
import sys

# Every replacement has an exact single-match anchor; no writes on mismatch.
PATCHES = {}
def change(path, old, new):
    PATCHES.setdefault(path, []).append((old, new))

A = 'src/MantiClone/agent/'
change(A+'state.py', '    document_route: str  # diagnostic reason for the selection\n', '''    document_route: str  # diagnostic reason for the selection
    semantic_status: str
    semantic_intent: str
    semantic_reason: str
    semantic_terms: list[str]
    semantic_attempted: bool
    semantic_elapsed_s: float
    semantic_input_count: int | None
    semantic_output_count: int | None
''')
change(A+'graph.py', 'from .state import AgentState\n', '''from .state import AgentState
from .multiagent_policy import (add_semantic_query, next_after_semantic, route_update, semantic_text_request)
''')
change(A+'graph.py', '    cloud_vision: bool = False  # model-derived text is a hint, never a scope or asset identifier\n', '''    cloud_vision: bool = False  # model-derived text is a hint, never a scope or asset identifier
    semantic_classifier: Callable[..., object] | None = None  # opt-in text-only classifier
''')
change(A+'graph.py', '''        update["triage"] = led_clarification(state["question"], obs, route, has_image=bool(state.get("image")), english=english(state))
        return update

    def escalate(state: AgentState):''', '''        if deps.semantic_classifier is not None:
            if semantic_text_request(state):
                # The semantic node uses the current ACL catalog and the existing LED
                # guard. The hard stop and explicit conflicts above always win.
                update.update(document_ids=list(route.document_ids), document_route=route.reason)
                return update
            update.update(semantic_status="not_applicable", semantic_reason="photo_or_observations")
        update["triage"] = led_clarification(state["question"], obs, route, has_image=bool(state.get("image")), english=english(state))
        return update

    def semantic_route(state: AgentState):
        return route_update(state, deps.semantic_classifier, clock=deps.clock,
                            budget_error=out_of_budget(state), english=english(state))

    def escalate(state: AgentState):''')
change(A+'graph.py', '''        results, notes, report = [], visual_notes, []
        for part in queries:''', '''        queries = add_semantic_query(queries, state, safe_text=safe_review_text)
        results, notes, report = [], visual_notes, []
        for part in queries:''')
change(A+'graph.py', '''        if not state["user"].get("groups"):
            return "refuse"
        return "analyze_image" if state.get("image") else "gate"

    def after_gate(state: AgentState):
        return {"escalate": "escalate", "clarify": "clarify"}.get((state["triage"] or {}).get("kind"), "retrieve")''', '''        if not state["user"].get("groups") or (deps.semantic_classifier is not None and not state["user"].get("id")):
            return "refuse"
        return "analyze_image" if state.get("image") else "gate"

    def after_gate(state: AgentState):
        stop = {"escalate": "escalate", "clarify": "clarify"}.get((state["triage"] or {}).get("kind"))
        if stop:
            return stop
        if deps.semantic_classifier is not None and semantic_text_request(state):
            return "semantic_route"
        return "retrieve"''')
change(A+'graph.py', '''    if deps.fetch_tickets is not None:
        nodes.append(("enrich_mcp", enrich_mcp))''', '''    if deps.semantic_classifier is not None:
        nodes.append(("semantic_route", semantic_route))
    if deps.fetch_tickets is not None:
        nodes.append(("enrich_mcp", enrich_mcp))''')
change(A+'graph.py', '    g.add_conditional_edges("gate", after_gate)\n', '''    g.add_conditional_edges("gate", after_gate)
    if deps.semantic_classifier is not None:
        g.add_conditional_edges("semantic_route", next_after_semantic)
''')
change(A+'runtime.py', '''                photo_clip: bool | None = None, groq_vision: bool | None = None):''', '''                photo_clip: bool | None = None, groq_vision: bool | None = None,
                semantic_classifier=None):''')
change(A+'runtime.py', '''    client, model = make_client(backend=backend)
    prompt = load_prompt(f"answer_{os.environ.get('ANSWER_PROMPT', ANSWER_PROMPT_DEFAULT)}")''', '''    if semantic_classifier is not None and (backend != "groq" or not judge):
        raise ConfigError("Le profil multiagent exige Groq et la verification des reponses.")
    client, model = make_client(backend=backend)
    prompt = load_prompt("answer_v4" if semantic_classifier is not None else
                         f"answer_{os.environ.get('ANSWER_PROMPT', ANSWER_PROMPT_DEFAULT)}")''')
change(A+'runtime.py', '''    judge_version = os.environ.get("JUDGE_PROMPT", "v3" if v4 and backend == "groq" else "v2")''', '''    judge_version = "v3" if semantic_classifier is not None else os.environ.get("JUDGE_PROMPT", "v3" if v4 and backend == "groq" else "v2")''')
change(A+'runtime.py', '''    if adaptive_retrieval is None:
        adaptive_retrieval = prompt.get("version") == "v4"''', '''    if semantic_classifier is not None:
        if not v4 or claim_judge is None:
            raise ConfigError("Le profil multiagent exige answer_v4 et le juge de revendications v3.")
        deps.semantic_classifier = semantic_classifier
    if adaptive_retrieval is None:
        adaptive_retrieval = prompt.get("version") == "v4"''')
change(A+'app_support.py', '''    # Preserve the local laptop path; verify Groq answers by default.
    if judge is None:
        judge = backend == "groq"''', '''    # Preserve the local laptop path; verify Groq answers by default.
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
        judge = backend == "groq"''')
change(A+'app_support.py', '''        graph, prompt, model = build_agent(conn, timeout_s, judge=judge, backend=backend)
        with collect() as calls:''', '''        if multiagent:
            graph, prompt, model = build_agent(conn, timeout_s, judge=True, backend="groq",
                semantic_classifier=lambda question, user, **scope: classify_indexed(conn, question, user, **scope))
        else:
            graph, prompt, model = build_agent(conn, timeout_s, judge=judge, backend=backend)
        with collect() as calls:''')
change(A+'app_support.py', '''    rid = audit.log_request(out, user, question, elapsed, prompt=prompt["version"], model=model, judge=judge)''', '''    meta = {}
    if multiagent:
        from .multiagent_policy import audit_metadata
        meta = audit_metadata(out)
    rid = audit.log_request(out, user, question, elapsed, prompt=prompt["version"], model=model, judge=judge, **meta)''')
change(A+'app_support.py', '''    out, final = result["out"], result["out"]["final"]
    docs = set(out.get("document_ids") or ()) | {c.document_id for c in final.citations}
    if final.status != "answered" or not final.citations or len(docs) != 1:''', '''    out, final = result["out"], result["out"]["final"]
    from .multiagent_policy import semantic_ticket_intent
    semantic = semantic_ticket_intent(out)
    if semantic is not None:
        from .ticket_draft import ticket_declined
        if not semantic or ticket_declined(result.get("question", "")):
            return None
    docs = set(out.get("document_ids") or ()) | {c.document_id for c in final.citations}
    if final.status != "answered" or not final.citations or len(docs) != 1:''')
change(A+'ticket_draft.py', '''def ticket_intent(question: str) -> str | None:''', '''def ticket_declined(question: str) -> bool:
    """Retain the existing explicit refusal guard even with a semantic intent."""
    text = _fold(safe_ticket_text(question))
    return not text or bool(_NO_TICKET.search(text))


def ticket_intent(question: str) -> str | None:''')
change('telegram_tickets.py', '''            from MantiClone.agent.ticket_draft import ticket_intent
            # Intent comes from the actual operator input, not model prose or OCR.
            if result.get("question") != question or not ticket_intent(question):
                return None''', '''            from MantiClone.agent.ticket_draft import ticket_intent
            from MantiClone.agent.multiagent_policy import semantic_ticket_intent
            semantic = semantic_ticket_intent(result["out"])
            # The semantic hint is derived from the operator request only, never
            # the answer or OCR. Explicit refusal and all approval checks remain.
            if result.get("question") != question:
                return None
            if semantic is None:
                if not ticket_intent(question):
                    return None
            else:
                from MantiClone.agent.ticket_draft import ticket_declined
                if not semantic or ticket_declined(question):
                    return None''')
change('telegram_tickets.py', '''                    "ticket_context": context,
                    "document_ids": tuple(out.get("document_ids") or ()),''', '''                    "ticket_context": context,
                    **{k: out[k] for k in ("semantic_status", "semantic_intent") if k in out},
                    "document_ids": tuple(out.get("document_ids") or ()),''')
change('telegram_bot.py', '''    "ollama": "Ollama", "groq": "Groq", "cloudflare": "Cloudflare",''', '''    "ollama": "Ollama", "groq": "Groq", "cloudflare": "Cloudflare", "multiagent": "Multi-agent (CF + Groq)",''')
change('telegram_bot.py', '''    "ollama": (), "groq": ("GROQ_API_KEY",),''', '''    "ollama": (), "groq": ("GROQ_API_KEY",),
    "multiagent": ("GROQ_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"),''')
change('telegram_bot.py', '''    for name in BACKEND_NAMES:
        if name not in allowed or not all(env.get(key, "").strip() for key in BACKEND_KEYS[name]):''', '''    for name in BACKEND_NAMES:
        if name == "multiagent" and env.get("MAINTIDOC_MULTIAGENT") != "1":
            continue
        if name not in allowed or not all(env.get(key, "").strip() for key in BACKEND_KEYS[name]):''')
change('telegram_bot.py', '''        if name in ("ollama", "groq"):
            runners[name] = base_runner''', '''        if name in ("ollama", "groq", "multiagent"):
            runners[name] = base_runner''')
change('telegram_bot.py', '''CLOUD_NOTICE = ("Les backends cloud envoient les questions et extraits autorisés au fournisseur sélectionné, "''', '''CLOUD_NOTICE = ("Le mode multi-agent utilise Cloudflare pour le routage texte et Groq pour la réponse et la vérification. "
                "Les backends cloud envoient les questions et extraits autorisés au fournisseur sélectionné, "''')
change('app.py', '''["ollama", "groq"] + (["cloudflare"] if run_cloudflare_request else [])''', '''["ollama", "groq"] + (["multiagent"] if os.environ.get("MAINTIDOC_MULTIAGENT") == "1" and run_cloudflare_request else []) + (["cloudflare"] if run_cloudflare_request else [])''')
change('app.py', '''format_func=lambda doc: "Automatique (Brocade par défaut)" if doc == "__auto__" else manuals.get(doc, str(doc)),''', '''format_func=lambda doc: ("Automatique (routage sémantique)" if backend == "multiagent" else "Automatique (Brocade par défaut)") if doc == "__auto__" else manuals.get(doc, str(doc)),''')
change('app.py', '''        if backend == "groq" and os.environ.get("MAINTIDOC_GROQ_VISION") == "1":''', '''        if backend == "multiagent":
            st.caption("Multi-agent : question et indices du catalogue envoyés à Cloudflare ; réponse et vérification via Groq. Photos : pipeline image Groq existant, sans classificateur texte.")
        if backend in ("groq", "multiagent") and os.environ.get("MAINTIDOC_GROQ_VISION") == "1":''')
change('app.py', '''        out, final = res["out"], res["out"]["final"]
        kind, label = STATUS.get(final.status, ("info", "Statut inconnu"))''', '''        out, final = res["out"], res["out"]["final"]
        if out.get("semantic_status"):
            st.caption(f"Agent 1 (Cloudflare) : {out['semantic_status']} / {out.get('semantic_intent', '—')} · "
                       f"{', '.join(out.get('document_ids') or []) or '—'} · {out.get('semantic_elapsed_s', 0.0):.2f} s")
        kind, label = STATUS.get(final.status, ("info", "Statut inconnu"))''')

change('tests/test_step9c_telegram_backends.py', '''    assert list(runners) == list(tg.BACKEND_NAMES)
    assert runners["ollama"] is runners["groq"] is base''', '''    assert list(runners) == [name for name in tg.BACKEND_NAMES if name != "multiagent"]
    assert runners["ollama"] is runners["groq"] is base''')


def transform(path, text):
    for old, new in PATCHES[path]:
        if text.count(new) == 1:
            continue
        if text.count(old) != 1:
            raise ValueError(f"{path}: expected one anchor: {old[:100]!r}")
        text = text.replace(old, new, 1)
    ast.parse(text, filename=path)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)
    root = Path(__file__).resolve().parent
    backup = root / 'data' / 'step10b_backup'
    router = root / 'providers/semantic_router.py'
    if not router.is_file() or 'VERSION = "10a-v2"' not in router.read_text(encoding='utf-8'):
        print('Install the Step 10A clarification fix first.', file=sys.stderr)
        return 2
    try:
        plan = {}
        for rel in PATCHES:
            p = root / rel
            raw = p.read_bytes()
            old = raw.decode('utf-8').replace('\r\n', '\n')
            new = transform(rel, old)
            if old != new:
                if b'\r\n' in raw:
                    new = new.replace('\n', '\r\n')
                plan[rel] = (raw, new.encode('utf-8'))
            print(f'Verified: {rel}')
        for rel in ('src/MantiClone/agent/multiagent_policy.py', 'tests/test_step10b_policy.py', 'tests/test_step10b_graph.py'):
            ast.parse((root / rel).read_text(encoding='utf-8'), filename=rel)
        if args.dry_run or not plan:
            print(f'{len(plan)} files need changes. No existing files changed.')
            return 0
        if backup.exists():
            raise ValueError('Backup already exists; inspect prior installation before retrying.')
        for rel, (raw, _) in plan.items():
            p = backup / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        written = []
        try:
            for rel, (_, new) in plan.items():
                p = root / rel
                tmp = p.with_name(p.name + '.step10b.tmp')
                tmp.write_bytes(new)
                os.replace(tmp, p)
                written.append(rel)
        except BaseException:
            for rel in written:
                (root / rel).write_bytes(plan[rel][0])
            raise
        print(f'Installed {len(plan)} file changes. Backup: data/step10b_backup/')
        return 0
    except (OSError, ValueError, SyntaxError, UnicodeError) as exc:
        print(f'Installation refused: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
