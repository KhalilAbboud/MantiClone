"""MaintiDoc: authenticated documentary chat and an explicit ticket workspace.
Run (repo root): $env:PYTHONPATH="src"; uv run streamlit run app.py
"""
import os
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from MantiClone.agent.app_support import (DEMO_PHOTOS, Job, approve_review, bind_ticket_asset, demo_photo, draft_for,
                                          fetch_element, manual_catalog, may_create_ticket, may_read_tickets,
                                          review_ticket, run_request, ticket_catalog, ticket_document)
from MantiClone.agent.audit import AuditLog
from MantiClone.agent.login import LoginError, UserStore
from MantiClone.agent.runtime import ConfigError
try:
    from providers.cloudflare_backend import CloudflareConfigError, run_request as run_cloudflare_request
except ModuleNotFoundError as exc:
    if exc.name not in ("providers", "providers.cloudflare_backend"):
        raise
    # Older Docker images may contain only app.py and src/. Do not break existing backends.
    CloudflareConfigError = ConfigError
    run_cloudflare_request = None
try:
    from nvidia_provider.backend import NvidiaConfigError, run_request as run_nvidia_request
except ModuleNotFoundError as exc:
    if exc.name not in ("nvidia_provider", "nvidia_provider.backend"):
        raise
    NvidiaConfigError = ConfigError
    run_nvidia_request = None
try:
    from gemini_provider.backend import GeminiConfigError, run_request as run_gemini_request
except ModuleNotFoundError as exc:
    if exc.name not in ("gemini_provider", "gemini_provider.backend"):
        raise
    GeminiConfigError = ConfigError
    run_gemini_request = None
try:
    from gemma_provider.backend import GemmaConfigError, run_request as run_gemma_request
except ModuleNotFoundError as exc:
    if exc.name not in ("gemma_provider", "gemma_provider.backend"):
        raise
    GemmaConfigError = ConfigError
    run_gemma_request = None
try:
    from zai_provider.backend import ZaiConfigError, run_request as run_zai_request
except ModuleNotFoundError as exc:
    if exc.name not in ("zai_provider", "zai_provider.backend"):
        raise
    ZaiConfigError = ConfigError
    run_zai_request = None
try:
    from openrouter_provider.backend import OpenRouterConfigError, run_request as run_openrouter_request
except ModuleNotFoundError as exc:
    if exc.name not in ("openrouter_provider", "openrouter_provider.backend"):
        raise
    OpenRouterConfigError = ConfigError
    run_openrouter_request = None
from MantiClone.agent.safe_markdown import render_answer
from MantiClone.agent.timing import totals
from MantiClone.retrieval.scope import PRIMARY
from MantiClone.ingest.load import connect
from pydantic import ValidationError

load_dotenv()
st.set_page_config(page_title="MaintiDoc", page_icon="🛠️", layout="wide")
ss, audit = st.session_state, AuditLog()
STATUS = {"answered": ("success", "Réponse sourcée"), "partial": ("warning", "Réponse partielle : informations manquantes"),
          "needs_clarification": ("warning", "Clarification nécessaire"),
          "escalate": ("error", "Escalade : arrêt du diagnostic automatisé"),
          "insufficient_evidence": ("info", "Sources insuffisantes"), "refused": ("error", "Accès refusé"),
          "failed": ("error", "Échec technique (pas une absence de sources)")}


def clear_ticket_state():
    for key in ("draft", "draft_sha", "ticket", "ticket_edit", "ticket_review", "ticket_title",
                "ticket_description", "ticket_create_uncertain", "ticket_asset_id", "ticket_asset_input"):
        ss.pop(key, None)


if "user" not in ss:  # groups come from the user store, never from a widget
    st.title("🛠️ MaintiDoc")
    with st.form("login"):
        name, password = st.text_input("Identifiant"), st.text_input("Mot de passe", type="password")
        if st.form_submit_button("Connexion"):
            try:
                ss.user = UserStore().authenticate(name, password)
            except LoginError as e:
                audit.log_event("login_failed", {"id": name, "groups": []}, reason=e.kind)
                st.error(str(e))
            else:
                audit.log_event("login_ok", ss.user)
                st.rerun()
    st.stop()

user = ss.user
with st.sidebar:
    st.text(f"Connecté : {user['id']}\nGroupes : {', '.join(user['groups'])}")
    if st.button("Déconnexion"):
        ss.clear()
        st.rerun()
    st.divider()
    backend = st.selectbox("🔧 Backend modèle", ["ollama", "groq"] + (["multiagent"] if os.environ.get("MAINTIDOC_MULTIAGENT") == "1" and run_cloudflare_request else []) + (["cloudflare"] if run_cloudflare_request else []) + (["nvidia"] if run_nvidia_request else []) + (["gemini"] if run_gemini_request else []) + (["gemma"] if run_gemma_request else []) + (["zai"] if run_zai_request else []) + (["openrouter"] if run_openrouter_request else []), index=0,
                           help="Groq, Cloudflare, NVIDIA, Google, Z.ai et OpenRouter utilisent leurs propres identifiants dans .env.")

st.title("🛠️ MaintiDoc")
job = ss.get("job")
if job is not None and not job.done:
    st.info(f"Analyse en cours… {int(time.time() - job.started)} s (plusieurs minutes sur CPU).")
    time.sleep(3)
    st.rerun()
if job is not None:
    ss.job, ss.result = None, job.result
    ss.error = type(job.error).__name__ if job.error else None
    ss.error_detail = str(job.error) if isinstance(job.error, (ConfigError, CloudflareConfigError, NvidiaConfigError, GeminiConfigError, GemmaConfigError, ZaiConfigError, OpenRouterConfigError)) else None
    if job.error:
        audit.log_event("run_failed", user, error=ss.error)

san_demo_enabled = os.environ.get("MAINTIDOC_SAN_QLORA_DEMO") == "1"
# Optional local demo only: MLflow has no per-user MaintiDoc authentication.
mlflow_demo_enabled = (os.environ.get("MAINTIDOC_MLFLOW_UI") == "1"
                       and st.get_option("server.address") in ("127.0.0.1", "localhost")
                       and "maintenance" in user.get("groups", []))
tabs = st.tabs(["Chat", "Tickets"] + (["Fine-tuning"] if san_demo_enabled else [])
               + (["MLflow"] if mlflow_demo_enabled else []))
chat_tab, tickets_tab = tabs[:2]

with chat_tab:
    try:
        manuals = manual_catalog(user)
        catalog_ok = True
    except Exception:
        manuals, catalog_ok = {}, False
        st.error("Catalogue des manuels indisponible. Réessayez après rétablissement de la connexion.")
    with st.form("ask"):
        manual_choice = st.selectbox("Manuel PDF", ["__auto__", *manuals], key="manual_choice",
                                     format_func=lambda doc: ("Automatique (routage sémantique)" if backend == "multiagent" else "Automatique (Brocade par défaut)") if doc == "__auto__" else manuals.get(doc, str(doc)),
                                     help="Choisissez un manuel pour limiter la recherche, ou Automatique pour le routage et les comparaisons.",
                                     disabled=not catalog_ok)
        manual_id = None if manual_choice == "__auto__" else manual_choice
        question = st.text_area("Question ou symptôme", height=100)
        if backend == "multiagent":
            st.caption("Multi-agent : question et indices du catalogue envoyés à Cloudflare ; réponse et vérification via Groq. Photos : pipeline image Groq existant, sans classificateur texte.")
        if backend in ("groq", "multiagent") and os.environ.get("MAINTIDOC_GROQ_VISION") == "1":
            st.caption("Vision Groq activée : les photos soumises sont envoyées à Groq pour analyse. Ne joignez pas de données confidentielles.")
        if backend == "cloudflare":
            st.caption("Cloudflare : questions et sources autorisees envoyees a Workers AI. N'envoyez pas de donnees confidentielles.")
            if os.environ.get("MAINTIDOC_CLOUDFLARE_VISION") == "1":
                st.caption("Vision Cloudflare activee : les photos soumises peuvent etre envoyees a Cloudflare.")
        if backend == "nvidia":
            st.caption("NVIDIA : questions et extraits autorises envoyes au service NIM de prototypage. N'envoyez pas de donnees confidentielles ou personnelles.")
            if os.environ.get("MAINTIDOC_NVIDIA_VISION") == "1":
                st.caption("Vision NVIDIA activee : les photos soumises peuvent etre envoyees a NVIDIA.")
        if backend == "gemini":
            st.caption("Gemini : questions et sources autorisees envoyees a Google. Utilisez seulement des manuels publics et des donnees synthetiques; le niveau gratuit peut utiliser le contenu pour ameliorer ses produits.")
            if os.environ.get("MAINTIDOC_GEMINI_VISION") == "1":
                st.caption("Vision Gemini activee : les photos soumises peuvent etre envoyees a Google.")
        if backend == "gemma":
            st.caption("Gemma / Flash Lite : questions et sources autorisees envoyees a Google. Manuels publics et donnees synthetiques uniquement; vision locale seulement.")
        if backend == "zai":
            st.caption("Z.ai : questions et extraits autorises envoyes a Z.ai. Manuels publics et donnees synthetiques uniquement.")
            if os.environ.get("MAINTIDOC_ZAI_VISION") == "1":
                st.caption("Vision Z.ai activee : les photos soumises peuvent etre envoyees a Z.ai.")
        if backend == "openrouter":
            st.caption("OpenRouter : questions et extraits autorises transmis au fournisseur du modele selectionne. Manuels publics et donnees synthetiques uniquement.")
            if os.environ.get("MAINTIDOC_OPENROUTER_VISION") == "1":
                st.caption("Vision OpenRouter activee : les photos soumises peuvent etre envoyees au fournisseur selectionne.")
        upload = st.file_uploader("Photo du panneau (facultatif)", type=["png", "jpg", "jpeg"])
        demo = st.selectbox("ou photo de démonstration (SAN)", list(DEMO_PHOTOS))
        go = st.form_submit_button("Lancer", disabled=not catalog_ok)
    if go and catalog_ok and question.strip() and (manual_id is None or manual_id in manuals):
        image = upload.getvalue() if upload else demo_photo(demo)
        clear_ticket_state()
        for key in ("result", "error", "error_detail"):
            ss.pop(key, None)
        runner = {"cloudflare": run_cloudflare_request, "nvidia": run_nvidia_request, "gemini": run_gemini_request, "gemma": run_gemma_request, "zai": run_zai_request, "openrouter": run_openrouter_request}.get(backend, run_request)
        ss.job = Job(lambda: runner(question.strip(), user, audit, image=image,
                                         equipment_id=None, backend=backend, manual_id=manual_id))
        st.rerun()

    res = ss.get("result")
    if ss.get("error"):
        st.error(f"Configuration : {ss.error_detail}" if ss.get("error_detail") else f"Erreur : {ss.error}")
    if res:
        out, final = res["out"], res["out"]["final"]
        if out.get("semantic_status"):
            st.caption(f"Agent 1 (Cloudflare) : {out['semantic_status']} / {out.get('semantic_intent', '—')} · "
                       f"{', '.join(out.get('document_ids') or []) or '—'} · {out.get('semantic_elapsed_s', 0.0):.2f} s")
        kind, label = STATUS.get(final.status, ("info", "Statut inconnu"))
        getattr(st, kind)(label)
        # Only a conservative subset of answer Markdown is rendered. Everything
        # else, including all retrieved data and ticket content, stays plain text.
        render_answer(st, final.answer)
        if final.clarification_question:
            st.text(f"Question : {final.clarification_question}")
        for text in [*(f"Incertitude : {u}" for u in final.uncertainties), *(f"⚠ {n}" for n in out.get("guard_notes", [])),
                     *(f"⚠ {n}" for n in out.get("judge_notes", []))]:
            st.text(text)
        if out.get("document_ids"):
            st.text("Manuel(s) : " + ", ".join(out["document_ids"]))
        if out.get("mcp_error"):
            st.text(f"⚠ Historique des tickets indisponible : {out['mcp_error']}")
        if out.get("tickets"):
            with st.expander(f"Historique des tickets ({len(out['tickets'])})"):
                st.text("\n".join(f"[{t.get('status', '')}] {t.get('ticket_id')} : {t.get('title')}" for t in out["tickets"]))
        if final.citations:
            st.subheader("Sources")
            with connect() as conn:
                for c in final.citations:
                    el = fetch_element(conn, user["groups"], c.document_id, c.element_id)
                    with st.expander(f"{c.element_id} · {c.document_id} p.{c.page}"):
                        if not el:
                            st.text("Accès refusé ou élément introuvable.")
                            continue
                        st.text(el["text"])
                        if el["description"]:
                            st.caption("Description générée par le modèle de vision, non vérifiée :")
                            st.text(el["description"])
                        if el["image_path"] and Path(el["image_path"]).exists():
                            st.image(el["image_path"])
        st.caption(f"{' > '.join(out.get('trace', []))} · {out.get('llm_calls', 0)} appel(s) modèle · "
                   f"{res['elapsed']:.0f} s · prompt {res['prompt']} · {res['model']}"
                   + (f"\n\n{totals(res['calls'])}" if res.get("calls") else ""))
        if ss.get("ticket"):
            st.success("Ticket créé")
            st.text(str(ss.ticket.get("ticket_id", "")))
        elif ticket_document(res, user):
            st.caption("Pour préparer un ticket à partir de cette réponse, ouvrez l'onglet Tickets.")

with tickets_tab:
    st.subheader("Tickets enregistrés")
    if not may_read_tickets(user):
        st.info("La consultation des tickets est réservée au groupe maintenance.")
    else:
        st.button("Actualiser les tickets", key="refresh_tickets")
        try:
            records = ticket_catalog(user)
        except Exception:
            st.error("Historique des tickets indisponible. Réessayez avec Actualiser les tickets.")
        else:
            if records:
                st.caption(f"{len(records)} ticket(s) enregistré(s) dans la base de données")
                st.dataframe([{"Ticket": t["ticket_id"], "Équipement": t["equipment_id"],
                               "Statut": t["status"], "Date": t["opened_on"], "Titre": t["title"]}
                              for t in records], hide_index=True, use_container_width=True)
                by_id = {t["ticket_id"]: t for t in records}
                selected = st.selectbox("Détails du ticket", ["__choose__", *by_id], key="selected_ticket",
                                        format_func=lambda tid: "Choisir un ticket" if tid == "__choose__" else str(tid))
                if selected in by_id:
                    t = by_id[selected]
                    st.text(f"{t['ticket_id']} · {t['equipment_id']} · {t['status']}\n{t['title']}\n\n{t['description']}")
            else:
                st.info("Aucun ticket enregistré.")
    st.divider()
    st.subheader("Nouveau ticket de maintenance")
    doc = ticket_document(res, user)
    ticket_res = res
    if res and ss.get("ticket_asset_id"):
        ticket_res = bind_ticket_asset(res, user, ss.ticket_asset_id)
    base = draft_for(ticket_res, user) if ticket_res else None
    if not may_create_ticket(user):
        st.info("La création de tickets est réservée au groupe maintenance.")
    elif not doc:
        st.info("Une réponse sourcée complète sur un seul manuel est nécessaire. Revenez à Chat.")
    elif ss.get("ticket"):
        st.success("Ticket créé")
        st.text(f"{ss.ticket.get('ticket_id')} ({ss.ticket.get('status')})")
    elif ss.get("ticket_create_uncertain"):
        # A timeout could follow a successful write. Never auto-retry or mint a
        # new approval from the same request; check history before a new request.
        st.warning("Création non confirmée. Actualisez la liste des tickets avant de préparer un nouveau ticket.")
        st.text(ss.ticket_create_uncertain)
    elif not base:
        # Assign an asset only in the ticket workspace, not for documentary chat.
        # Never replace an asset already identified by the original request.
        if ss.get("ticket_asset_id") or res["out"].get("equipment_id") is not None:
            st.warning("L'actif ne correspond pas à la réponse. Vérifiez la demande source.")
            if st.button("Annuler"):
                clear_ticket_state()
                st.rerun()
        else:
            example = "BROCADE-G620-01" if doc == PRIMARY else "SAN-LAB-2000"
            candidate = st.text_input("Identifiant de l'actif", key="ticket_asset_input", max_chars=40,
                                      placeholder=example, help="Identifiez l'appareil concerné par le ticket, pas le modèle du manuel.")
            bound = bind_ticket_asset(res, user, candidate)
            if candidate.strip() and not bound:
                st.warning("Identifiant invalide ou incompatible avec le manuel ou la demande.")
            if st.button("Préparer un ticket", disabled=bound is None):
                draft = draft_for(bound, user)
                ss.ticket_asset_id = draft.equipment_id
                ss.ticket_edit = True
                ss.ticket_title, ss.ticket_description = draft.title, draft.description
                st.rerun()
    elif (review := ss.get("ticket_review")) is not None:
        st.subheader("Contenu exact à approuver")
        st.text(f"Équipement : {review.equipment_id}\nTitre : {review.title}\n\n{review.description}")
        approve, edit, cancel = st.columns(3)
        if approve.button("Approuver et créer", type="primary"):
            # Consume the snapshot before I/O. A rerun cannot repeat the click.
            ss.pop("ticket_review", None)
            ss.pop("ticket_edit", None)
            ss.ticket_create_uncertain = "Confirmation MCP en attente."
            try:
                ss.ticket = approve_review(review, ticket_res, user, audit)
            except Exception as e:
                ss.ticket_create_uncertain = f"Création impossible : {type(e).__name__}"
            else:
                ss.pop("ticket_create_uncertain", None)
            st.rerun()
        if edit.button("Modifier"):
            ss.pop("ticket_review", None)
            ss.ticket_edit = True
            ss.ticket_title, ss.ticket_description = review.title, review.description
            st.rerun()
        if cancel.button("Annuler"):
            clear_ticket_state()
            st.rerun()
    elif ss.get("ticket_edit"):
        with st.expander("Demande source"):
            st.text(res["question"])
            st.text(res["out"]["final"].answer)
        ss.setdefault("ticket_title", base.title)
        ss.setdefault("ticket_description", base.description)
        st.text(f"Équipement : {base.equipment_id}")
        st.caption("Vérifiez et complétez le brouillon. La modification ne crée aucun ticket.")
        # Widgets are inside a form: the review takes exactly the submitted values.
        with st.form("edit_ticket"):
            title = st.text_input("Titre", key="ticket_title", max_chars=120)
            description = st.text_area("Description", key="ticket_description", max_chars=2000, height=220)
            review_click = st.form_submit_button("Vérifier le brouillon")
        if review_click:
            try:
                ss.ticket_review = review_ticket(ticket_res, user, title, description)
            except (ValueError, ValidationError):
                st.error("Brouillon invalide : vérifiez le titre et la description.")
            else:
                st.rerun()
        if st.button("Annuler"):
            clear_ticket_state()
            st.rerun()
    elif st.button("Préparer un ticket"):
        ss.ticket_edit = True
        ss.ticket_title, ss.ticket_description = base.title, base.description
        st.rerun()


if san_demo_enabled:
    with tabs[2]:
        try:
            from experiments.san_qlora.playground import render as render_finetuning
        except ModuleNotFoundError:
            st.info("Laboratoire fine-tuning non installé.")
        else:
            render_finetuning(user, connect)


if mlflow_demo_enabled:
    with tabs[-1]:
        try:
            from eval.mlflow_ui import render as render_mlflow
        except ModuleNotFoundError:
            st.info("Module MLflow local non installé.")
        else:
            render_mlflow(user, st.get_option("server.address"))
