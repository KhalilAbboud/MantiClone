"""MaintiDoc: authenticated documentary chat and an explicit ticket workspace.
Run (repo root): $env:PYTHONPATH="src"; uv run streamlit run app.py
"""
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from MantiClone.agent.app_support import (DEMO_PHOTOS, Job, approve_review, demo_photo, draft_for,
                                          fetch_element, may_create_ticket, review_ticket, run_request)
from MantiClone.agent.audit import AuditLog
from MantiClone.agent.login import LoginError, UserStore
from MantiClone.agent.runtime import ConfigError
from MantiClone.agent.safe_markdown import render_answer
from MantiClone.agent.timing import totals
from MantiClone.equipment import BROCADE_EXAMPLE
from MantiClone.ingest.load import connect
from pydantic import ValidationError

load_dotenv()
st.set_page_config(page_title="MaintiDoc", page_icon="🛠️")
ss, audit = st.session_state, AuditLog()
STATUS = {"answered": ("success", "Réponse sourcée"), "partial": ("warning", "Réponse partielle : informations manquantes"),
          "needs_clarification": ("warning", "Clarification nécessaire"),
          "escalate": ("error", "Escalade : arrêt du diagnostic automatisé"),
          "insufficient_evidence": ("info", "Sources insuffisantes"), "refused": ("error", "Accès refusé"),
          "failed": ("error", "Échec technique (pas une absence de sources)")}


def clear_ticket_state():
    for key in ("draft", "draft_sha", "ticket", "ticket_edit", "ticket_review", "ticket_title",
                "ticket_description", "ticket_create_uncertain"):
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
    backend = st.selectbox("🔧 Backend modèle", ["ollama", "groq"], index=0,
                           help="groq utilise GROQ_API_KEY depuis .env")

st.title("🛠️ MaintiDoc")
job = ss.get("job")
if job is not None and not job.done:
    st.info(f"Analyse en cours… {int(time.time() - job.started)} s (plusieurs minutes sur CPU).")
    time.sleep(3)
    st.rerun()
if job is not None:
    ss.job, ss.result = None, job.result
    ss.error = type(job.error).__name__ if job.error else None
    ss.error_detail = str(job.error) if isinstance(job.error, ConfigError) else None
    if job.error:
        audit.log_event("run_failed", user, error=ss.error)

# A horizontal selector keeps the two workflows separate. st.radio has reliable
# keyboard navigation and Streamlit AppTest support, including older releases.
mode = st.radio("Espace", ["Chat", "Ticket"], horizontal=True, key="workspace_mode")
if mode == "Chat":
    with st.form("ask"):
        question = st.text_area("Question ou symptôme", height=100)
        equipment = st.text_input("Équipement", value="", help=f"Identifiant de l'actif (ex. {BROCADE_EXAMPLE}, SAN-LAB-2000). Un modèle seul (G620) ne désigne pas un actif.")
        upload = st.file_uploader("Photo du panneau (facultatif)", type=["png", "jpg", "jpeg"])
        demo = st.selectbox("ou photo de démonstration (SAN)", list(DEMO_PHOTOS))
        go = st.form_submit_button("Lancer")
    if go and question.strip():
        image = upload.getvalue() if upload else demo_photo(demo)
        clear_ticket_state()
        for key in ("result", "error", "error_detail"):
            ss.pop(key, None)
        ss.job = Job(lambda: run_request(question.strip(), user, audit, image=image,
                                         equipment_id=equipment.strip() or None, backend=backend))
        st.rerun()

if ss.get("error"):
    st.error(f"Configuration : {ss.error_detail}" if ss.get("error_detail") else f"Erreur : {ss.error}")
res = ss.get("result")

if mode == "Chat" and res:
    out, final = res["out"], res["out"]["final"]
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
    elif draft_for(res, user):
        st.caption("Pour préparer un ticket à partir de cette réponse, ouvrez l'espace Ticket.")

if mode == "Ticket":
    st.subheader("Ticket de maintenance")
    if not may_create_ticket(user):
        st.info("La création de tickets est réservée au groupe maintenance.")
    elif not res or not (base := draft_for(res, user)):
        st.info("Une réponse sourcée complète sur un actif identifié est nécessaire. Revenez à Chat et indiquez son identifiant.")
    elif ss.get("ticket"):
        st.success("Ticket créé")
        st.text(f"{ss.ticket.get('ticket_id')} ({ss.ticket.get('status')})")
    elif ss.get("ticket_create_uncertain"):
        # A timeout could follow a successful write. Never auto-retry or mint a
        # new approval from the same request; check history before a new request.
        st.warning("Création non confirmée. Vérifiez l'historique MCP avant de préparer un nouveau ticket.")
        st.text(ss.ticket_create_uncertain)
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
                ss.ticket = approve_review(review, res, user, audit)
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
                ss.ticket_review = review_ticket(res, user, title, description)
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
