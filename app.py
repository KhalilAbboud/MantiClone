"""MaintiDoc: login, one question (+ photo), a sourced answer, a ticket only after a human click.
Run (repo root): $env:PYTHONPATH="src"; uv run streamlit run app.py"""
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from MantiClone.agent.app_support import (DEMO_PHOTOS, Job, approve_ticket, content_sha, demo_photo, draft_for,
                                          fetch_element, run_request)
from MantiClone.agent.audit import AuditLog
from MantiClone.agent.login import LoginError, UserStore
from MantiClone.agent.runtime import ConfigError
from MantiClone.agent.timing import totals
from MantiClone.ingest.load import connect

load_dotenv()
st.set_page_config(page_title="MaintiDoc", page_icon="🛠️")
ss, audit = st.session_state, AuditLog()
# Everything written by the model or read from a document is shown with st.text: Streamlit never renders it as markdown or HTML.
STATUS = {"answered": ("success", "Réponse sourcée"), "partial": ("warning", "Réponse partielle : informations manquantes"), "needs_clarification": ("warning", "Clarification nécessaire"),
          "escalate": ("error", "Escalade : arrêt du diagnostic automatisé"),
          "insufficient_evidence": ("info", "Sources insuffisantes"), "refused": ("error", "Accès refusé"),
          "failed": ("error", "Échec technique (pas une absence de sources)")}

if "user" not in ss:  # the groups come from the user store, never from a widget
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
if job is not None:  # finished: keep the result, forget the thread
    ss.job, ss.result = None, job.result
    ss.error = type(job.error).__name__ if job.error else None
    ss.error_detail = str(job.error) if isinstance(job.error, ConfigError) else None  # only our own setup messages
    if job.error:
        audit.log_event("run_failed", user, error=ss.error)

with st.form("ask"):
    question = st.text_area("Question ou symptôme", height=100)
    equipment = st.text_input("Équipement", value="", help="Modèle ou identifiant si connu (ex. G620, SAN-LAB-2000).")
    upload = st.file_uploader("Photo du panneau (facultatif)", type=["png", "jpg", "jpeg"])
    demo = st.selectbox("ou photo de démonstration", list(DEMO_PHOTOS))
    go = st.form_submit_button("Lancer")
if go and question.strip():
    image = upload.getvalue() if upload else demo_photo(demo)
    for key in ("result", "error", "error_detail", "draft", "draft_sha", "ticket"):
        ss.pop(key, None)
    ss.job = Job(lambda: run_request(question.strip(), user, audit, image=image,
                                     equipment_id=equipment.strip() or None, backend=backend))
    st.rerun()

if ss.get("error"):
    st.error(f"Configuration : {ss.error_detail}" if ss.get("error_detail") else f"Erreur : {ss.error}")
res = ss.get("result")
if res:
    out, final = res["out"], res["out"]["final"]
    kind, label = STATUS.get(final.status, ("info", final.status))
    getattr(st, kind)(label)
    st.text(final.answer)
    if final.clarification_question:
        st.text(f"Question : {final.clarification_question}")
    for text in [*(f"Incertitude : {u}" for u in final.uncertainties), *(f"⚠ {n}" for n in out.get("guard_notes", [])),
                 *(f"⚠ {n}" for n in out.get("judge_notes", []))]:
        st.text(text)
    if out.get("mcp_error"):
        st.text(f"⚠ Historique des tickets indisponible : {out['mcp_error']}")
    if out.get("tickets"):
        with st.expander(f"Historique des tickets ({len(out['tickets'])})"):
            st.text("\n".join(f"[{t.get('status', '')}] {t.get('ticket_id')} : {t.get('title')}" for t in out["tickets"]))
    if final.citations:
        st.subheader("Sources")
        with connect() as conn:
            for c in final.citations:
                el = fetch_element(conn, user["groups"], c.document_id, c.element_id)  # the ACL applies on open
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

    draft = draft_for(res)
    if ss.get("ticket"):
        st.success(f"Ticket créé : {ss.ticket.get('ticket_id')} ({ss.ticket.get('status')})")
    elif draft and "draft" not in ss:
        if st.button("Préparer un ticket"):
            ss.draft, ss.draft_sha = draft, content_sha(draft)  # what is shown below is what gets approved
            st.rerun()
    elif draft:
        d = ss.draft
        st.subheader("Ticket à approuver")
        st.text(f"Équipement : {d.equipment_id}\nTitre : {d.title}\n\n{d.description}")
        approve, cancel = st.columns(2)
        if approve.button("Approuver et créer", type="primary"):
            try:
                ss.ticket = approve_ticket(d, ss.draft_sha, user, audit, res["request_id"])
            except Exception as e:
                st.error(f"Création impossible : {type(e).__name__}")
            else:
                ss.pop("draft"), ss.pop("draft_sha")
                st.rerun()
        if cancel.button("Annuler"):
            ss.pop("draft"), ss.pop("draft_sha")
            st.rerun()
