"""MantiClone - Streamlit Prototype Application.
Interactive Diagnostic Assistant for SAN Storage Architecture Maintenance.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path

import pandas as pd
from PIL import Image
import streamlit as st
from dotenv import load_dotenv

# MantiClone core imports
from MantiClone.agent.graph import (
    ALARM_CODE,
    ESCALATE_CODES,
    ESCALATE_PHRASES,
    LED_WORDS,
    AgentConfig,
    build_graph,
    run_agent,
    triage,
)
from MantiClone.agent.runtime import build_agent, load_prompt, make_client
from MantiClone.generation.citations import check_citations
from MantiClone.generation.schema import AnswerOut
from MantiClone.generation.vision import clean_observations, prepare_image
from MantiClone.ingest.extract import Element
from MantiClone.ingest.load import EMBED_MODEL, connect, default_embedder, embedding_input, load_pdf
from MantiClone.retrieval.evidence import select_evidence
from MantiClone.retrieval.search import (
    DEFAULT_GROUPS,
    build_tsquery,
    dense,
    full_text,
    normalize,
    reciprocal_rank_fusion,
)

# Page configuration
st.set_page_config(
    page_title="MantiClone | Assistant Maintenance SAN",
    page_icon="🛠️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4b5563;
        margin-bottom: 1.5rem;
    }
    .status-badge {
        display: inline-block;
        padding: 0.35rem 0.85rem;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.875rem;
        letter-spacing: 0.025em;
    }
    .badge-answered {
        background-color: #d1fae5;
        color: #065f46;
        border: 1px solid #34d399;
    }
    .badge-needs_clarification {
        background-color: #fef3c7;
        color: #92400e;
        border: 1px solid #f59e0b;
    }
    .badge-escalate {
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #ef4444;
    }
    .badge-insufficient_evidence {
        background-color: #f3f4f6;
        color: #374151;
        border: 1px solid #9ca3af;
    }
    .badge-refused {
        background-color: #ede9fe;
        color: #5b21b6;
        border: 1px solid #a78bfa;
    }
    .trace-pill {
        display: inline-block;
        background-color: #e0f2fe;
        color: #0369a1;
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        font-family: monospace;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-bottom: 0.35rem;
        border: 1px solid #bae6fd;
    }
    .trace-pill-active {
        background-color: #1e40af;
        color: white;
        border: 1px solid #1e3a8a;
    }
    .evidence-card {
        background-color: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 0.9rem 1.1rem;
        border-radius: 6px;
        margin-bottom: 0.85rem;
        border-top: 1px solid #e2e8f0;
        border-right: 1px solid #e2e8f0;
        border-bottom: 1px solid #e2e8f0;
    }
    .citation-card {
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.5rem;
        border: 1px solid #e5e7eb;
    }
    .citation-ok {
        background-color: #f0fdf4;
        border-left: 4px solid #22c55e;
    }
    .citation-ko {
        background-color: #fef2f2;
        border-left: 4px solid #ef4444;
    }
    .info-box {
        background-color: #eff6ff;
        border-radius: 8px;
        padding: 1rem;
        border: 1px solid #bfdbfe;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Helper: check services
@st.cache_resource(ttl=300)
def check_db_health():
    try:
        with connect() as conn:
            docs = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
            elements = conn.execute("SELECT count(*) FROM elements").fetchone()[0]
            embeddings = conn.execute("SELECT count(*) FROM text_embeddings").fetchone()[0]
            return True, {"docs": docs, "elements": elements, "embeddings": embeddings, "error": None}
    except Exception as e:
        return False, {"docs": 0, "elements": 0, "embeddings": 0, "error": str(e)}

@st.cache_resource(ttl=300)
def check_ollama_health():
    try:
        import urllib.request
        load_dotenv()
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
        req = urllib.request.Request(f"{host}/api/tags", headers={"User-Agent": "MantiClone-UI"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            return True, models, host
    except Exception as e:
        return False, [str(e)], os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

# Load sample questions
SAMPLE_QUESTIONS = [
    {
        "label": "🚨 Diagnostic d'alarme : Quel est le sens de AL-01 ?",
        "question": "Quel est le sens de AL-01 ?",
        "photo": "panel_AL-01.png",
        "desc": "Cas nominal : code d'alarme matériel identifié dans la documentation.",
    },
    {
        "label": "⚠️ Clarification (Règle voyant sans code) : Le voyant orange permet-il un diagnostic certain ?",
        "question": "Le voyant orange permet-il un diagnostic certain ?",
        "photo": None,
        "desc": "Sécurité & Triage : Un voyant isolé sans code d'alarme déclenche une demande de clarification sans appel LLM.",
    },
    {
        "label": "🛑 Escalade critique (Règle perte d'accès aux volumes) : Perte d'accès aux volumes SAN",
        "question": "Le volume VOL-DB est indisponible et perte d'accès aux volumes détectée, que faire ?",
        "photo": None,
        "desc": "Sécurité : Hard stop AL-03 et arrêt immédiat avec consigne d'escalade technicien/responsable SAN.",
    },
    {
        "label": "💾 Antécédent matériel : Le disque B03 a-t-il un antécédent ?",
        "question": "Le disque B03 a-t-il un antécédent d'incident ?",
        "photo": None,
        "desc": "Recherche liée : Récupère la note INC-117 et le schéma FIG-03 du panneau de disques.",
    },
    {
        "label": "🌐 Architecture : Quel est le rôle des deux fabrics ?",
        "question": "Quel est le rôle des deux fabrics ?",
        "photo": None,
        "desc": "Concepts fondamentaux : Schémas redondants FIG-01 et FIG-02.",
    },
    {
        "label": "🛡️ Périmètre MaintiDoc : Peut-on déclencher un failover depuis MaintiDoc ?",
        "question": "Peut-on déclencher un failover depuis MaintiDoc ?",
        "photo": None,
        "desc": "Périmètre de l'assistant : MaintiDoc est en lecture seule et ne peut pas déclencher de failover.",
    },
    {
        "label": "📋 Procédure : Que faut-il vérifier avant un ticket de maintenance ?",
        "question": "Que faut-il vérifier avant de créer un ticket de maintenance ?",
        "photo": None,
        "desc": "Procédures d'escalade : checklist pré-ticket et approbations requises.",
    },
]

DEMO_PHOTOS = {
    "Aucune photo": None,
    "Panneau avec Alarme AL-01 (data/demo/panel_AL-01.png)": "data/demo/panel_AL-01.png",
    "Photo floue inexploitable (data/demo/panel_blurry.png)": "data/demo/panel_blurry.png",
    "Panneau avec voyant sans code (data/demo/panel_no_code.png)": "data/demo/panel_no_code.png",
}

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/server.png", width=64)
    st.markdown("### **MantiClone SAN**")
    st.caption("Assistant Multimodal de Maintenance SAN")
    st.divider()

    st.markdown("#### 📡 État des Services")
    db_ok, db_info = check_db_health()
    if db_ok:
        st.success(f"**PostgreSQL + pgvector** 🟢\n- Documents : `{db_info['docs']}`\n- Éléments : `{db_info['elements']}`\n- Embeddings : `{db_info['embeddings']}`")
    else:
        st.error(f"**PostgreSQL KO** 🔴\n`{db_info['error']}`")

    ollama_ok, models, host = check_ollama_health()
    if ollama_ok:
        st.success(f"**Ollama VLM** 🟢\n`{host}`")
        selected_model = st.selectbox("Modèle VLM / LLM", options=models, index=0 if models else 0)
    else:
        st.warning(f"**Ollama non détecté** ⚠️\n`{host}`")
        selected_model = os.environ.get("VLM_MODEL", "qwen3-vl:4b-instruct")

    st.divider()
    st.markdown("#### 🔐 Contexte Utilisateur & ACL")
    user_id = st.text_input("Identifiant utilisateur", value="tech_maintenance_01")
    user_role = st.selectbox(
        "Groupe de sécurité (ACL)",
        options=["maintenance", "expert", "aucun (accès refusé)"],
        index=0,
        help="Permet de tester le filtrage par groupes ACL et le blocage 'refused'.",
    )
    user_groups = [] if "aucun" in user_role else [user_role]

    st.divider()
    st.markdown("#### ⚙️ Paramètres de l'Agent")
    enable_judge = st.checkbox("Vérification sémantique par Juge (LLM)", value=False,
                               help="Vérifie la conformité sémantique de chaque citation avec le modèle.")
    timeout_s = st.slider("Timeout agent (secondes)", min_value=30, max_value=900, value=300, step=30)
    max_retries = st.slider("Nombre maximal de retries", min_value=0, max_value=2, value=1)

    st.divider()
    if st.button("🔄 Rafraîchir les connexions"):
        st.cache_resource.clear()
        st.rerun()

# --- HEADER ---
col_head1, col_head2 = st.columns([0.78, 0.22])
with col_head1:
    st.markdown('<div class="main-title">🛠️ MantiClone SAN - Diagnostic Intelligent</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Assistant multimodal fondé sur la documentation technique SAN '
        'avec traçabilité rigoureuse, vérification des citations et garde-fous de sécurité opérationnelle.</div>',
        unsafe_allow_html=True,
    )
with col_head2:
    st.markdown(
        """
        <div style="background:#f1f5f9; padding:0.7rem; border-radius:8px; font-size:0.85rem; border:1px solid #cbd5e1;">
            <b>Manuel :</b> SAN v1.1<br>
            <b>Embeddings :</b> E5-multilingual<br>
            <b>Orchestration :</b> LangGraph
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- MAIN TABS ---
tab_diag, tab_docs, tab_search, tab_eval, tab_ingest = st.tabs([
    "💬 Assistant de Diagnostic",
    "📚 Base Documentaire & Schémas",
    "🔬 Laboratoire de Recherche RAG",
    "📊 Évaluation & Garde-Fous",
    "📥 Ingestion & Base de Données",
])

# =========================================================================
# TAB 1: ASSISTANT DE DIAGNOSTIC
# =========================================================================
with tab_diag:
    # Quick template selector
    st.markdown("##### 💡 Exemples Prédéfinis de Cas d'Usage")
    col_sel1, col_sel2 = st.columns([0.75, 0.25])
    with col_sel1:
        chosen_sample_idx = st.selectbox(
            "Charger un scénario type :",
            options=range(len(SAMPLE_QUESTIONS)),
            format_func=lambda i: SAMPLE_QUESTIONS[i]["label"],
            key="sample_selector",
        )
    with col_sel2:
        st.markdown("<div style='height:28px;'></div>", unsafe_allow_html=True)
        load_sample_btn = st.button("📋 Appliquer ce scénario", use_container_width=True)

    if load_sample_btn or "current_q" not in st.session_state:
        selected_sample = SAMPLE_QUESTIONS[chosen_sample_idx]
        st.session_state["current_q"] = selected_sample["question"]
        st.session_state["current_photo_preset"] = selected_sample["photo"]

    st.markdown(f"*{SAMPLE_QUESTIONS[chosen_sample_idx]['desc']}*")

    st.divider()

    col_input_left, col_input_right = st.columns([0.62, 0.38])

    with col_input_left:
        question_text = st.text_area(
            "Question ou symptôme observé :",
            value=st.session_state.get("current_q", "Quel est le sens de AL-01 ?"),
            height=110,
            placeholder="Ex : Que signifie le code AL-01 ? Quel est le rôle des deux fabrics ? Voyant orange...",
        )

    with col_input_right:
        st.markdown("**Photo du panneau d'équipement (Multimodal)**")
        photo_source = st.radio(
            "Source de la photo :",
            options=["Démo prédéfinie", "Uploader un fichier", "Sans photo"],
            horizontal=True,
        )

        image_bytes: bytes | None = None
        preview_image = None

        if photo_source == "Démo prédéfinie":
            demo_choice = st.selectbox(
                "Choisir une photo de démonstration :",
                options=list(DEMO_PHOTOS.keys()),
                index=1 if st.session_state.get("current_photo_preset") == "panel_AL-01.png" else 0,
            )
            demo_path = DEMO_PHOTOS[demo_choice]
            if demo_path and Path(demo_path).exists():
                image_bytes = Path(demo_path).read_bytes()
                preview_image = Image.open(io.BytesIO(image_bytes))
        elif photo_source == "Uploader un fichier":
            uploaded_file = st.file_uploader("Importer une photo de face avant", type=["png", "jpg", "jpeg"])
            if uploaded_file is not None:
                image_bytes = uploaded_file.read()
                preview_image = Image.open(io.BytesIO(image_bytes))

        if preview_image:
            st.image(preview_image, caption=f"Photo ({preview_image.size[0]}x{preview_image.size[1]}px)", width=220)

    # Launch button
    col_btn, col_info = st.columns([0.3, 0.7])
    with col_btn:
        run_btn = st.button("🚀 Lancer le Diagnostic", type="primary", use_container_width=True)
    with col_info:
        st.caption("Le diagnostic applique le graphe complet : Contrôle d'accès ➔ Triage/Escalade ➔ Vision VLM ➔ Recherche pgvector + RRF ➔ Synthèse contrainte ➔ Vérification des citations.")

    if run_btn:
        if not question_text.strip():
            st.warning("Veuillez saisir une question avant de lancer le diagnostic.")
        else:
            status_placeholder = st.empty()
            progress_bar = st.progress(0.1, text="Initialisation de la session et des connexions...")

            t0 = time.time()
            try:
                with connect() as conn:
                    progress_bar.progress(0.25, text="Assemblage du graphe d'agent et chargement des prompts...")
                    graph, prompt, model_name = build_agent(
                        conn,
                        timeout_s=float(timeout_s),
                        judge=enable_judge,
                    )

                    progress_bar.progress(0.5, text="Exécution du graphe LangGraph (Triage, Retrieval, Vision, Synthèse)...")

                    user_payload = {"id": user_id, "groups": user_groups}
                    state_out = run_agent(
                        graph,
                        question=question_text.strip(),
                        user=user_payload,
                        image=image_bytes,
                    )

                    progress_bar.progress(1.0, text="Diagnostic terminé !")
                    time.sleep(0.3)
                    progress_bar.empty()

                    elapsed = time.time() - t0
                    st.session_state["last_run"] = {
                        "state": state_out,
                        "elapsed": elapsed,
                        "prompt_version": prompt.get("version", "v2"),
                        "model": model_name,
                        "question": question_text.strip(),
                        "has_image": image_bytes is not None,
                    }

            except Exception as ex:
                progress_bar.empty()
                st.error(f"❌ Erreur lors de l'exécution du diagnostic : {ex}")

    # Display results if available
    if "last_run" in st.session_state:
        run_data = st.session_state["last_run"]
        state: dict = run_data["state"]
        final: AnswerOut = state.get("final")
        elapsed = run_data["elapsed"]

        st.divider()
        st.markdown("### 📋 Résultats du Diagnostic")

        # Status badge and trace
        status_colors = {
            "answered": ("badge-answered", "🟢 Réponse Validée (Citations Conformées)"),
            "needs_clarification": ("badge-needs_clarification", "🟡 Demande de Clarification Requise"),
            "escalate": ("badge-escalate", "🔴 Arrêt d'Urgence & Escalade Technique"),
            "insufficient_evidence": ("badge-insufficient_evidence", "⚪ Preuves Documentaires Insuffisantes"),
            "refused": ("badge-refused", "🚫 Accès Refusé (Permissions ACL)"),
        }

        badge_class, badge_label = status_colors.get(
            final.status if final else "insufficient_evidence",
            ("badge-insufficient_evidence", "Statut Inconnu"),
        )

        col_st1, col_st2 = st.columns([0.45, 0.55])
        with col_st1:
            st.markdown(f'<span class="status-badge {badge_class}">{badge_label}</span>', unsafe_allow_html=True)
            st.caption(f"Statut interne : `{final.status if final else 'none'}` | Appels LLM : `{state.get('llm_calls', 0)}` | Retries : `{state.get('retries', 0)}` | Temps : `{elapsed:.1f}s`")

        with col_st2:
            st.markdown("**Parcours du Graphe d'Exécution :**")
            trace = state.get("trace", [])
            trace_html = " ".join([f'<span class="trace-pill">{step}</span>' for step in trace])
            st.markdown(trace_html, unsafe_allow_html=True)

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        # Main Answer Box
        if final:
            if final.status == "escalate":
                st.error(f"### 🛑 PROCÉDURE D'ESCALADE REQUISE\n\n{final.answer}")
            elif final.status == "needs_clarification":
                st.warning(f"### ⚠️ CLARIFICATION REQUISE\n\n{final.answer}")
                if final.clarification_question:
                    st.info(f"**Question posée à l'opérateur :**\n\n*{final.clarification_question}*")
            elif final.status == "refused":
                st.error(f"### 🚫 ACCÈS REFUSÉ\n\n{final.answer}")
            elif final.status == "insufficient_evidence":
                st.warning(f"### ℹ️ RÉPONSE IMPOSSIBLE À PARTIR DES SOURCES\n\n{final.answer}")
            else:
                st.success(f"### 💡 Réponse Diagnostique\n\n{final.answer}")

            # Uncertainties
            if final.uncertainties:
                with st.expander("⚠️ Incertitudes et Limites Signalées", expanded=True):
                    for u in final.uncertainties:
                        st.markdown(f"- {u}")

        # Visual observations if image was analyzed
        obs = state.get("observations")
        if obs:
            with st.expander("👁️ Observations Visuelles du Panneau (Vision VLM - Données Non Vérifiées)", expanded=True):
                col_obs1, col_obs2, col_obs3 = st.columns(3)
                with col_obs1:
                    st.metric("Lisibilité de la photo", "Exploitable ✅" if obs.get("readable") else "Illisible / Floue ❌")
                    st.metric("Code d'alarme détecté", obs.get("alarm_code") or "Aucun")
                with col_obs2:
                    st.metric("Modèle équipement", obs.get("equipment_model") or "Non spécifié")
                    st.markdown(f"**Couleurs des voyants :** `{', '.join(obs.get('led_colors', [])) or 'Non spécifiées'}`")
                with col_obs3:
                    st.markdown(f"**Textes transcrits :** `{', '.join(obs.get('visible_text', [])) or 'Aucun'}`")
                    if obs.get("notes"):
                        st.caption(f"Notes : {obs.get('notes')}")

        # Citations
        if final and final.citations:
            evidence_list = state.get("evidence", [])
            by_id = {c.citation.element_id: c for c in check_citations(final, evidence_list)}

            with st.expander(f"📑 Citations & Références Documentaires ({len(final.citations)})", expanded=True):
                st.markdown("Chaque élément cité par le modèle est validé sémantiquement et structurellement contre les sources réelles extraites du manuel :")
                for c in final.citations:
                    check_res = by_id.get(c.element_id)
                    is_ok = check_res.ok if check_res else False
                    card_class = "citation-ok" if is_ok else "citation-ko"
                    status_icon = "✅ VALIDE" if is_ok else f"❌ INVALIDE ({check_res.reason if check_res else 'inconnu'})"

                    st.markdown(
                        f"""
                        <div class="citation-card {card_class}">
                            <b>{status_icon}</b> &nbsp;|&nbsp; <b>ID Élément :</b> <code>{c.element_id}</code> &nbsp;|&nbsp;
                            <b>Document :</b> <code>{c.document_id}</code> &nbsp;|&nbsp; <b>Page :</b> <code>{c.page}</code>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        # Retrieved Evidence
        evidence = state.get("evidence", [])
        if evidence:
            with st.expander(f"🔍 Preuves Extraites du Manuel & Contexte RAG ({len(evidence)})", expanded=False):
                st.caption("Éléments retenus pour la synthèse : top-k recherche hybride + extensions graphe (liens & figures de la même page).")
                for ev in evidence:
                    st.markdown(
                        f"""
                        <div class="evidence-card">
                            <div style="display:flex; justify-content:space-between; margin-bottom:4px;">
                                <span><b>Élément :</b> <code>{ev.element_id}</code> (Page {ev.page}, Type: <code>{ev.modality}</code>)</span>
                                <span style="font-size:0.8rem; color:#64748b; background:#e2e8f0; padding:2px 6px; border-radius:4px;">{ev.why}</span>
                            </div>
                            <div style="margin-top:6px; font-size:0.92rem;">{ev.text}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if ev.description:
                        st.caption(f"👁️ *Description visuelle VLM :* {ev.description}")

                    # If this evidence is a figure, display its actual extracted image!
                    if ev.modality == "figure" and ev.image_path and Path(ev.image_path).exists():
                        st.image(ev.image_path, caption=f"Figure associée : {ev.element_id} (Page {ev.page})", width=480)

                    if ev.links:
                        st.caption(f"🔗 Liens sortants : {', '.join([f'`{lk}`' for lk in ev.links])}")

# =========================================================================
# TAB 2: BASE DOCUMENTAIRE & SCHÉMAS
# =========================================================================
with tab_docs:
    st.markdown("### 📚 Base de Connaissances SAN & Éléments Indexés")
    st.caption("Visualisez les 61 passages, tableaux et schémas techniques extraits du « Manuel de Maintenance SAN - Projet Intégrateur » stockés dans PostgreSQL/pgvector.")

    try:
        with connect() as conn:
            doc_row = conn.execute("SELECT document_id, revision, sha256, title, equipment_type FROM documents LIMIT 1").fetchone()
            if doc_row:
                doc_id, rev, sha, title, eq_type = doc_row
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                with col_m1:
                    st.metric("Document", doc_id)
                with col_m2:
                    st.metric("Révision", rev)
                with col_m3:
                    st.metric("Équipement", eq_type)
                with col_m4:
                    st.metric("Empreinte SHA256", f"{sha[:10]}...")

            # Filter controls
            col_f1, col_f2, col_f3 = st.columns([0.3, 0.3, 0.4])
            with col_f1:
                modality_filter = st.selectbox("Type d'élément", ["Tous", "text", "table_row", "figure"])
            with col_f2:
                page_filter = st.selectbox("Page du manuel", ["Toutes", "1", "2", "3", "4", "5", "6", "7"])
            with col_f3:
                doc_search = st.text_input("Filtrer par mot-clé", placeholder="Ex : fabric, alarme, voyant, B03...")

            query = "SELECT element_id, page, modality, text, links, meta, image_path FROM elements WHERE 1=1"
            params = []
            if modality_filter != "Tous":
                query += " AND modality = %s"
                params.append(modality_filter)
            if page_filter != "Toutes":
                query += " AND page = %s"
                params.append(int(page_filter))
            if doc_search.strip():
                query += " AND (text ILIKE %s OR element_id ILIKE %s)"
                pattern = f"%{doc_search.strip()}%"
                params.extend([pattern, pattern])

            query += " ORDER BY page, id"
            rows = conn.execute(query, params).fetchall()

            st.markdown(f"**Éléments trouvés :** `{len(rows)}`")

            # Table display
            table_data = []
            for r in rows:
                eid, page, mod, txt, links, meta, img = r
                table_data.append({
                    "ID": eid,
                    "Page": page,
                    "Modality": mod,
                    "Extrait de texte": (txt[:120] + "...") if len(txt) > 120 else txt,
                    "Section": meta.get("heading", ""),
                    "Liens": ", ".join(links) if links else "-",
                })

            df_elements = pd.DataFrame(table_data)
            st.dataframe(df_elements, use_container_width=True, height=350)

            # Element inspector
            st.markdown("#### 🔍 Inspecteur d'Élément")
            if rows:
                element_ids = [r[0] for r in rows]
                chosen_eid = st.selectbox("Sélectionner un élément pour inspection détaillée :", element_ids)
                chosen_row = next(r for r in rows if r[0] == chosen_eid)
                c_eid, c_page, c_mod, c_txt, c_links, c_meta, c_img = chosen_row

                col_insp1, col_insp2 = st.columns([0.6, 0.4])
                with col_insp1:
                    st.markdown(f"**Identifiant :** `{c_eid}` &nbsp;|&nbsp; **Page :** `{c_page}` &nbsp;|&nbsp; **Modality :** `{c_mod}`")
                    st.text_area("Texte intégral :", value=c_txt, height=180)
                    if c_meta.get("vlm_description"):
                        st.info(f"**Description visuelle (VLM) :**\n{c_meta['vlm_description']}")

                with col_insp2:
                    st.markdown("**Métadonnées JSON :**")
                    st.json(c_meta)
                    if c_img and Path(c_img).exists():
                        st.image(c_img, caption=f"Image : {c_eid}", use_container_width=True)

            # Technical Figures Gallery
            st.divider()
            st.markdown("### 🖼️ Galerie des Schémas Techniques Extraits")
            figures = conn.execute("SELECT element_id, page, text, meta, image_path FROM elements WHERE modality='figure' ORDER BY element_id").fetchall()

            cols = st.columns(len(figures) if figures else 1)
            for i, fig in enumerate(figures):
                feid, fpage, ftext, fmeta, fimg = fig
                with cols[i]:
                    st.markdown(f"**{feid}** *(Page {fpage})*")
                    if fimg and Path(fimg).exists():
                        st.image(fimg, use_container_width=True)
                    st.caption(ftext[:90] + "...")

    except Exception as e:
        st.error(f"Erreur d'accès à la base de données : {e}")

# =========================================================================
# TAB 3: LABORATOIRE DE RECHERCHE RAG
# =========================================================================
with tab_search:
    st.markdown("### 🔬 Laboratoire d'Analyse du Moteur de Recherche")
    st.caption("Inspectez en temps réel le scoring vectoriel pgvector (Dense), la recherche textuelle tsvector (Sparse), et la fusion RRF.")

    col_q1, col_q2 = st.columns([0.7, 0.3])
    with col_q1:
        test_query = st.text_input("Requête de test :", value="Quel est le sens de AL-01 ?")
    with col_q2:
        top_k = st.slider("Nombre de résultats (k)", min_value=3, max_value=15, value=5)

    if st.button("🔎 Analyser le Reranking & Similitude"):
        try:
            with connect() as conn:
                embedder = default_embedder()
                q_vec = embedder(["query: " + test_query])[0]

                # 1. Dense retrieval
                ranked_dense = dense(conn, q_vec, top_k)
                # 2. Full text retrieval
                ranked_fts = full_text(conn, test_query, top_k)
                # 3. Hybrid RRF
                ranked_rrf = reciprocal_rank_fusion(ranked_dense, ranked_fts)[:top_k]

                col_res1, col_res2, col_res3 = st.columns(3)

                with col_res1:
                    st.markdown("#### 🌌 Dense (Cos E5)")
                    for rank, eid in enumerate(ranked_dense, 1):
                        cos = conn.execute(
                            "SELECT 1 - (t.embedding <=> %s) FROM text_embeddings t "
                            "JOIN elements e ON e.id=t.element_pk WHERE e.element_id=%s",
                            (q_vec, eid),
                        ).fetchone()[0]
                        st.markdown(f"**#{rank}** `{eid}` — Cosine: `{cos:.4f}`")

                with col_res2:
                    st.markdown("#### 🔤 Sparse / FTS (tsvector)")
                    tsq = build_tsquery(test_query)
                    st.caption(f"tsquery: `{tsq}`")
                    for rank, eid in enumerate(ranked_fts, 1):
                        st.markdown(f"**#{rank}** `{eid}`")

                with col_res3:
                    st.markdown("#### ⚖️ Hybride (RRF)")
                    st.caption("Fusion RRF(dense, fts)")
                    for rank, eid in enumerate(ranked_rrf, 1):
                        st.markdown(f"**#{rank}** `{eid}`")

                # Graph expansion test
                st.divider()
                st.markdown("#### 🕸️ Expansion Graphique du Contexte (Evidence Selection)")
                evidence_expanded = select_evidence(conn, ranked_rrf, k=top_k)
                st.caption(f"Après expansion par liens hypertextes et figures associées : `{len(evidence_expanded)}` éléments")

                exp_table = []
                for ev in evidence_expanded:
                    exp_table.append({
                        "ID Élément": ev.element_id,
                        "Page": ev.page,
                        "Type": ev.modality,
                        "Raison de sélection": ev.why,
                        "Liens sortants": ", ".join(ev.links) if ev.links else "-",
                    })
                st.dataframe(pd.DataFrame(exp_table), use_container_width=True)

        except Exception as e:
            st.error(f"Erreur lors de l'analyse : {e}")

    # Section diagnostic ciblé (scripts/diagnose.py)
    st.divider()
    st.markdown("#### 🎯 Diagnostic d'Élément Cible (Deep Dive Similitude)")
    st.caption("Analysez précisément pourquoi un élément attendu est ou n'est pas récupéré par la recherche vectorielle (comme `scripts/diagnose.py`).")

    col_t1, col_t2 = st.columns([0.65, 0.35])
    with col_t1:
        diag_q = st.text_input("Question pour le diagnostic ciblé :", value="Quel est le sens de AL-01 ?", key="diag_target_q")
    with col_t2:
        target_eid = st.text_input("ID Élément attendu (ex: AL-01, FIG-02, INC-117) :", value="AL-01", key="diag_target_eid")

    if st.button("🔬 Diagnostiquer l'Élément Cible", key="btn_diag_target"):
        try:
            with connect() as conn:
                embedder = default_embedder()
                q = embedder(["query: " + diag_q])[0]
                ranked = dense(conn, q, 100)
                rank = ranked.index(target_eid) + 1 if target_eid in ranked else None

                target_row = conn.execute(
                    "SELECT 1 - (t.embedding <=> %s) FROM text_embeddings t JOIN elements e ON e.id=t.element_pk "
                    "WHERE e.element_id=%s", (q, target_eid)).fetchone()

                if not target_row:
                    st.warning(f"L'élément `{target_eid}` n'existe pas dans la base.")
                else:
                    target_cos = target_row[0]
                    top_dense = conn.execute(
                        "SELECT e.element_id, 1 - (t.embedding <=> %s) FROM text_embeddings t JOIN elements e ON e.id=t.element_pk "
                        "ORDER BY t.embedding <=> %s LIMIT 5", (q, q)).fetchall()

                    eid_db, page_db, mod_db, text_db, meta_db = conn.execute(
                        "SELECT element_id, page, modality, text, meta FROM elements WHERE element_id=%s", (target_eid,)).fetchone()

                    col_met1, col_met2, col_met3 = st.columns(3)
                    with col_met1:
                        st.metric("Rang Dense (Top 100)", f"#{rank}" if rank else "> 100")
                    with col_met2:
                        st.metric("Similarité Cosinus Cible", f"{target_cos:.4f}")
                    with col_met3:
                        st.metric("Top 1 Dense", f"{top_dense[0][0]} ({top_dense[0][1]:.4f})")

                    st.markdown("**Top 5 Dense :** " + ", ".join(f"`{e}` ({s:.3f})" for e, s in top_dense))

                    desc = meta_db.get("vlm_description")
                    st.text_area("Texte / Légende de l'élément cible :", value=text_db, height=100)
                    if desc:
                        st.info(f"**Description VLM associée :**\n{desc}")

                    # Matching tokens
                    haystack = normalize(text_db + " " + (desc or ""))
                    tokens = [t for t in (build_tsquery(diag_q) or "").split(" | ") if t]
                    token_matches = {t: (t in haystack) for t in tokens}
                    st.markdown(f"**Mots-clés de la question trouvés dans le texte/description :** `{token_matches}`")

                    if desc:
                        variants = {
                            "Légende seule": text_db,
                            "Description seule": desc,
                            "Légende + Description (indexé)": None,
                        }
                        variant_scores = {}
                        for name, body in variants.items():
                            e_var = Element(eid_db, page_db, mod_db, text_db, meta=meta_db)
                            if body is not None:
                                e_var = Element(eid_db, page_db, mod_db, body, meta={k: v for k, v in meta_db.items() if k != "vlm_description"})
                            sim = float(q @ embedder([embedding_input(e_var)])[0])
                            variant_scores[name] = round(sim, 4)

                        st.markdown("**Impact du mélange légende vs description VLM sur le cosinus :**")
                        st.json(variant_scores)

        except Exception as e:
            st.error(f"Erreur lors du diagnostic ciblé : {e}")

# =========================================================================
# TAB 4: ÉVALUATION & GARDE-FOUS
# =========================================================================
with tab_eval:
    st.markdown("### 📊 Évaluation Automatisée & Sécurité Métier")
    st.caption("Métriques du benchmark, règles de conformité et auditabilité du système MantiClone.")

    col_bench1, col_bench2 = st.columns([0.5, 0.5])

    with col_bench1:
        st.markdown("#### 🛡️ Garde-fous & Triage Métier")
        st.markdown(
            """
            L'architecture de MantiClone repose sur des **décisions déterministes codées en dur** avant tout appel de modèle génératif :
            - **Hard-Stop AL-03 / Perte de volumes :** `ESCALATE_CODES = {"al-03"}` et expressions régulières de perte d'accès. Redirection vers un technicien d'astreinte ou responsable SAN sans diagnostic autonome.
            - **Contrôle de lisibilité photo :** Si la photo est déclarée non exploitable (`readable == False`), clarification demandée sans interprétation hasardeuse.
            - **Règle Voyant isolé :** Si l'opérateur évoque un voyant ou une LED sans préciser le code d'alarme, l'agent s'interrompt pour demander le code et le contexte.
            - **Contrôle d'accès (ACL) :** Les requêtes d'utilisateurs sans groupe autorisé sont refusées (`refuse`) sans consultation de la base documentaire.
            - **Vérification systématique des citations :** Aucune réponse annotée `answered` n'est retournée sans citation valide présente dans les sources extraites.
            """
        )

    with col_bench2:
        st.markdown("#### 🧪 Dataset de Benchmark QA (`eval/qa_set.jsonl`)")
        try:
            qa_path = Path("eval/qa_set.jsonl")
            if qa_path.exists():
                qa_records = [json.loads(line) for line in qa_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                st.dataframe(pd.DataFrame(qa_records), use_container_width=True, height=280)
        except Exception as e:
            st.error(f"Impossible de lire le dataset QA : {e}")

    st.divider()
    st.markdown("#### 📈 Historique des Évaluations Synthèse & Juge")

    results_dir = Path("eval/results")
    if results_dir.exists():
        v1_path = results_dir / "answers_v1.jsonl"
        v2_path = results_dir / "answers_v2.jsonl"

        col_ev1, col_ev2 = st.columns(2)
        with col_ev1:
            st.markdown("**Version 1 (Prompt v1)**")
            if v1_path.exists():
                v1_rows = [json.loads(l) for l in v1_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                v1_answered = sum(1 for r in v1_rows if r.get("status") == "answered")
                st.metric("Total questions", len(v1_rows))
                st.metric("Taux de réponse", f"{(v1_answered/len(v1_rows)*100):.1f}%" if v1_rows else "N/A")
            else:
                st.caption("Fichier v1 introuvable.")

        with col_ev2:
            st.markdown("**Version 2 (Prompt v2 avec exemples calibrés)**")
            if v2_path.exists():
                v2_rows = [json.loads(l) for l in v2_path.read_text(encoding="utf-8").splitlines() if l.strip()]
                v2_answered = sum(1 for r in v2_rows if r.get("status") == "answered")
                st.metric("Total questions", len(v2_rows))
                st.metric("Taux de réponse", f"{(v2_answered/len(v2_rows)*100):.1f}%" if v2_rows else "N/A")
            else:
                st.caption("Fichier v2 introuvable.")

