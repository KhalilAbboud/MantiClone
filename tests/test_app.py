"""The Streamlit page, driven by Streamlit's AppTest with fakes for the agent, the database and the ticket service."""
import contextlib
import json
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from MantiClone.agent import app_support, audit as audit_mod, login as login_mod
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.ingest import load as load_mod

APP = str(Path(__file__).parent.parent / "app.py")
EVIL = "![x](http://evil.test/p.png?d=secret) <script>alert(1)</script> réponse"


class SyncJob:  # same interface as the background Job, deterministic
    def __init__(self, fn):
        self.started, self.result, self.error = time.time(), None, None
        try:
            self.result = fn()
        except Exception as e:
            self.error = e
        self.finished = time.time()

    done = property(lambda self: True)


class FakeConn:
    """Returns the element only when the groups passed by the page include `maintenance`."""
    calls = []

    def execute(self, sql, params):
        FakeConn.calls.append(params)
        row = (5, "table_row", "TEXTE DU MANUEL", None, None) if "maintenance" in params[2] else None
        return type("R", (), {"fetchone": lambda _: row})()


def make_result(status="answered", eq="SAN-LAB-2000", answer=EVIL):
    final = AnswerOut(status=status, answer=answer, uncertainties=["u"],
                      citations=[Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")] if status == "answered" else [])
    out = {"final": final, "equipment_id": eq, "trace": ["authz", "gate"], "llm_calls": 1, "evidence": [], "tickets": [
        {"ticket_id": "INC-104", "status": "monitoring", "title": "Perte de chemin"}], "observations": None}
    return {"out": out, "question": "Que signifie AL-01 ?", "elapsed": 3.0, "request_id": "r1", "prompt": "v3", "model": "m"}


@pytest.fixture
def env(monkeypatch, tmp_path):
    real_store, real_audit, audit_path = login_mod.UserStore, audit_mod.AuditLog, tmp_path / "audit.jsonl"
    store = real_store(tmp_path / "users.json", iterations=1000)
    store.add_user("tech1", "correct-horse", ["maintenance"])
    store.add_user("guest1", "correct-horse", ["visiteur"])
    monkeypatch.setattr(login_mod, "UserStore", lambda: real_store(tmp_path / "users.json", iterations=1000))
    monkeypatch.setattr(audit_mod, "AuditLog", lambda: real_audit(audit_path))
    monkeypatch.setattr(app_support, "Job", SyncJob)
    monkeypatch.setattr(app_support, "run_request", lambda *a, **k: make_result())
    monkeypatch.setattr(load_mod, "connect", lambda: contextlib.nullcontext(FakeConn()))
    created = []
    records = [{"ticket_id": "INC-104", "equipment_id": "SAN-LAB-2000", "status": "monitoring",
                "opened_on": "2026-09-18", "title": "Perte de chemin", "description": "Maintenance history"}]
    monkeypatch.setattr(app_support, "manual_catalog", lambda user: {
        "BROCADEG620": "BrocadeG620.pdf", "SAN-MAN-001": "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"
    } if "maintenance" in user["groups"] else {})
    monkeypatch.setattr(app_support, "ticket_catalog", lambda user: list(records))
    monkeypatch.setattr(app_support, "approve_and_create_ticket",
                        lambda **kw: created.append(kw) or {"ticket_id": "INC-200", "status": "open"})
    FakeConn.calls = []
    ns = type("Env", (), {})()
    ns.created, ns.audit_path, ns.monkeypatch, ns.records = created, audit_path, monkeypatch, records
    ns.events = lambda: [json.loads(l)["event"] for l in audit_path.read_text(encoding="utf-8").splitlines()]
    return ns


def btn(at, label):
    return next(b for b in at.button if b.label == label)


def has_btn(at, label):
    return any(b.label == label for b in at.button)


def login(user="tech1", password="correct-horse"):
    at = AppTest.from_file(APP, default_timeout=10).run()
    at.text_input[0].set_value(user)
    at.text_input[1].set_value(password)
    return btn(at, "Connexion").click().run()


def ask(at, question="Que signifie AL-01 ?"):
    at.text_area[0].set_value(question)
    return btn(at, "Lancer").click().run()


def test_nothing_is_shown_before_login_and_a_wrong_password_is_refused_and_logged(env):
    at = AppTest.from_file(APP, default_timeout=10).run()
    assert not at.text_area and len(at.text_input) == 2
    at = login(password="invalid-test-password")
    assert at.error and not at.text_area and env.events() == ["login_failed"]


def test_groups_come_from_the_store_not_from_a_widget(env):
    at = login()
    assert at.session_state["user"]["groups"] == ["maintenance"] and env.events() == ["login_ok"]
    assert not any("maintenance" in str(o) for sb in at.selectbox for o in sb.options)
    assert not any("maintenance" in str(t.value) and t.label != "Équipement" for t in at.text_input)


def test_model_and_document_text_is_never_rendered_as_markdown(env):
    at = ask(login())
    assert any("evil.test" in t.value for t in at.text)  # shown, as plain text
    assert not any("evil.test" in m.value or "<script>" in m.value for m in at.markdown)
    assert at.success[0].value == "Réponse sourcée" and not at.exception


def test_a_citation_opens_only_with_the_users_groups(env):
    at = ask(login("tech1"))
    assert any(t.value == "TEXTE DU MANUEL" for t in at.text) and FakeConn.calls[-1][2] == ["maintenance"]
    at = ask(login("guest1"))
    assert not any(t.value == "TEXTE DU MANUEL" for t in at.text)
    assert any("Accès refusé" in t.value for t in at.text) and FakeConn.calls[-1][2] == ["visiteur"]


def ticket_workspace(at):
    # AppTest executes both native tab containers; the browser shows one at a time.
    assert [tab.label for tab in at.tabs] == ["Chat", "Tickets"]
    return at


def prepare(at):
    return btn(ticket_workspace(at), "Préparer un ticket").click().run()


def review(at):
    return btn(at, "Vérifier le brouillon").click().run()


def test_ticket_is_created_only_by_the_approve_click_with_the_content_shown(env):
    at = ask(login())
    assert env.created == [] and not has_btn(at.tabs[0], "Préparer un ticket") and not has_btn(at, "Approuver et créer")
    at = prepare(at)
    assert env.created == [] and not has_btn(at, "Approuver et créer")
    assert at.text_input(key="ticket_title").value == "Consultation — Que signifie AL-01 ?"
    assert "Historique de l'équipement consulté : INC-104" in at.text_area(key="ticket_description").value
    at.text_input(key="ticket_title").set_value("Technician-reviewed title")
    at.text_area(key="ticket_description").set_value("Technician-reviewed symptom\nExact content.")
    at = review(at)
    assert env.created == []
    shown = next(t.value for t in at.text if t.value.startswith("Équipement :"))
    assert "Technician-reviewed title" in shown and "Technician-reviewed symptom\nExact content." in shown
    at = btn(at, "Approuver et créer").click().run()
    assert len(env.created) == 1 and env.created[0]["user_id"] == "tech1" and env.created[0]["groups"] == ["maintenance"]
    assert env.created[0]["title"] == "Technician-reviewed title"
    assert env.created[0]["description"] == "Technician-reviewed symptom\nExact content."
    assert any("INC-200" in t.value for t in at.text) and not has_btn(at, "Approuver et créer") and not has_btn(at, "Préparer un ticket")
    at.run()
    assert len(env.created) == 1 and env.events() == ["login_ok", "ticket_approved", "ticket_created"]


def test_cancel_drops_the_draft_without_creating_anything(env):
    at = prepare(ask(login()))
    at = btn(at, "Annuler").click().run()
    assert env.created == [] and has_btn(at, "Préparer un ticket") and not has_btn(at, "Approuver et créer")
    at = review(btn(at, "Préparer un ticket").click().run())
    at = btn(at, "Annuler").click().run()
    assert env.created == [] and has_btn(at, "Préparer un ticket") and not has_btn(at, "Approuver et créer")


@pytest.mark.parametrize("status,eq", [("escalate", "SAN-LAB-2000"), ("insufficient_evidence", "SAN-LAB-2000"), ("answered", None)])
def test_no_ticket_creation_without_a_complete_answer_and_an_asset(env, status, eq):
    env.monkeypatch.setattr(app_support, "run_request", lambda *a, **k: make_result(status, eq, "plain"))
    at = ticket_workspace(ask(login()))
    assert env.created == []
    if status == "answered":
        assert btn(at, "Préparer un ticket").disabled
    else:
        assert not has_btn(at, "Préparer un ticket")


def test_guest_cannot_prepare_or_approve_ticket(env):
    at = ticket_workspace(ask(login("guest1")))
    assert not has_btn(at, "Préparer un ticket") and not has_btn(at, "Approuver et créer")
    assert env.created == []


def test_edit_invalidates_review_and_requires_a_new_review(env):
    at = review(prepare(ask(login())))
    old_review = at.session_state["ticket_review"]
    at = btn(at, "Modifier").click().run()
    assert "ticket_review" not in at.session_state and not has_btn(at, "Approuver et créer")
    at.text_input(key="ticket_title").set_value("Revised title")
    at = review(at)
    assert at.session_state["ticket_review"].sha != old_review.sha and env.created == []
    at = btn(at, "Approuver et créer").click().run()
    assert env.created[0]["title"] == "Revised title" and len(env.created) == 1


def test_new_question_invalidates_previous_ticket_review(env):
    at = review(prepare(ask(login())))
    at = ask(at, "New question")
    at = ticket_workspace(at)
    assert "ticket_review" not in at.session_state and not has_btn(at, "Approuver et créer") and env.created == []


def test_service_failure_never_replays_approval_on_rerun(env):
    def fail(**kw):
        env.created.append(kw)
        raise TimeoutError("private details")
    env.monkeypatch.setattr(app_support, "approve_and_create_ticket", fail)
    at = review(prepare(ask(login())))
    at = btn(at, "Approuver et créer").click().run()
    assert len(env.created) == 1 and not has_btn(at, "Approuver et créer") and not has_btn(at, "Préparer un ticket")
    assert any("TimeoutError" in t.value for t in at.text)
    at.run()
    assert len(env.created) == 1 and "ticket_failed" in env.events()


def test_safe_table_rendered_as_markdown(env):
    answer = "| Type | Count |\n|---|---|\n| SFP+ | 48 |"
    env.monkeypatch.setattr(app_support, "run_request", lambda *a, **k: make_result(answer=answer))
    at = ask(login())
    assert any(m.value == answer for m in at.markdown) and not at.exception


def test_a_failed_run_shows_the_error_type_only_and_is_logged(env):
    def boom(*a, **k):
        raise OSError("host=10.0.0.5 refused")

    env.monkeypatch.setattr(app_support, "run_request", boom)
    at = ask(login())
    assert at.error[0].value == "Erreur : OSError" and "10.0.0.5" not in str(at.error[0].value)
    assert "run_failed" in env.events() and "10.0.0.5" not in env.audit_path.read_text(encoding="utf-8")


def test_chat_submits_for_the_logged_in_user_without_an_equipment_field(env):
    seen = {}
    env.monkeypatch.setattr(app_support, "run_request", lambda q, user, audit, **k: seen.update(q=q, user=user, **k) or make_result())
    at = login()
    assert not at.tabs[0].text_input
    ask(at, " Question ? ")
    assert seen["q"] == "Question ?" and seen["user"]["id"] == "tech1" and seen["user"]["groups"] == ["maintenance"]
    assert seen["equipment_id"] is None and seen["image"] is None


def test_logout_forgets_the_user_and_the_result(env):
    at = ask(login())
    at = btn(at, "Déconnexion").click().run()
    assert not at.text_area and "user" not in at.session_state


def test_the_caption_shows_the_prompt_and_generation_split(env):
    def with_calls(*a, **k):
        r = make_result()
        r["calls"] = [{"images": False, "prompt_tokens": 2114, "prompt_s": 179.0, "gen_tokens": 31, "gen_s": 20.0,
                       "load_s": 2.0, "total_s": 201.0}]
        return r

    env.monkeypatch.setattr(app_support, "run_request", with_calls)
    at = ask(login())
    assert any("prompt 2114 tok en 179 s · génération 31 tok en 20 s" in c.value for c in at.caption)


def test_the_backend_selector_defaults_to_ollama_and_its_choice_reaches_the_run(env):
    seen = {}
    env.monkeypatch.setattr(app_support, "run_request", lambda q, user, audit, **k: seen.update(k) or make_result())
    box = lambda at: next(sb for sb in at.selectbox if sb.label.endswith("Backend modèle"))
    at = login()
    assert list(box(at).options) == ["ollama", "groq", "cloudflare", "nvidia", "gemini", "gemma", "zai", "openrouter"] and box(at).value == "ollama"
    ask(at)
    assert seen["backend"] == "ollama"
    box(at).select("groq").run()  # the widgets are rebuilt after every run: look the selector up again
    ask(at)
    assert seen["backend"] == "groq"


def test_a_setup_error_shows_its_message_while_other_errors_show_only_their_type(env):
    from MantiClone.agent.runtime import ConfigError

    def broken(*a, **k):
        raise ConfigError("GROQ_API_KEY n'est pas défini dans .env")

    env.monkeypatch.setattr(app_support, "run_request", broken)
    at = ask(login())
    assert at.error[0].value == "Configuration : GROQ_API_KEY n'est pas défini dans .env"
    log = env.audit_path.read_text(encoding="utf-8")
    assert "ConfigError" in log and "GROQ_API_KEY" not in log  # the audit keeps the type only

    env.monkeypatch.setattr(app_support, "run_request", lambda *a, **k: make_result())  # fixed: the message must go away
    at = ask(at)
    assert not at.error and at.success[0].value == "Réponse sourcée"


def test_native_tabs_and_existing_tickets_visible_before_any_chat(env):
    at = ticket_workspace(login())
    assert not at.radio
    assert len(at.dataframe) == 1
    assert at.dataframe[0].value["Ticket"].tolist() == ["INC-104"]
    at = at.selectbox(key="selected_ticket").set_value("INC-104").run()
    assert any("Maintenance history" in t.value for t in at.text)
    assert "result" not in at.session_state and env.created == []


def test_ticket_list_refreshes_from_database_reader(env):
    at = login()
    env.records.append({"ticket_id": "INC-201", "equipment_id": "BROCADE-G620-01", "status": "open",
                        "opened_on": "2026-12-05", "title": "Brocade demo", "description": "Synthetic test"})
    at = btn(at, "Actualiser les tickets").click().run()
    assert "INC-201" in at.dataframe[0].value["Ticket"].tolist()


def test_guest_cannot_load_ticket_catalog(env):
    env.monkeypatch.setattr(app_support, "ticket_catalog", lambda user: pytest.fail("guest must not read tickets"))
    at = login("guest1")
    assert not at.dataframe and not has_btn(at, "Actualiser les tickets")
    assert any("consultation des tickets" in i.value for i in at.info)
    assert len(at.selectbox(key="manual_choice").options) == 1


def test_manual_dropdown_selects_scope_without_changing_question_or_equipment(env):
    seen = {}
    env.monkeypatch.setattr(app_support, "run_request", lambda q, user, audit, **k: seen.update(q=q, **k) or make_result())
    at = login()
    box = at.selectbox(key="manual_choice")
    assert list(box.options) == ["Automatique (Brocade par défaut)", "BrocadeG620.pdf", "Manuel_Maintenance_SAN_Projet_Integrateur.pdf"]
    box.set_value("SAN-MAN-001")
    at = ask(at, "What are the specifications?")
    assert seen["manual_id"] == "SAN-MAN-001" and seen["q"] == "What are the specifications?" and seen["equipment_id"] is None


def test_catalog_failure_is_not_silent_and_does_not_submit(env):
    def broken(user):
        raise RuntimeError("private database details")
    env.monkeypatch.setattr(app_support, "manual_catalog", broken)
    env.monkeypatch.setattr(app_support, "ticket_catalog", broken)
    at = login()
    assert btn(at, "Lancer").disabled
    assert len(at.error) == 2 and not at.dataframe
    assert all("private database details" not in error.value for error in at.error)


def test_asset_is_assigned_only_in_tickets_when_chat_has_no_asset(env):
    env.monkeypatch.setattr(app_support, "run_request", lambda *a, **k: make_result(eq=None))
    at = ask(login())
    assert not at.tabs[0].text_input
    assert btn(at, "Préparer un ticket").disabled and not env.created
    at = at.text_input(key="ticket_asset_input").set_value("BROCADE-G620-01").run()
    assert btn(at, "Préparer un ticket").disabled
    at = at.text_input(key="ticket_asset_input").set_value("SAN-LAB-2000").run()
    assert not btn(at, "Préparer un ticket").disabled
    at = prepare(at)
    assert not env.created and at.session_state["result"]["out"]["equipment_id"] is None
    assert "INC-104" not in at.text_area(key="ticket_description").value
    at = review(at)
    assert at.session_state["ticket_review"].equipment_id == "SAN-LAB-2000"
    assert not env.created
    at = btn(at, "Approuver et créer").click().run()
    assert len(env.created) == 1 and env.created[0]["equipment_id"] == "SAN-LAB-2000"
    at.run()
    assert len(env.created) == 1


def test_new_chat_clears_ticket_only_asset_and_review(env):
    env.monkeypatch.setattr(app_support, "run_request", lambda *a, **k: make_result(eq=None))
    at = ask(login())
    at = at.text_input(key="ticket_asset_input").set_value("SAN-LAB-2000").run()
    at = review(prepare(at))
    assert at.session_state["ticket_asset_id"] == "SAN-LAB-2000"
    at = ask(at, "New question")
    assert "ticket_asset_id" not in at.session_state and "ticket_review" not in at.session_state
    assert not has_btn(at, "Approuver et créer") and not env.created


def test_cloudflare_selector_uses_only_explicit_cloudflare_runner(env):
    from providers import cloudflare_backend as cf
    seen = {}
    env.monkeypatch.setattr(app_support, "run_request", lambda *a, **k: pytest.fail("unexpected old provider"))
    env.monkeypatch.setattr(cf, "run_request", lambda q, user, audit, **k: seen.update(k) or make_result())
    at = login()
    next(sb for sb in at.selectbox if sb.label.endswith("Backend modèle")).select("cloudflare").run()
    at = ask(at)
    assert seen["backend"] == "cloudflare" and not at.exception
    assert any("Cloudflare" in c.value for c in at.caption)


def test_nvidia_selector_uses_only_explicit_nvidia_runner(env):
    from nvidia_provider import backend as nv
    seen = {}
    env.monkeypatch.setattr(app_support, "run_request", lambda *a, **k: pytest.fail("unexpected old provider"))
    env.monkeypatch.setattr(nv, "run_request", lambda q, user, audit, **k: seen.update(k) or make_result())
    at = login()
    next(sb for sb in at.selectbox if sb.label.endswith("Backend modèle")).select("nvidia").run()
    at = ask(at)
    assert seen["backend"] == "nvidia" and not at.exception
    assert any("NVIDIA" in c.value for c in at.caption)


def test_gemini_selector_uses_only_explicit_gemini_runner(env):
    from gemini_provider import backend as gm
    seen = {}
    env.monkeypatch.setattr(app_support, "run_request", lambda *a, **k: pytest.fail("unexpected old provider"))
    env.monkeypatch.setattr(gm, "run_request", lambda q, user, audit, **k: seen.update(k) or make_result())
    at = login()
    next(sb for sb in at.selectbox if sb.label.endswith("Backend modèle")).select("gemini").run()
    at = ask(at)
    assert seen["backend"] == "gemini" and not at.exception
    assert any("Gemini" in c.value for c in at.caption)


def test_gemma_selector_uses_only_explicit_gemma_runner(env):
    from gemma_provider import backend as gm
    seen = {}
    env.monkeypatch.setattr(app_support, "run_request", lambda *a, **k: pytest.fail("unexpected old provider"))
    env.monkeypatch.setattr(gm, "run_request", lambda q, user, audit, **k: seen.update(k) or make_result())
    at = login()
    next(sb for sb in at.selectbox if sb.label.endswith("Backend modèle")).select("gemma").run()
    at = ask(at)
    assert seen["backend"] == "gemma" and not at.exception
    assert any("Gemma" in c.value for c in at.caption)



def test_zai_selector_uses_only_explicit_zai_runner(env):
    from zai_provider import backend as za
    seen = {}
    env.monkeypatch.setattr(app_support, "run_request", lambda *a, **k: pytest.fail("unexpected old provider"))
    env.monkeypatch.setattr(za, "run_request", lambda q, user, audit, **k: seen.update(k) or make_result())
    at = login()
    next(sb for sb in at.selectbox if sb.label.endswith("Backend modèle")).select("zai").run()
    at = ask(at)
    assert seen["backend"] == "zai" and not at.exception
    assert any("Z.ai" in c.value for c in at.caption)


def test_openrouter_selector_uses_only_explicit_openrouter_runner(env):
    from openrouter_provider import backend as op
    seen = {}
    env.monkeypatch.setattr(app_support, "run_request", lambda *a, **k: pytest.fail("unexpected old provider"))
    env.monkeypatch.setattr(op, "run_request", lambda q, user, audit, **k: seen.update(k) or make_result())
    at = login()
    next(sb for sb in at.selectbox if sb.label.endswith("Backend modèle")).select("openrouter").run()
    at = ask(at)
    assert seen["backend"] == "openrouter" and not at.exception
    assert any("OpenRouter" in c.value for c in at.caption)
