"""Review patch 2: revisions, test-db script, one VLM default, judge context, build_agent wiring, mcp_error, finetune ties."""
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.generation.judge import JudgeFailed, make_judge_fn
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.ingest import load
from MantiClone.ingest.extract import Element
from MantiClone.retrieval.evidence import Evidence

ROOT = Path(__file__).parent.parent


# ---- load: an older revision must not survive a new one ----------------------------------------------------------
class FakeConn:
    def __init__(self, existing_sha=None, older=()):
        self.sql, self.existing_sha, self.older = [], existing_sha, list(older)

    def execute(self, q, params=()):
        self.sql.append((" ".join(q.split()), params))
        rows = []
        if q.startswith("SELECT sha256"):
            rows = [(self.existing_sha,)] if self.existing_sha else []
        elif "revision<>" in q:
            rows = [(r,) for r in self.older]
        elif q.startswith("INSERT INTO elements"):
            rows = [(1,)]
        return SimpleNamespace(fetchone=lambda: rows[0] if rows else None, fetchall=lambda: rows)


@pytest.fixture
def fake_pdf(tmp_path, monkeypatch):
    pdf = tmp_path / "m.pdf"
    pdf.write_bytes(b"pdf")
    monkeypatch.setattr(load, "extract_pdf", lambda p, d: ("SAN-MAN-001", "1.2", [Element("AL-01", 5, "text", "t")]))
    return pdf


def test_loading_a_new_revision_removes_the_older_ones(fake_pdf):
    conn = FakeConn(older=["1.1"])
    status = load.load_pdf(conn, fake_pdf, embed=lambda t: np.zeros((len(t), 384)))
    deletes = [(q, p) for q, p in conn.sql if q.startswith("DELETE FROM documents") and "revision<>" in q]
    assert deletes == [("DELETE FROM documents WHERE document_id=%s AND revision<>%s RETURNING revision",
                        ("SAN-MAN-001", "1.2"))]
    first_insert = next(i for i, (q, _) in enumerate(conn.sql) if q.startswith("INSERT INTO documents"))
    assert conn.sql.index(deletes[0]) < first_insert and status == "replaced"


def test_plain_first_load_is_still_loaded(fake_pdf):
    assert load.load_pdf(FakeConn(), fake_pdf, embed=lambda t: np.zeros((len(t), 384))) == "loaded"


# ---- create_test_db prints no secret ---------------------------------------------------------------------------
def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_create_test_db_never_prints_the_password(capsys):
    m = _script("create_test_db")
    password = "dummy" + "-password-for-test"
    url = f"postgresql://maint:{password}@localhost:5432/maintidoc"
    assert m.test_db_name(url) == "maintidoc_test"
    assert m.test_db_url(url).endswith("/maintidoc_test") and password in m.test_db_url(url)  # only used to connect
    hint = m.powershell_hint(url)
    assert password not in hint and "maintidoc_test" in hint and "$env:DATABASE_URL" in hint
    assert re.sub(r"/[^/?]+$", "/maintidoc_test", url) == m.test_db_url(url)  # the shell rule yields the same URL


# ---- one VLM default ---------------------------------------------------------------------------------------------
def test_no_source_defaults_to_the_thinking_model():
    offenders = [str(p) for d in ("src", "scripts") for p in (ROOT / d).rglob("*.py")
                 if re.search(r'["\']qwen3-vl:4b["\']', p.read_text(encoding="utf-8")) and p.name != "test_review_patch2.py"]
    assert offenders == [], f"plain qwen3-vl:4b is a thinking model (empty output): {offenders}"


# ---- judge context -------------------------------------------------------------------------------------------------
def _judge_client(used):
    good = '{"verdicts": [{"element_id": "AL-01", "reason": "ok", "supports": true}], "unsupported_claims": []}'
    return SimpleNamespace(chat=lambda **kw: SimpleNamespace(message=SimpleNamespace(content=good), prompt_eval_count=used))


def test_judge_refuses_a_saturated_context():
    ev = Evidence("AL-01", "SAN-MAN-001", "1.1", 5, "table_row", "t", None, None, [], "r")
    draft = AnswerOut(status="answered", answer="a", citations=[Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")])
    prompt = {"system": "s"}
    assert make_judge_fn(_judge_client(2000), "m", prompt)(draft, [ev]).verdicts[0].supports
    with pytest.raises(JudgeFailed, match="saturé"):
        make_judge_fn(_judge_client(4000), "m", prompt)(draft, [ev])  # 4000 + 190 > 4096


# ---- mcp_error ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("exc,expected", [(OSError("db host=10.0.0.5 refused"), "OSError"),
                                          (PermissionError("utilisateur sans groupe"), "PermissionError: utilisateur sans groupe")])
def test_mcp_error_does_not_leak_internals(exc, expected):
    def boom(eq, user):
        raise exc

    ev = Evidence("AL-01", "SAN-MAN-001", "1.1", 5, "table_row", "t", None, None, [], "r")
    ans = AnswerOut(status="answered", answer="a", citations=[Citation(document_id="SAN-MAN-001", page=5, element_id="AL-01")])
    out = run_agent(build_graph(Deps(lambda q, g: [ev], lambda *a: ans, fetch_tickets=boom), AgentConfig()),
                    "Que signifie AL-01 ?", {"id": "u", "groups": ["maintenance"]}, equipment_id="SAN-LAB-2000")
    assert out["mcp_error"] == expected and "10.0.0.5" not in out["mcp_error"]


# ---- build_agent wiring ------------------------------------------------------------------------------------------
@pytest.fixture
def wiring(monkeypatch):
    from MantiClone.agent import runtime
    seen = {}
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("ANSWER_PROMPT", raising=False)
    monkeypatch.delenv("VLM_MODEL", raising=False)
    monkeypatch.delenv("MAINTIDOC_ADAPTIVE_RETRIEVAL", raising=False)
    monkeypatch.delenv("JUDGE_PROMPT", raising=False)
    monkeypatch.setattr(runtime, "make_client", lambda backend="ollama": (object(), "fake-model"))
    monkeypatch.setattr(runtime, "default_embedder", lambda: None)
    monkeypatch.setattr(runtime, "make_retrieve_fn", lambda conn, emb: (lambda q, g: []))
    monkeypatch.setattr(runtime, "make_fetch_tickets_fn", lambda: (lambda eq, user: []))
    real_deps, real_cfg = runtime.Deps, runtime.AgentConfig
    monkeypatch.setattr(runtime, "Deps", lambda *a, **k: seen.__setitem__("deps", real_deps(*a, **k)) or seen["deps"])
    monkeypatch.setattr(runtime, "AgentConfig", lambda **k: seen.__setitem__("cfg", k) or real_cfg(**k))
    return runtime, seen


def test_build_agent_defaults(wiring):
    runtime, seen = wiring
    graph, prompt, model = runtime.build_agent(None)
    assert prompt["version"] == "v4" and model == "fake-model"
    assert seen["deps"].claim_judge is None and seen["deps"].judge is not None and seen["deps"].fetch_tickets is not None and seen["deps"].analyze is not None
    assert seen["cfg"] == {"timeout_s": 900, "localize_replies": True, "adaptive_retrieval": True, "strict_output": True}


def test_build_agent_switches(wiring, monkeypatch):
    runtime, seen = wiring
    monkeypatch.setenv("ANSWER_PROMPT", "v2")
    _, prompt, _ = runtime.build_agent(None, timeout_s=60, judge=False, mcp=False)
    assert prompt["version"] == "v2" and seen["deps"].judge is None and seen["deps"].fetch_tickets is None
    assert seen["cfg"] == {"timeout_s": 60, "localize_replies": False, "adaptive_retrieval": False, "strict_output": False}


def test_default_vlm_model_is_the_instruct_one(wiring):
    runtime, _ = wiring
    monkeypatch_model = runtime.DEFAULT_VLM_MODEL
    assert monkeypatch_model == "qwen3-vl:4b-instruct"


# ---- finetune: a tie is not a win --------------------------------------------------------------------------------
def test_val_mrr_counts_ties_against_the_model():
    torch = pytest.importorskip("torch")
    from MantiClone.retrieval import finetune

    class Const(torch.nn.Module):
        def forward(self, **kw):
            return SimpleNamespace(logits=torch.zeros(kw["input_ids"].shape[0], 1))

    class Tok:
        def __call__(self, qs, ps, **kw):
            return {"input_ids": torch.zeros(len(qs), 3)}

    groups = [("q", ["pos", "n1", "n2"])]
    assert finetune.val_mrr(Const(), Tok(), groups, 8) == pytest.approx(1 / 3)  # all equal: positive ranked last


def test_groq_defaults_to_claim_judge_and_allows_a_separate_model(wiring, monkeypatch):
    runtime, seen = wiring
    monkeypatch.setenv("GROQ_JUDGE_MODEL", "judge-only-model")
    captured = []
    monkeypatch.setattr(runtime, "make_claim_judge", lambda client, model, prompt: captured.append((model, prompt["version"])) or (lambda *a: None))
    runtime.build_agent(None, backend="groq")
    assert captured == [("judge-only-model", "v3")]
    assert seen["deps"].claim_judge is not None and seen["deps"].judge is None
    assert seen["cfg"]["strict_output"] is True
    runtime.build_agent(None, backend="groq", judge=False)
    assert len(captured) == 1 and seen["deps"].claim_judge is None
