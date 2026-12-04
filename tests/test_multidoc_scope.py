"""Step 3A: explicit corpus routing, SQL isolation and safe comparative coverage."""
from types import SimpleNamespace
from pathlib import Path
import importlib.util

import numpy as np
import pytest

from MantiClone.agent import deps
from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.generation.synthesize import PreparedSynthesis, Synthesis
from MantiClone.retrieval.evidence import Evidence, select_evidence
from MantiClone.retrieval.scope import PRIMARY, SECONDARY, route_documents
from MantiClone.retrieval.search import dense_keys, fulltext_keys, image_keys

USER = {"id": "test", "groups": ["maintenance"]}


@pytest.mark.parametrize("question,equipment,expected", [
    ("How many ports?", None, (PRIMARY,)),
    ("Quel est le zoning d'un SAN ?", None, (PRIMARY,)),
    ("BROCADEG620 hardware guide", None, (PRIMARY,)),
    ("What is AL-01?", None, (SECONDARY,)),
    ("Historique INC-117", None, (SECONDARY,)),
    ("Explain the SAN manual", None, (SECONDARY,)),
    ("Que signifie MPIO ?", "SAN-LAB-2000", (SECONDARY,)),
    ("How many ports?", "G620", (PRIMARY,)),
    ("What is AL-01 on a Brocade G620?", None, (PRIMARY,)),
    ("Compare G620 and SAN-LAB 2000", None, (PRIMARY, SECONDARY)),
])
def test_route(question, equipment, expected):
    r = route_documents(question, equipment)
    assert r.document_ids == expected and not r.conflict


def test_conflicting_operator_scope_requires_clarification():
    r = route_documents("Explain Brocade G620", "SAN-LAB-2000")
    assert r.conflict and not r.document_ids


def test_photo_model_routes_or_conflicts_but_never_overrides_operator():
    obs = {"equipment_model": "SAN-LAB 2000", "visible_text": ["AL-01"]}
    assert route_documents("Que montre cette photo ?", None, obs).document_ids == (SECONDARY,)
    assert route_documents("Explain G620", None, obs).conflict
    assert route_documents("What is shown?", "G620", obs).conflict
    assert route_documents("What is shown?", None, {"visible_text": "AL-02"}).document_ids == (SECONDARY,)


@pytest.mark.parametrize("search,arg", [(dense_keys, [0.1]), (fulltext_keys, "ports"), (image_keys, [0.1])])
def test_sql_scope_is_parameterized_before_rank_and_preserves_acl(search, arg):
    calls = []
    conn = SimpleNamespace(execute=lambda sql, params: calls.append((sql, params)) or SimpleNamespace(fetchall=lambda: []))
    search(conn, arg, groups=["maintenance"], document_ids=[PRIMARY])
    sql, params = calls[0]
    assert "e.acl_groups && %s" in sql and "e.document_id = ANY(%s)" in sql
    assert sql.index("document_id = ANY") < sql.index("ORDER BY") < sql.index("LIMIT")
    assert [PRIMARY] in params and ["maintenance"] in params and PRIMARY not in sql
    search(conn, arg, groups=[], document_ids=[])
    assert calls[-1][1].count([]) == 2


def test_all_modalities_use_each_scope_and_balance_comparisons(monkeypatch):
    calls = []
    def rank(kind):
        def inner(conn, value, k, groups, *, document_ids):
            calls.append((kind, document_ids, groups))
            return [(document_ids[0], f"A{i}") for i in range(10)]
        return inner
    monkeypatch.setattr(deps, "dense_keys", rank("dense"))
    monkeypatch.setattr(deps, "fulltext_keys", rank("text"))
    monkeypatch.setattr(deps, "image_keys", rank("image"))
    def select(conn, keys, *, groups, document_ids):
        assert document_ids == (PRIMARY, SECONDARY) and groups == USER["groups"]
        return keys[:5]
    monkeypatch.setattr(deps, "select_evidence", select)
    retrieve = deps.make_retrieve_fn(None, lambda texts: [[0]], clip_text=lambda texts: [[0]])
    assert retrieve("q", USER["groups"], document_ids=(PRIMARY, SECONDARY)) == [
        (PRIMARY, "A0"), (SECONDARY, "A0"), (PRIMARY, "A1"), (SECONDARY, "A1"), (PRIMARY, "A2")]
    assert calls == [(kind, (doc,), USER["groups"]) for doc in (PRIMARY, SECONDARY) for kind in ("dense", "text", "image")]
    assert retrieve("q", USER["groups"], document_ids=[]) == [] and len(calls) == 6


def ev(doc, eid="A-1"):
    return Evidence(eid, doc, "1", 1, "text", "source text", None, None, [], "retrieved")


def answered(evidence):
    return AnswerOut(status="answered", answer="ok", citations=[Citation(document_id=e.document_id, page=e.page, element_id=e.element_id) for e in evidence])


def graph_for(evidence, calls, synth=None, **kw):
    def retrieve(query, groups, *, document_ids):
        calls.append((query, groups, document_ids))
        return evidence
    return build_graph(Deps(retrieve, synth or (lambda q, e, o, f: answered(e)), document_router=route_documents, **kw),
                       AgentConfig(max_retries=0))


def test_graph_never_forwards_other_document_to_synthesis():
    calls = []
    graph = graph_for([ev(PRIMARY), ev(SECONDARY)], calls)
    out = run_agent(graph, "How many ports?", USER)
    assert out["document_ids"] == [PRIMARY] and calls[0][2] == [PRIMARY]
    assert out["final"].status == "answered" and {c.document_id for c in out["final"].citations} == {PRIMARY}
    out = run_agent(graph, "What is AL-01?", USER)
    assert calls[-1][2] == [SECONDARY] and {c.document_id for c in out["final"].citations} == {SECONDARY}


def test_missing_requested_manual_does_not_fallback_or_answer_partial_comparison():
    calls = []
    graph = graph_for([ev(PRIMARY)], calls, lambda *a: pytest.fail("must not generate"))
    for question in ("What is AL-01?", "Compare Brocade G620 and SAN-LAB 2000"):
        out = run_agent(graph, question, USER)
        assert out["final"].status == "insufficient_evidence" and out["llm_calls"] == 0


def test_conflict_and_san_hard_stop_precede_retrieval():
    calls = []
    graph = graph_for([], calls)
    assert run_agent(graph, "Explain G620", USER, equipment_id="SAN-LAB-2000")["final"].status == "needs_clarification"
    assert run_agent(graph, "AL-03", USER)["final"].status == "escalate"
    assert not calls


def test_comparison_needs_a_citation_per_manual_and_skips_mcp_history():
    calls = []
    es = [ev(PRIMARY), ev(SECONDARY)]
    from MantiClone.generation.schema import ProposedTicket
    def synth(q, e, o, f):
        return answered(e).model_copy(update={"proposed_ticket": ProposedTicket(equipment_id="SAN-LAB-2000", title="test", description="test")})
    graph = graph_for(es, calls, synth, fetch_tickets=lambda *a: pytest.fail("comparison must not mix asset history"))
    out = run_agent(graph, "Compare G620 and SAN-LAB 2000", USER, equipment_id="SAN-LAB-2000")
    assert out["final"].status == "answered" and {c.document_id for c in out["final"].citations} == {PRIMARY, SECONDARY}
    assert out["equipment_id"] is None and out["final"].proposed_ticket is None
    graph = graph_for(es, calls, lambda q, e, o, f: answered(e[:1]))
    assert run_agent(graph, "Compare G620 and SAN-LAB 2000", USER)["final"].status == "failed"


def test_comparison_rejects_packet_without_both_manuals_before_model_call():
    es = [ev(PRIMARY), ev(SECONDARY)]
    class Cut(Synthesis):
        def __init__(self): pass
        def prepare(self, *a): return PreparedSynthesis([], es[:1])
        def generate(self, *a): pytest.fail("missing comparative evidence")
    out = run_agent(graph_for(es, [], Cut()), "Compare G620 and SAN-LAB 2000", USER)
    assert out["final"].status == "failed" and out["llm_calls"] == 0


def test_scope_and_acl_in_real_postgres(isolated_index_conn):
    conn = isolated_index_conn
    for doc, groups in [(PRIMARY, ["maintenance"]), (SECONDARY, ["legacy"])]:
        conn.execute("INSERT INTO documents (document_id,revision,sha256) VALUES (%s,'1',%s)", (doc, doc))
        pk = conn.execute("INSERT INTO elements (document_id,revision,element_id,page,modality,text,acl_groups) "
                          "VALUES (%s,'1','FIG-01',1,'figure','unique port',%s) RETURNING id", (doc, groups)).fetchone()[0]
        conn.execute("INSERT INTO text_embeddings (element_pk,embedding) VALUES (%s,%s)", (pk, np.ones(384, dtype=np.float32)))
        conn.execute("INSERT INTO image_embeddings (element_pk,embedding) VALUES (%s,%s)", (pk, np.ones(512, dtype=np.float32)))
    for search, arg in [(dense_keys, np.ones(384,dtype=np.float32)), (image_keys,np.ones(512,dtype=np.float32)), (fulltext_keys,"unique port")]:
        assert search(conn, arg, groups=["maintenance"], document_ids=[SECONDARY]) == []
        assert search(conn, arg, groups=["maintenance", "legacy"], document_ids=[SECONDARY]) == [(SECONDARY,"FIG-01")]
        assert search(conn, arg, groups=["maintenance", "legacy"], document_ids=[]) == []
    keys = [(PRIMARY,"FIG-01"),(SECONDARY,"FIG-01")]
    assert [e.document_id for e in select_evidence(conn, keys, groups=["maintenance","legacy"], document_ids=[SECONDARY])] == [SECONDARY]
    assert select_evidence(conn, keys, groups=["maintenance"], document_ids=[SECONDARY]) == []


def restore_module():
    spec = importlib.util.spec_from_file_location("restore_san", Path(__file__).parents[1] / "scripts/restore_san.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_restore_only_enriches_san_and_refuses_wrong_document(tmp_path, monkeypatch):
    import hashlib
    mod = restore_module()
    pdf = tmp_path / "san.pdf"
    pdf.write_bytes(b"fixture")
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    counts = {"documents": 1, "elements": 1, "text_embeddings": 1, "figures": 1, "described_figures": 0}
    calls = []
    conn = SimpleNamespace(execute=lambda sql, args: SimpleNamespace(fetchone=lambda: (sha,) if args == (SECONDARY,) else None))
    monkeypatch.setattr(mod, "verify_index", lambda c, d: counts.copy())
    monkeypatch.setattr(mod, "load_pdf", lambda c, p, **kw: "loaded")
    monkeypatch.setattr(mod, "ocr_run", lambda c, fn, **kw: calls.append(kw) or {})
    result = mod.restore(conn, pdf, embed=None, ocr_fn=None, engine="test", cache_dir=tmp_path)
    assert result["brocade"] == counts and calls[0]["document_id"] == SECONDARY and "commit" not in calls[0]
    conn.execute = lambda *a: SimpleNamespace(fetchone=lambda: ("different",))
    with pytest.raises(RuntimeError, match="expected SAN"):
        mod.restore(conn, pdf, embed=None, ocr_fn=None, engine="test", cache_dir=tmp_path)
    assert len(calls) == 1


def test_real_restore_preserves_primary_and_restores_san_figures(isolated_index_conn, tmp_path):
    mod = restore_module()
    if not mod.PDF.is_file():
        pytest.skip("teacher's SAN PDF required")
    conn = isolated_index_conn
    conn.execute("INSERT INTO documents (document_id,revision,sha256) VALUES (%s,'1','primary')", (PRIMARY,))
    # Intentionally missing figure file: an OCR scan of the primary would raise.
    pk = conn.execute("INSERT INTO elements (document_id,revision,element_id,page,modality,text,image_path,acl_groups) "
                      "VALUES (%s,'1','FIG-01',1,'figure','primary figure','nonexistent.png',%s) RETURNING id", (PRIMARY, USER["groups"])).fetchone()[0]
    conn.execute("INSERT INTO text_embeddings (element_pk,embedding) VALUES (%s,%s)", (pk, np.ones(384,dtype=np.float32)))
    def snapshot():
        return conn.execute("SELECT e.id,e.text,e.meta,e.image_path,t.embedding::text FROM elements e "
                            "JOIN text_embeddings t ON e.id=t.element_pk WHERE e.document_id=%s", (PRIMARY,)).fetchall()
    before = snapshot()
    result = mod.restore(conn, embed=lambda texts: np.ones((len(texts),384),dtype=np.float32), ocr_fn=lambda b: "test label",
                         engine="test", fig_dir=tmp_path/"figs", cache_dir=tmp_path/"ocr")
    assert snapshot() == before and result["san"]["figures"] == 5
    assert result["san"]["elements"] == result["san"]["text_embeddings"] > 0
    rows = conn.execute("SELECT image_path,meta->>'ocr_text' FROM elements WHERE document_id=%s AND modality='figure'", (SECONDARY,)).fetchall()
    assert len(rows) == 5 and all(Path(path).is_file() and text == "test label" for path,text in rows)


def test_evidence_sql_scope_and_acl_before_expansion():
    calls = []
    conn = SimpleNamespace(execute=lambda sql, args: calls.append((sql, args)) or SimpleNamespace(fetchall=lambda: []))
    assert select_evidence(conn, [(PRIMARY, "FIG-01")], groups=["maintenance"], document_ids=[PRIMARY]) == []
    sql, args = calls[0]
    assert "acl_groups && %s" in sql and "document_id = ANY(%s)" in sql
    assert args == (["FIG-01"], ["maintenance"], [PRIMARY])


def test_ocr_scope_only_reads_requested_document(tmp_path):
    from MantiClone.ingest.ocr import run
    image = tmp_path / "san.png"
    image.write_bytes(b"san bytes")
    calls = []
    def execute(sql, args):
        calls.append((sql, args))
        if sql.startswith("SELECT"):
            assert "document_id=%s" in sql and args == (SECONDARY,)
            return SimpleNamespace(fetchall=lambda: [(7, "FIG-01", 1, "caption", str(image), {})])
        assert args[-1] == 7
    conn = SimpleNamespace(execute=execute, commit=lambda: pytest.fail("restore must be atomic"))
    seen = []
    result = run(conn, lambda b: seen.append(b) or "test label", embed=lambda t: [[0]], engine="test",
                 cache_dir=tmp_path / "cache", document_id=SECONDARY)
    assert result == {"read": 1, "cached": 0, "skipped": 0, "empty": 0}
    assert seen == [b"san bytes"] and len(calls) == 3


def test_runtime_wires_document_router(monkeypatch):
    pytest.importorskip("ollama")
    pytest.importorskip("mcp")
    from MantiClone.agent import runtime
    monkeypatch.setattr(runtime, "make_client", lambda **kw: (object(), "test"))
    monkeypatch.setattr(runtime, "default_embedder", lambda: None)
    monkeypatch.setattr(runtime, "make_retrieve_fn", lambda *a, **k: lambda q, g, **kw: [])
    monkeypatch.setattr(runtime, "load_prompt", lambda name: {"system": "test", "version": "test"})
    monkeypatch.setattr(runtime, "tesseract_ocr", lambda: (None, "test"))
    monkeypatch.setattr(runtime, "build_graph", lambda deps, cfg: deps)
    built, _, _ = runtime.build_agent(None, judge=False, mcp=False, clip=False, backend="groq")
    assert built.document_router is route_documents
