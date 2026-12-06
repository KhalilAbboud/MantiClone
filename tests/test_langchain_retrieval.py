"""Step 7D: real LangChain chain composition and scoped retrieval contracts."""

import pytest
from langchain_core.runnables import RunnableSequence
from langsmith import get_tracing_context

from MantiClone.agent import deps
from MantiClone.retrieval.evidence import Evidence


@pytest.fixture
def wired(monkeypatch):
    calls = []
    sources = {"A": [("A", "same"), ("A", "a")], "B": [("B", "same"), ("B", "b")]}

    from MantiClone.retrieval.scope import PRIMARY, SECONDARY
    sources[PRIMARY] = [(PRIMARY, "same"), (PRIMARY, "a")]
    sources[SECONDARY] = [(SECONDARY, "same"), (SECONDARY, "b")]

    def rank(kind):
        def run(conn, value, k, groups, **kw):
            scope = kw.get("document_ids")
            calls.append((kind, value, k, groups, scope))
            return sources[scope[0]] if scope else sources["A"]
        return run

    def select(conn, keys, *, groups, **kw):
        calls.append(("expand", keys, groups, kw))
        return [Evidence(eid, doc, "1", 1, "text", "fixture", None, None, [], "retrieved")
                for doc, eid in keys]

    def embed(texts):
        calls.append(("encode", texts))
        return [[1, 2]]

    def clip(texts):
        calls.append(("clip", texts))
        return [[3, 4]]

    monkeypatch.setattr(deps, "dense_keys", rank("dense"))
    monkeypatch.setattr(deps, "fulltext_keys", rank("fts"))
    monkeypatch.setattr(deps, "image_keys", rank("image"))
    monkeypatch.setattr(deps, "select_evidence", select)
    return calls, embed, clip


def test_lcel_chain_is_three_named_stages(wired):
    calls, embed, clip = wired
    chain = deps._make_retrieval_chain(None, embed, clip)
    assert isinstance(chain, RunnableSequence)
    assert [step.get_name() for step in chain.steps] == [
        "encode_query", "scoped_hybrid_rrf", "expand_authorized_evidence"]
    assert calls == []  # construction performs no retrieval


def test_graph_callable_executes_lcel_and_preserves_unscoped_contract(wired):
    calls, embed, _ = wired
    retrieve = deps.make_retrieve_fn(None, embed)
    evidence = retrieve("ports", ["maintenance"])
    assert [(e.document_id, e.element_id) for e in evidence] == [("A", "same"), ("A", "a")]
    assert calls == [("encode", ["query: ports"]),
                     ("dense", [1, 2], 10, ["maintenance"], None),
                     ("fts", "ports", 10, ["maintenance"], None),
                     ("expand", [("A", "same"), ("A", "a")], ["maintenance"], {})]


def test_scoped_clip_comparison_interleaves_and_encodes_once(wired):
    calls, embed, clip = wired
    evidence = deps.make_retrieve_fn(None, embed, clip)("compare", ["g"], document_ids=["A", "B", "A"])
    keys = [("A", "same"), ("B", "same"), ("A", "a"), ("B", "b")]
    assert [(e.document_id, e.element_id) for e in evidence] == keys
    assert calls[:2] == [("encode", ["query: compare"]), ("clip", ["compare"])]
    assert [(c[0], c[3], c[4]) for c in calls[2:-1]] == [
        (kind, ["g"], (doc,)) for doc in ("A", "B") for kind in ("dense", "fts", "image")]
    assert calls[-1] == ("expand", keys, ["g"], {"document_ids": ("A", "B")})


@pytest.mark.parametrize("groups,scope", [(["g"], []), ([], None), ([], ["A"])])
def test_empty_acl_or_scope_never_encodes_or_queries(wired, groups, scope):
    calls, embed, clip = wired
    assert deps.make_retrieve_fn(None, embed, clip)("q", groups, document_ids=scope) == []
    assert not calls


def test_no_ranked_candidates_does_not_expand(wired, monkeypatch):
    calls, embed, _ = wired
    monkeypatch.setattr(deps, "dense_keys", lambda *a, **kw: [])
    monkeypatch.setattr(deps, "fulltext_keys", lambda *a, **kw: [])
    assert deps.make_retrieve_fn(None, embed)("q", ["g"], document_ids=["A"]) == []
    assert calls == [("encode", ["query: q"])]


def test_failure_propagates_without_retry_or_scope_fallback(wired, monkeypatch):
    calls, embed, _ = wired
    def fail(*a, **kw):
        calls.append(("failed", kw))
        raise RuntimeError("database failure")
    monkeypatch.setattr(deps, "dense_keys", fail)
    with pytest.raises(RuntimeError, match="database failure"):
        deps.make_retrieve_fn(None, embed)("q", ["g"], document_ids=["A"])
    assert calls == [("encode", ["query: q"]), ("failed", {"document_ids": ("A",)})]


def test_runnable_invocation_disables_tracing_and_detaches_callbacks(wired, monkeypatch):
    calls, embed, _ = wired
    original = RunnableSequence.invoke
    observed = []
    def invoke(self, request, config=None, **kw):
        observed.append((get_tracing_context().get("enabled"), config))
        return original(self, request, config=config, **kw)
    monkeypatch.setattr(RunnableSequence, "invoke", invoke)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    deps.make_retrieve_fn(None, embed)("q", ["g"], document_ids=["A"])
    assert observed == [(False, {"callbacks": [], "run_name": "maintidoc_retrieval"})]


def test_each_invocation_uses_fresh_scope_and_groups(wired):
    calls, embed, _ = wired
    retrieve = deps.make_retrieve_fn(None, embed)
    assert {e.document_id for e in retrieve("q", ["first"], document_ids=["A"])} == {"A"}
    assert {e.document_id for e in retrieve("q", ["second"], document_ids=["B"])} == {"B"}
    assert [c[2:] for c in calls if c[0] == "expand"] == [
        (["first"], {"document_ids": ("A",)}), (["second"], {"document_ids": ("B",)})]


def test_real_index_scope_and_acl_through_chain(isolated_index_conn):
    """Uses only the dedicated test DB and synthetic rows, rolled back by fixture."""
    import numpy as np

    conn = isolated_index_conn
    for doc, group in [("LC-A", "maintenance"), ("LC-B", "restricted")]:
        conn.execute("INSERT INTO documents (document_id, revision, sha256) VALUES (%s,'1',%s)", (doc, doc))
        pk = conn.execute("INSERT INTO elements (document_id,revision,element_id,page,modality,text,acl_groups) "
                          "VALUES (%s,'1','shared',1,'text','port capacity',%s) RETURNING id", (doc, [group])).fetchone()[0]
        conn.execute("INSERT INTO text_embeddings (element_pk,embedding) VALUES (%s,%s)",
                     (pk, np.ones(384, dtype=np.float32)))
    retrieve = deps.make_retrieve_fn(conn, lambda texts: np.ones((len(texts), 384), dtype=np.float32))
    assert retrieve("port capacity", ["maintenance"], document_ids=["LC-B"]) == []
    assert [(e.document_id, e.element_id) for e in retrieve("port capacity", ["maintenance", "restricted"],
            document_ids=["LC-A", "LC-B"])] == [("LC-A", "shared"), ("LC-B", "shared")]
    assert [(e.document_id, e.element_id) for e in retrieve("port capacity", ["maintenance"],
            document_ids=["LC-A", "LC-B"])] == [("LC-A", "shared")]



def test_langgraph_adaptive_queries_execute_chain_with_the_selected_scope(wired):
    from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
    from MantiClone.generation.schema import AnswerOut, Citation
    from MantiClone.retrieval.scope import PRIMARY, route_documents

    calls, embed, _ = wired
    def synthesize(question, evidence, observations, feedback):
        assert evidence and all(e.document_id == PRIMARY for e in evidence)
        return AnswerOut(status="answered", answer="Fixture answer.", citations=[
            Citation(document_id=evidence[0].document_id, page=evidence[0].page, element_id=evidence[0].element_id)])
    graph = build_graph(Deps(deps.make_retrieve_fn(None, embed), synthesize, document_router=route_documents),
                        AgentConfig(adaptive_retrieval=True))
    result = run_agent(graph, "Compare the system status LED and port status LEDs in a table.",
                       {"id": "operator", "groups": ["maintenance"]}, manual_id=PRIMARY)
    assert result["final"].status == "answered" and result["llm_calls"] == 1
    assert len(result["retrieval_queries"]) == 3
    assert sum(c[0] == "encode" for c in calls) == 3
    assert all(c[4] == (PRIMARY,) and c[3] == ["maintenance"] for c in calls if c[0] in ("dense", "fts"))
    assert sum(c[0] == "expand" for c in calls) == 3
