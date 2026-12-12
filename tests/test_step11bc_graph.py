"""Local project integration: no providers, no real SQL, no model calls."""
from types import SimpleNamespace as NS
import pytest
from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.agent.app_support import list_manuals, ticket_document, draft_for
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.retrieval.evidence import Evidence
from MantiClone.retrieval.scope import PRIMARY, SECONDARY, route_documents, select_manual

DOC = "PDF-" + "A"*24
USER = {"id": "tech-1", "groups": ["maintenance"]}


def test_new_scope_explicit_only():
    route = route_documents("What is the power connector?")
    assert route.document_ids == (PRIMARY,)
    assert select_manual(route, DOC).document_ids == (DOC,)
    assert select_manual(route, "PDF-fake").conflict
    assert select_manual(route_documents("G620 ports"), DOC).conflict


def test_catalog_includes_only_known_and_valid_upload_ids():
    calls = []
    def execute(sql, args):
        calls.append((sql,args))
        return NS(fetchall=lambda: [(DOC,"New.pdf"), ("unknown","Unknown.pdf"), (PRIMARY,"Brocade.pdf")])
    assert list(list_manuals(NS(execute=execute), USER["groups"])) == [PRIMARY,DOC]
    assert "e.acl_groups && %s::text[]" in calls[0][0]
    assert "uploaded_pdf" in calls[0][0]
    assert calls[0][1] == ([PRIMARY,SECONDARY], USER["groups"])


def test_upload_scoped_retrieval_without_classifier_or_mcp():
    ev = Evidence("p1-s1", DOC, "1", 1, "text", "Type C14 connector.", None,None,[],"retrieved #1")
    other = Evidence("p13-s1", PRIMARY, "1", 13, "text", "Unrelated.",None,None,[],"retrieved #1")
    def retrieve(q, groups, *, document_ids):
        assert document_ids == [DOC] and groups == USER["groups"]
        return [ev,other]
    def synth(q, evidence, *_):
        assert [e.document_id for e in evidence] == [DOC]
        return AnswerOut(answer=ev.text,status="answered",citations=[Citation(document_id=DOC,page=1,element_id=ev.element_id)])
    def never(*a, **kw): pytest.fail("unexpected classifier or MCP call")
    graph = build_graph(Deps(retrieve,synth,document_router=route_documents,semantic_classifier=never,fetch_tickets=never), AgentConfig(max_retries=0))
    out = run_agent(graph,"What is the connector?",USER,manual_id=DOC)
    assert out["final"].status == "answered" and out["semantic_status"] == "not_applicable"
    assert out["semantic_reason"] == "uploaded_manual" and "semantic_route" not in out["trace"]
    result = {"out":out,"request_id":"r1","question":"What is the connector?"}
    assert ticket_document(result, USER) is None and draft_for(result,USER) is None
    assert run_agent(graph,"AL-03",USER,manual_id=DOC)["final"].status == "escalate"
