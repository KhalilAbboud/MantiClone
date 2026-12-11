"""Actual production graph integration tests, using offline model/DB doubles."""
from dataclasses import replace

import pytest
from MantiClone.agent.graph import AgentConfig, Deps, build_graph, run_agent
from MantiClone.retrieval.scope import PRIMARY as B, SECONDARY as S, route_documents
from MantiClone.generation.schema import AnswerOut, Citation
from MantiClone.retrieval.evidence import Evidence
from MantiClone.generation.claim_review import ClaimReview, ClaimVerdict, source_key
from providers.semantic_router import Decision

USER={"id":"tech","groups":["maintenance"]}
QUESTION="Le chemin fibre de HBA1 de la maquette pédagogique est dégradé, on fait quoi ?"


def dec(**kw):
    return replace(Decision("routed","incident",(S,),("chemin FC",),
                 "validated_classifier_output","semantic",True,.1,100,20),**kw)


def fixture(decision=None, *, enabled=True):
    events=[]
    evidence=Evidence("p3-s1",S,"1.1",3,"text","Vérifier l'état des chemins FC.",None,None,[],"retrieved #1")
    other=Evidence("p13-s1",B,"1",13,"text","Une information sans rapport.",None,None,[],"retrieved #1")
    def classifier(q,u,**kw):
        events.append(("route",q,u,kw))
        return decision or dec()
    def retrieve(q,groups,*,document_ids=None):
        events.append(("retrieve",q,groups,document_ids))
        return [evidence,other] if document_ids==[S] else [other]
    def synth(q,rows,obs,feedback):
        events.append(("synth",q,[r.document_id for r in rows]))
        if any(r.document_id==S for r in rows):
            return AnswerOut(status="answered",answer=evidence.text,citations=[Citation(document_id=S,page=3,element_id=evidence.element_id)])
        return AnswerOut(status="answered",answer=other.text,citations=[Citation(document_id=B,page=13,element_id=other.element_id)])
    def judge(q,draft,rows,**kw):
        events.append(("judge",q,[r.document_id for r in rows]))
        return ClaimReview(claims=[ClaimVerdict(claim=draft.answer,verdict="supported",sources=[source_key(rows[0])],reason="Supported")],missing=[])
    deps=Deps(retrieve,synth,document_router=route_documents,claim_judge=judge,
              semantic_classifier=classifier if enabled else None)
    return build_graph(deps,AgentConfig(timeout_s=60,max_llm_calls=6)),events


def test_three_stages_and_scoped_retrieval():
    graph,events=fixture()
    out=run_agent(graph,QUESTION,USER)
    assert out["final"].status=="answered" and out["document_ids"]==[S]
    assert out["llm_calls"]==3 and out["semantic_intent"]=="incident"
    assert [x[0] for x in events]==["route","retrieve","retrieve","synth","judge"]
    assert events[2][1]==QUESTION and all(e[3]==[S] and e[2]==USER["groups"] for e in events if e[0]=="retrieve")
    assert events[-2][2]==[S] and events[-1][2]==[S]
    assert "semantic_route" in out["trace"]


@pytest.mark.parametrize("status,final", [("clarify","needs_clarification"),("out_of_scope","insufficient_evidence"),
    ("denied","refused"),("failed","failed")])
def test_stops_do_not_synthesize(status,final):
    graph,events=fixture(dec(status=status,document_ids=(),search_terms=()))
    out=run_agent(graph,QUESTION,USER)
    assert out["final"].status==final and [x[0] for x in events]==["route"]


def test_critical_and_conflicting_scope_precede_router():
    graph,events=fixture()
    assert run_agent(graph,"Que signifie AL-03 ?",USER)["final"].status=="escalate"
    assert run_agent(graph,"Que signifie AL-01 ?",USER,manual_id=B)["final"].status=="needs_clarification"
    assert events==[]


def test_missing_groups_refuses_without_router():
    graph,events=fixture()
    assert run_agent(graph,QUESTION,{"id":"guest","groups":[]})["final"].status=="refused"
    assert events==[]


def test_legacy_path_does_not_call_router():
    graph,events=fixture(enabled=False)
    out=run_agent(graph,"Nombre de ports du Brocade G620 ?",USER)
    assert "semantic_route" not in out["trace"] and not any(e[0]=="route" for e in events)
