"""Step 8A-8a: bounded retrieval ablations and source-coverage diagnostics."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from MantiClone.retrieval.profile import retrieval_profile, retrieval_manifest, RERANK_MODEL
from MantiClone.evaluation.coverage import fact_coverage, diagnose

ROOT = Path(__file__).resolve().parents[1]
A, B = "DOC-A", "DOC-B"


def test_default_profile_is_baseline(monkeypatch):
    monkeypatch.delenv("MAINTIDOC_RETRIEVAL_PROFILE", raising=False)
    assert retrieval_profile() == "baseline"
    assert retrieval_manifest() == {"profile":"baseline", "rank_depth":10, "direct_hits":5,
                                    "english_stopwords":False, "reranker":None, "reranker_pool":None}


@pytest.mark.parametrize("name,reranker", [("wide", None), ("rerank", RERANK_MODEL)])
def test_profile_manifest_records_the_experiment(monkeypatch, name, reranker):
    monkeypatch.setenv("MAINTIDOC_RETRIEVAL_PROFILE", name)
    cfg = retrieval_manifest()
    assert cfg["profile"] == name and cfg["rank_depth"] == 20 and cfg["direct_hits"] == 8
    assert cfg["english_stopwords"] and cfg["reranker"] == reranker


def test_invalid_profile_fails_closed(monkeypatch):
    monkeypatch.setenv("MAINTIDOC_RETRIEVAL_PROFILE", "automatic")
    with pytest.raises(ValueError, match="baseline, wide or rerank"):
        retrieval_profile()


@pytest.mark.parametrize("question,expected", [
    ("What are the nominal voltage and current ratings?", "nominal | voltage | current | ratings"),
    ("Describe the AL-07 code and the FC connection", "al-07 | code | fc | connection"),
    ("What should not be removed?", "not | removed"),
    ("Quelle est la capacité ?", "capacite"),
    ("What is it?", None),
])
def test_english_keyword_cleaning_preserves_technical_terms(question, expected):
    from MantiClone.retrieval.search import build_tsquery
    assert build_tsquery(question, english_stopwords=True) == expected


def test_legacy_fulltext_unchanged_and_scope_parameterized():
    from MantiClone.retrieval.search import build_tsquery, fulltext_keys
    assert build_tsquery("What is the capacity?") == "what | is | the | capacity"
    calls = []
    conn = NS(execute=lambda sql, params: calls.append((sql, params)) or NS(fetchall=lambda: []))
    fulltext_keys(conn, "What is the capacity?", 20, ["g"], document_ids=[A], english_stopwords=True)
    sql, params = calls[0]
    assert params == ("capacity", ["g"], [A], 20)
    assert sql.index("acl_groups") < sql.index("ORDER BY") and sql.index("document_id = ANY") < sql.index("ORDER BY")


def fixture_rows():
    return [(A,"same",1,"table_row","42 V",{"heading":"Voltage specifications", "header":["Parameter","Value"]}),
            (A,"cross",1,"text","Not requested",{}),
            (B,"same",2,"text","Other document",{}),
            (B,"cross",2,"text","Authorized other key",{})]


def test_scoped_passage_loading_uses_acl_and_exact_pairs():
    from MantiClone.retrieval.rerank import scoped_passages
    seen = []
    conn = NS(execute=lambda sql, params: seen.append((sql,params)) or NS(fetchall=fixture_rows))
    passages = scoped_passages(conn, [(A,"same"),(B,"cross")], ["maint"], document_ids=(A,B))
    assert set(passages) == {(A,"same"),(B,"cross")}
    assert passages[(A,"same")] == "Parameter | Value\nVoltage specifications\n42 V"
    assert "acl_groups && %s" in seen[0][0] and seen[0][1] == ([A,B],["cross","same"],["maint"])
    passages = scoped_passages(conn, [(A,"same"),(B,"cross")], ["maint"], document_ids=(A,))
    assert set(passages) == {(A,"same")}
    assert seen[-1][1][0] == [A]


@pytest.mark.parametrize("keys,groups,scope", [([], ["g"], None), ([(A,"x")], [], None),
    ([(A,"x")],["g"],()), ([(A,"x")],["g"],(B,))])
def test_empty_or_incompatible_scope_does_not_read_passages(keys,groups,scope):
    from MantiClone.retrieval.rerank import scoped_passages
    conn = NS(execute=lambda *a: pytest.fail("unnecessary SQL"))
    assert scoped_passages(conn, keys, groups, document_ids=scope) == {}


def test_rerank_promotes_a_lower_rank_and_never_scores_missing_or_duplicate_keys():
    from MantiClone.retrieval.rerank import rerank_scoped
    keys = [(A,"one"),(A,"missing"),(B,"one"),(A,"three"),(A,"one")]
    texts = {(A,"one"):"First",(B,"one"):"Best",(A,"three"):"Third",(B,"extra"):"Do not score"}
    def score(q, passages):
        assert q == "question" and passages == ["First","Best","Third"]
        return [0, 10, 0]
    assert rerank_scoped("question", keys, texts, score) == [(B,"one"),(A,"one"),(A,"three")]


@pytest.mark.parametrize("scores", [[],[1,2],[float("nan")],[float("inf")]])
def test_rerank_rejects_invalid_scores(scores):
    from MantiClone.retrieval.rerank import rerank_scoped
    with pytest.raises(ValueError, match="invalid reranker"):
        rerank_scoped("q", [(A,"x")], {(A,"x"):"passage"}, lambda *a: scores)


@pytest.fixture
def chain_wiring(monkeypatch):
    from MantiClone.agent import deps
    calls=[]
    def rank(kind):
        def inner(conn, value, k, groups, **kw):
            calls.append((kind,k,groups,kw))
            doc=kw.get("document_ids",(A,))[0]
            start=0 if kind=="dense" else 12
            return [(doc,f"e{i}") for i in range(start,start+k)]
        return inner
    monkeypatch.setattr(deps,"dense_keys",rank("dense"))
    monkeypatch.setattr(deps,"fulltext_keys",rank("fts"))
    def select(conn, ranked, *, groups, **kw):
        calls.append(("expand",ranked,groups,kw))
        return ranked[:kw.get("k",5)]
    monkeypatch.setattr(deps,"select_evidence",select)
    def passages(conn, pool, groups, *, document_ids):
        calls.append(("passages",pool,groups,document_ids))
        return {k:k[1] for k in pool}
    monkeypatch.setattr(deps,"scoped_passages",passages)
    def loader():
        calls.append(("load",))
        return lambda q, texts: [float(t[1:]) for t in texts]
    monkeypatch.setattr(deps,"default_reranker",loader)
    return deps,calls


@pytest.mark.parametrize("profile,depth,direct", [("baseline",10,5),("wide",20,8),("rerank",20,8)])
def test_real_chain_selects_profile_and_bounds_candidates(chain_wiring,monkeypatch,profile,depth,direct):
    deps,calls=chain_wiring
    monkeypatch.setenv("MAINTIDOC_RETRIEVAL_PROFILE",profile)
    retrieve=deps.make_retrieve_fn(None,lambda texts:[[0]])
    assert not calls
    result=retrieve("q",["g"],document_ids=[A])
    assert len(result)==direct and all(doc==A for doc,_ in result)
    assert calls[0]==("dense",depth,["g"],{"document_ids":(A,)})
    assert calls[1][0:3]==("fts",depth,["g"])
    assert calls[1][3].get("english_stopwords",False)==(profile!="baseline")
    assert len(calls[-1][1])<=10
    if profile=="rerank":
        assert len(calls[2][1])<=32 and calls[2][2:]==(["g"],(A,))
        assert calls[3]==("load",) and result[0]==(A,"e31")
        retrieve("q2",["g"],document_ids=[A])
        assert calls.count(("load",))==1
    else:
        assert all(c[0] not in {"load","passages"} for c in calls)


def test_reranker_keeps_per_manual_pools_and_balanced_expansion(chain_wiring,monkeypatch):
    deps,calls=chain_wiring
    monkeypatch.setenv("MAINTIDOC_RETRIEVAL_PROFILE","rerank")
    result=deps.make_retrieve_fn(None,lambda texts:[[0]])("compare",["g"],document_ids=[A,B])
    assert [doc for doc,_ in result]==[A,B]*4
    assert [c[3] for c in calls if c[0]=="passages"]==[(A,),(B,)]


def test_rerank_not_loaded_for_empty_scope_or_acl(chain_wiring,monkeypatch):
    deps,calls=chain_wiring
    monkeypatch.setenv("MAINTIDOC_RETRIEVAL_PROFILE","rerank")
    retrieve=deps.make_retrieve_fn(None,lambda t:pytest.fail("embed on denied request"))
    assert retrieve("q",["g"],document_ids=[])==[] and retrieve("q",[],document_ids=[A])==[]
    assert calls==[]


def test_rerank_failure_does_not_fall_back_to_rrf(chain_wiring,monkeypatch):
    deps,calls=chain_wiring
    monkeypatch.setenv("MAINTIDOC_RETRIEVAL_PROFILE","rerank")
    def fail():
        raise RuntimeError("model missing")
    monkeypatch.setattr(deps,"default_reranker",fail)
    retrieve=deps.make_retrieve_fn(None,lambda texts:[[0]])
    with pytest.raises(RuntimeError,match="model missing"):
        retrieve("q",["g"],document_ids=[A])
    assert all(c[0]!="expand" for c in calls)


def test_scope_is_frozen_per_invocation_profile(chain_wiring,monkeypatch):
    deps,calls=chain_wiring
    monkeypatch.setenv("MAINTIDOC_RETRIEVAL_PROFILE","wide")
    retrieve=deps.make_retrieve_fn(None,lambda t:[[0]])
    monkeypatch.setenv("MAINTIDOC_RETRIEVAL_PROFILE","baseline")
    assert len(retrieve("q",["g"],document_ids=[A]))==8


def test_real_index_scoped_passages_are_acl_safe(isolated_index_conn):
    from MantiClone.retrieval.rerank import scoped_passages
    conn=isolated_index_conn
    for doc,group in [(A,"maintenance"),(B,"restricted")]:
        conn.execute("INSERT INTO documents (document_id,revision,sha256) VALUES (%s,'1',%s)",(doc,doc))
        conn.execute("INSERT INTO elements (document_id,revision,element_id,page,modality,text,acl_groups) "
                     "VALUES (%s,'1','same',1,'text',%s,%s)",(doc,doc,[group]))
    keys=[(A,"same"),(B,"same")]
    assert set(scoped_passages(conn,keys,["maintenance"],document_ids=(A,B)))=={(A,"same")}
    assert scoped_passages(conn,keys,["maintenance"],document_ids=(B,))=={}
    assert set(scoped_passages(conn,keys,["maintenance","restricted"],document_ids=(A,B)))==set(keys)


def test_coverage_counts_reference_groups_not_individual_alternatives():
    groups=[[(A,"one"),(A,"alternative")],[(B,"one")]]
    assert fact_coverage([(A,"alternative"),(A,"alternative")],groups)==.5
    assert fact_coverage([(A,"one"),(B,"one")],groups)==1
    assert fact_coverage([],[]) is None


def test_diagnostics_partition_missing_fact_groups_without_semantic_claims():
    row={"kind":"graph","gold_groups":[[(A,"missing")],[(A,"unpacked")],[(A,"uncited")],[(A,"cited")]],
         "candidate_keys":[(A,"unpacked"),(A,"uncited"),(A,"cited")],
         "selected_keys":[(A,"uncited"),(A,"cited")],"citations":[{"document_id":A,"element_id":"cited"}]}
    assert diagnose(row)=={"candidate_coverage":.75,"packet_coverage":.5,"cited_coverage":.25,
                            "missing_candidates":[1],"missing_packet":[2],"missing_citations":[3]}


def test_offline_packet_diagnostics_do_not_invent_citation_measurements():
    row={"kind":"retrieval","gold_groups":[[(A,"x")]],"candidate_keys":[(A,"x")],"packed_keys":[]}
    assert diagnose(row)["missing_packet"]==[1] and diagnose(row)["cited_coverage"] is None
    assert diagnose({"kind":"retrieval","candidate_keys":[(A,"x")]}) is None


def test_simulated_packet_uses_exact_budget_and_never_generates():
    import yaml
    from MantiClone.agent.groq_compat import GroqBudget
    from MantiClone.retrieval.evidence import Evidence
    from MantiClone.evaluation.coverage import simulate_packet
    prompt=yaml.safe_load((ROOT/"prompts/answer_v4.yaml").read_text(encoding="utf-8"))
    evidence=[Evidence("huge",A,"1",1,"text","technical "*3000,None,None,[],"retrieved #1"),
              Evidence("small",A,"1",2,"text","rated voltage 24 V",None,None,[],"retrieved #2")]
    packed,error=simulate_packet("What is the voltage?",evidence,prompt,GroqBudget(3500,2000,6000))
    assert packed==[(A,"small")] and error is None
    assert simulate_packet("q",evidence,prompt,GroqBudget(100,2000,6000))==([],"PromptTooLong")


def test_report_preserves_all_case_aggregates_when_filtering_details(tmp_path):
    spec=importlib.util.spec_from_file_location("coverage_report",ROOT/"eval/analyze_coverage.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[{"id":"pass","category":"text","kind":"retrieval","difficulty":"simple","auto_pass":True,
           "gold_groups":[[(A,"x")]],"candidate_keys":[(A,"x")],"packed_keys":[(A,"x")]},
          {"id":"fail","category":"text","kind":"retrieval","difficulty":"simple","auto_pass":False,
           "gold_groups":[[(A,"x")]],"candidate_keys":[],"packed_keys":[]}]
    (tmp_path/"rows.jsonl").write_text("\n".join(map(json.dumps,rows)),encoding="utf-8")
    result=module.report(tmp_path,failures_only=True)
    assert result["cases"]==2 and result["by_difficulty"]["all"]["packet_coverage"]==.5
    assert [row["id"] for row in result["rows"]]==["fail"]
    with pytest.raises(FileNotFoundError):module.report(tmp_path/"missing")


def test_checkpoint_configuration_rejects_profile_changes(monkeypatch,tmp_path):
    from MantiClone.evaluation.benchmark import initialize_run
    cfg={"case_ids":["B01"],"retrieval_configuration":retrieval_manifest()}
    initialize_run(tmp_path/"run",cfg,False)
    monkeypatch.setenv("MAINTIDOC_RETRIEVAL_PROFILE","rerank")
    with pytest.raises(ValueError,match="resume refused"):
        initialize_run(tmp_path/"run",{**cfg,"retrieval_configuration":retrieval_manifest()},True)
