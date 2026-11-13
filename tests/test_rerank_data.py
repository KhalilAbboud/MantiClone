"""Reranker data: template questions, element-level split, no leakage from evaluation sets, no false negatives."""
import json

from MantiClone.retrieval import metrics as M
from MantiClone.retrieval.rerank_data import build_examples, generate_queries, load_excluded, split_of

HEADER = ["Code", "Etat", "Signification pour le simulateur", "Reponse documentaire"]


def test_ndcg():
    assert M.ndcg_at_k(["a", "b"], {"a"}, 5) == 1.0
    assert abs(M.ndcg_at_k(["x", "a"], {"a"}, 5) - 1 / 1.5849625007211562) < 1e-9
    assert M.ndcg_at_k(["x", "y"], {"a"}, 5) == 0.0
    assert M.ndcg_at_k(["a", "b", "c"], {"a", "b"}, 5) == 1.0  # both gold first = ideal
    assert M.ndcg_at_k(["a"], {"a", "b"}, 5) < 1.0


def test_table_row_queries_are_varied_and_capped():
    qs = generate_queries("AL-01", "table_row", "AL-01 | Orange | Chemin FC degrade | Verifier DIAG-FC-01 et FIG-02",
                          {"header": HEADER})
    assert len(qs) == 4 and qs[0]["query"] == "Que signifie AL-01 ?"
    assert {q["template"] for q in qs} == {"term", "reverse", "column"}
    assert all(q["probe"] for q in qs) and len({q["query"] for q in qs}) == 4


def test_figures_sections_and_unusable_elements():
    fig = generate_queries("FIG-05", "figure", "FIG-05 : circuit documentaire de traitement d'une alerte", {})
    assert [q["template"] for q in fig] == ["figure", "figure_caption"]
    sec = generate_queries("p6-s1", "text", "5. Workflow de maintenance et securite\nProcedure standard", None)
    assert sec[0]["query"] == "Que dit le manuel sur « 5. Workflow de maintenance et securite » ?"
    assert generate_queries("x", "text", "", None) == [] and generate_queries("x", "table_row", "seul", {}) == []


def test_split_is_stable_and_roughly_70_10_20():
    assert split_of("D", "e1") == split_of("D", "e1")
    counts = {"train": 0, "val": 0, "test": 0}
    for i in range(1000):
        counts[split_of("D", f"e{i}")] += 1
    assert 620 < counts["train"] < 780 and 60 < counts["val"] < 140 and 140 < counts["test"] < 260


def test_excluded_ids_come_from_every_eval_set(tmp_path):
    (tmp_path / "qa_set.jsonl").write_text(json.dumps({"id": "Q", "question": "q", "gold": ["FIG-01"]}) + "\n")
    (tmp_path / "heldout_set.jsonl").write_text(json.dumps({"id": "H", "cite_any": ["AL-04"]}) + "\n\n")
    assert load_excluded(tmp_path) == {"FIG-01", "AL-04"}


def test_examples_skip_excluded_elements_and_drop_false_negatives():
    els = [{"element_id": "AL-01", "document_id": "D", "modality": "table_row", "meta": {"header": HEADER},
            "text": "AL-01 | Orange | Chemin FC degrade | Verifier DIAG-FC-01", "links": ["FIG-02"]},
           {"element_id": "AL-02", "document_id": "D", "modality": "table_row", "meta": {"header": HEADER},
            "text": "AL-02 | Orange | Disque en pre-alerte | Consulter FIG-03", "links": []}]
    texts = {"AL-01": "AL-01 Chemin FC degrade", "AL-02": "AL-02 Disque en pre-alerte", "FIG-02": "schema chemins",
             "T1": "ticket mentionnant AL-01 sur fabric A", "N1": "annexe index", "N2": "capacite libre", "N3": "zoning"}
    cands = lambda q: ["AL-01", "AL-02", "FIG-02", "T1", "N1", "N2", "N3"]  # noqa: E731
    ex = build_examples(els, cands, texts, excluded={"AL-02"})
    assert ex and {e["element_id"] for e in ex} == {"AL-01"}  # AL-02 is an evaluation gold: never a positive
    for e in ex:
        negs = [n["id"] for n in e["negatives"]]
        assert "AL-01" not in negs and "FIG-02" not in negs  # the positive itself and its linked element
        if e["template"] in ("term", "column"):
            assert "T1" not in negs  # mentions the same code: a likely false negative
        assert len(negs) >= 2 and e["split"] in ("train", "val", "test")
