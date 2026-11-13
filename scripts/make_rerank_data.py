"""Builds reranker data from the loaded corpus -> data/rerank/{train,val,test}.jsonl and stats.json.
test.jsonl is in qa_set format (id, question, gold) so run_retrieval_eval.py can score it.
Usage: $env:PYTHONPATH="src"; uv run python scripts/make_rerank_data.py"""
import json
from collections import Counter
from pathlib import Path

from MantiClone.ingest.load import connect, default_embedder
from MantiClone.retrieval.rerank import passage_texts
from MantiClone.retrieval.rerank_data import build_examples, load_excluded
from MantiClone.retrieval.search import DEFAULT_GROUPS, dense, fulltext, rrf

OUT = Path("data/rerank")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    excluded = load_excluded(Path("eval"))
    with connect() as conn:
        rows = conn.execute("SELECT element_id, document_id, modality, text, meta, links FROM elements "
                            "WHERE acl_groups && %s ORDER BY id", (DEFAULT_GROUPS,)).fetchall()
        elements = [dict(zip(("element_id", "document_id", "modality", "text", "meta", "links"), r)) for r in rows]
        texts = passage_texts(conn, [e["element_id"] for e in elements])
        embed = default_embedder()

        def candidates(query: str) -> list[str]:
            vec = embed(["query: " + query])[0]
            return rrf([dense(conn, vec, 20), fulltext(conn, query, 20)])[:20]

        examples = build_examples(elements, candidates, texts, excluded)
    split = {"train": [], "val": [], "test": []}
    for ex in examples:
        split[ex["split"]].append(ex)
    for name in ("train", "val"):
        (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in split[name]),
                                           encoding="utf-8")
    test = [{"id": f"T{i:03d}", "question": e["query"], "gold": [e["element_id"]]} for i, e in enumerate(split["test"], 1)]
    (OUT / "test.jsonl").write_text("\n".join(json.dumps(t, ensure_ascii=False) for t in test), encoding="utf-8")
    stats = {"elements": len(elements), "excluded_as_eval_gold": len(excluded & {e["element_id"] for e in elements}),
             "examples": {k: len(v) for k, v in split.items()},
             "positives": {k: len({e["element_id"] for e in v}) for k, v in split.items()},
             "templates": dict(Counter(e["template"] for e in examples))}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    if len(split["train"]) < 100:
        print("WARNING: fewer than 100 training examples; expect the fine-tune to overfit or change nothing")


if __name__ == "__main__":
    main()
