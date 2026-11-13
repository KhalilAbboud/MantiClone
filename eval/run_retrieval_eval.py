"""Retrieval eval: dense vs full-text vs RRF (no reranker) vs reranker(s). Run from the repo root with PYTHONPATH=src.
Usage: python eval/run_retrieval_eval.py [--qa eval/qa_set.jsonl] [--ft models/reranker-ft]
  --qa data/rerank/test.jsonl scores the synthetic held-out ELEMENTS (never seen in fine-tuning)."""
import argparse
import json
from pathlib import Path

from MantiClone.ingest.load import connect, default_embedder
from MantiClone.retrieval import metrics as M
from MantiClone.retrieval.evidence import select_evidence
from MantiClone.retrieval.rerank import default_reranker, passage_texts, rerank
from MantiClone.retrieval.search import dense, fulltext, rrf

QA = Path(__file__).with_name("qa_set.jsonl")
DEPTH = 10  # results kept per method
CANDIDATES = 20  # pool handed to the reranker


def run(conn, embed, rerank_fn=None, qa_path=QA, extra_rerankers=None):
    qa = [json.loads(line) for line in Path(qa_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    rerankers = {"rerank": rerank_fn} if rerank_fn else {}
    rerankers.update(extra_rerankers or {})
    ranked = {"dense": {}, "fulltext": {}, "rrf": {}, **{name: {} for name in rerankers}}
    for q in qa:
        vec = embed(["query: " + q["question"]])[0]
        d, f = dense(conn, vec, DEPTH), fulltext(conn, q["question"], DEPTH)
        ranked["dense"][q["id"]], ranked["fulltext"][q["id"]] = d, f
        ranked["rrf"][q["id"]] = rrf([d, f])[:DEPTH]
        if rerankers:
            pool = rrf([dense(conn, vec, CANDIDATES), fulltext(conn, q["question"], CANDIDATES)])[:CANDIDATES]
            texts = passage_texts(conn, pool)
            for name, fn in rerankers.items():
                ranked[name][q["id"]] = rerank(q["question"], pool, texts, fn, DEPTH)

    print(f"{len(qa)} questions from {qa_path}")
    print(f"{'method':<10} {'Recall@5':>9} {'Hit@5':>7} {'MRR@10':>8} {'nDCG@5':>8}")
    for name, runs in ranked.items():
        gold = {q["id"]: set(q["gold"]) for q in qa}
        r = [M.recall_at_k(runs[i], gold[i], 5) for i in gold]
        h = [M.hit_at_k(runs[i], gold[i], 5) for i in gold]
        m = [M.mrr_at_k(runs[i], gold[i], 10) for i in gold]
        g = [M.ndcg_at_k(runs[i], gold[i], 5) for i in gold]
        n = len(qa)
        print(f"{name:<10} {sum(r)/n:>9.2f} {sum(h)/n:>7.2f} {sum(m)/n:>8.2f} {sum(g)/n:>8.2f}")

    if len(qa) <= 15:
        print("\nrank of the first relevant element per question (- = not in top 10)")
        print(f"{'':<7}" + "".join(f"{q['id']:>5}" for q in qa))
        for name, runs in ranked.items():
            cells = [M.first_gold_rank(runs[q["id"]], set(q["gold"])) for q in qa]
            print(f"{name[:7]:<7}" + "".join(f"{(c if c and c <= DEPTH else '-'):>5}" for c in cells))

        print("\nevidence handed to the answer step (rrf top 5 + linked elements + figures on the same page):")
        recalls, hits, sizes, lost = [], [], [], []
        for q in qa:
            ev = {e.element_id for e in select_evidence(conn, ranked["rrf"][q["id"]])}
            gold = set(q["gold"])
            recalls.append(len(gold & ev) / len(gold)), hits.append(float(bool(gold & ev))), sizes.append(len(ev))
            if gold - ev:
                lost.append(f"  {q['id']} missing {sorted(gold - ev)}")
        n = len(qa)
        print(f"evidence {sum(recalls)/n:>8.2f} {sum(hits)/n:>7.2f}   (avg {sum(sizes)/n:.1f} items)")
        print("\n".join(lost) or "  nothing missing")

        last = list(ranked)[-1]
        print(f"\nmisses at top 5 ({last}):")
        for q in qa:
            top = ranked[last][q["id"]][:5]
            if not set(q["gold"]) & set(top):
                print(f"  {q['id']} gold={q['gold']} got={top}")
    return ranked


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", default=str(QA))
    ap.add_argument("--ft", help="directory of a fine-tuned reranker; adds the row rerank_ft")
    args = ap.parse_args()
    with connect() as conn:
        run(conn, default_embedder(), default_reranker(),
            qa_path=args.qa, extra_rerankers={"rerank_ft": default_reranker(args.ft)} if args.ft else None)
