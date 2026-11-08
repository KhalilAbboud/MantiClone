"""Why is an expected element not retrieved?  Usage: python scripts/diagnose.py "question" ELEMENT_ID"""
import sys

from MantiClone.ingest.extract import Element
from MantiClone.ingest.load import connect, default_embedder, embedding_input
from MantiClone.retrieval.search import build_tsquery, dense, normalize


def main(question: str, target: str, embed=None):
    embed = embed or default_embedder()
    q = embed(["query: " + question])[0]
    with connect() as conn:
        ranked = dense(conn, q, 100)
        rank = ranked.index(target) + 1 if target in ranked else None
        target_cos = conn.execute(
            "SELECT 1 - (t.embedding <=> %s) FROM text_embeddings t JOIN elements e ON e.id=t.element_pk "
            "WHERE e.element_id=%s", (q, target)).fetchone()[0]
        top = conn.execute(
            "SELECT e.element_id, 1 - (t.embedding <=> %s) FROM text_embeddings t JOIN elements e ON e.id=t.element_pk "
            "ORDER BY t.embedding <=> %s LIMIT 5", (q, q)).fetchall()
        eid, page, modality, text, meta = conn.execute(
            "SELECT element_id, page, modality, text, meta FROM elements WHERE element_id=%s", (target,)).fetchone()

    print(f"question: {question}\ntarget: {target} (p{page}, {modality}) | dense rank: {rank or '>100'} | cosine: {target_cos:.3f}")
    print("top 5 dense:", ", ".join(f"{e} {s:.3f}" for e, s in top))

    desc = meta.get("vlm_description")
    print("\n--- caption/text:\n" + text)
    print("\n--- vlm_description:\n" + (desc or "(none)"))

    haystack = normalize(text + " " + (desc or ""))
    tokens = (build_tsquery(question) or "").split(" | ")
    print("\nquestion words found in caption+description:", {t: t in haystack for t in tokens})

    if desc:  # does mixing caption and description dilute the match?
        variants = {"caption only": text, "description only": desc, "caption + description (indexed)": None}
        print("\ncosine of the question against each variant of the passage:")
        for name, body in variants.items():
            e = Element(eid, page, modality, text, meta=meta)
            if body is not None:
                e = Element(eid, page, modality, body, meta={k: v for k, v in meta.items() if k != "vlm_description"})
            print(f"  {name:<34} {float(q @ embed([embedding_input(e)])[0]):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
