"""Real dependencies for the graph. `synthesize` (the model call) arrives with slice 2."""
from MantiClone.retrieval.evidence import select_evidence
from MantiClone.retrieval.search import dense_keys, fulltext_keys, image_keys, rrf


def make_retrieve_fn(conn, embed, clip_text=None):
    """dense + full-text (+ CLIP image search when clip_text is given) -> RRF -> evidence (top 5, linked elements,
    same-page figures), ACL-filtered."""

    def retrieve(question: str, groups: list[str]):
        vec = embed(["query: " + question])[0]
        lists = [dense_keys(conn, vec, 10, groups), fulltext_keys(conn, question, 10, groups)]
        if clip_text is not None:
            lists.append(image_keys(conn, clip_text([question])[0], 10, groups))
        ranked = rrf(lists)[:10]
        return select_evidence(conn, ranked, groups=groups)

    return retrieve
