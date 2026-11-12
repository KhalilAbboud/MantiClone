"""Real dependencies for the graph. `synthesize` (the model call) arrives with slice 2."""
from MantiClone.retrieval.evidence import select_evidence
from MantiClone.retrieval.search import dense_keys, fulltext_keys, rrf


def make_retrieve_fn(conn, embed):
    """dense + full-text -> RRF -> evidence (top 5, linked elements, same-page figures), ACL-filtered."""

    def retrieve(question: str, groups: list[str]):
        vec = embed(["query: " + question])[0]
        ranked = rrf([dense_keys(conn, vec, 10, groups), fulltext_keys(conn, question, 10, groups)])[:10]
        return select_evidence(conn, ranked, groups=groups)

    return retrieve
