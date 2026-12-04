"""Real retrieval dependencies. Scope is applied in SQL before every ranking."""
from itertools import zip_longest

from MantiClone.retrieval.evidence import select_evidence
from MantiClone.retrieval.search import dense_keys, fulltext_keys, image_keys, rrf


def make_retrieve_fn(conn, embed, clip_text=None):
    """Hybrid retrieval with optional document scope; ACL applies to all modalities."""

    def retrieve(question: str, groups: list[str], *, document_ids=None):
        if document_ids is not None:
            document_ids = tuple(dict.fromkeys(document_ids))
            if not document_ids:
                return []
        vec = embed(["query: " + question])[0]
        image_vec = clip_text([question])[0] if clip_text is not None else None

        def rank(scope=None):
            kw = {} if scope is None else {"document_ids": scope}
            lists = [dense_keys(conn, vec, 10, groups, **kw), fulltext_keys(conn, question, 10, groups, **kw)]
            if image_vec is not None:
                lists.append(image_keys(conn, image_vec, 10, groups, **kw))
            return rrf(lists)[:10]

        if document_ids is None:
            return select_evidence(conn, rank(), groups=groups)
        # Each explicitly requested manual gets its own candidate pool. Interleave
        # before selecting top-k so a large manual cannot crowd out a small one.
        rankings = [rank((doc,)) for doc in document_ids]
        ranked = [key for row in zip_longest(*rankings) for key in row if key is not None][:10]
        return select_evidence(conn, ranked, groups=groups, document_ids=document_ids)

    return retrieve
