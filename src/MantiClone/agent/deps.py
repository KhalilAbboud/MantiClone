"""LangChain retrieval chain used by the LangGraph agent.

The three sequential stages preserve the existing pgvector/FTS/CLIP ranking,
document isolation, and Evidence objects. No model call or ticket tool is
introduced here. In particular, do not parallelize SQL operations on the shared
connection or attach external tracing callbacks to this private evidence path.
"""
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any

from langchain_core.runnables import RunnableLambda, RunnableSequence
from langsmith import tracing_context

from MantiClone.retrieval.evidence import Evidence, select_evidence
from MantiClone.retrieval.search import dense_keys, fulltext_keys, image_keys, rrf
from MantiClone.retrieval.rerank import default_reranker, rerank_scoped, scoped_passages
from MantiClone.retrieval.profile import retrieval_profile, resolve_profile


@dataclass(frozen=True)
class RetrievalRequest:
    question: str
    groups: list[str]
    document_ids: tuple[str, ...] | None


@dataclass(frozen=True)
class EncodedQuery:
    request: RetrievalRequest
    vector: Any
    image_vector: Any = None


@dataclass(frozen=True)
class RankedQuery:
    request: RetrievalRequest
    keys: list[tuple[str, str]]


def _make_retrieval_chain(conn, embed, clip_text=None, *, profile="baseline", score_fn=None) -> RunnableSequence:
    """Construct actual LCEL stages; only the original authorization reaches SQL."""
    if profile not in {"baseline", "wide", "rerank"}:
        raise ValueError("unknown retrieval profile")
    if profile == "rerank" and score_fn is None:
        raise ValueError("rerank profile requires a local scorer")
    depth = 10 if profile == "baseline" else 20

    def encode(request: RetrievalRequest) -> EncodedQuery:
        if request.document_ids == () or not request.groups:
            return EncodedQuery(request, None)
        vec = embed(["query: " + request.question])[0]
        image_vec = clip_text([request.question])[0] if clip_text is not None else None
        return EncodedQuery(request, vec, image_vec)

    def rank_scoped(encoded: EncodedQuery) -> RankedQuery:
        request = encoded.request
        if request.document_ids == () or not request.groups:
            return RankedQuery(request, [])

        def rank(scope=None):
            kw = {} if scope is None else {"document_ids": scope}
            fts_kw = {} if profile == "baseline" else {"english_stopwords": True}
            lists = [dense_keys(conn, encoded.vector, depth, request.groups, **kw),
                     fulltext_keys(conn, request.question, depth, request.groups, **kw, **fts_kw)]
            if encoded.image_vector is not None:
                lists.append(image_keys(conn, encoded.image_vector, depth, request.groups, **kw))
            pool = rrf(lists)
            if profile == "rerank":
                pool = pool[:32]
                passages = scoped_passages(conn, pool, request.groups, document_ids=scope)
                return rerank_scoped(request.question, pool, passages, score_fn, top_n=10)
            return pool[:10]

        if request.document_ids is None:
            return RankedQuery(request, rank())
        # Each requested manual keeps its own candidate pool and a fair share.
        rankings = [rank((doc,)) for doc in request.document_ids]
        ranked = [key for row in zip_longest(*rankings) for key in row if key is not None][:10]
        return RankedQuery(request, ranked)

    def expand(ranked: RankedQuery) -> list[Evidence]:
        request = ranked.request
        if not ranked.keys or not request.groups or request.document_ids == ():
            return []
        kw = {} if request.document_ids is None else {"document_ids": request.document_ids}
        expansion = {} if profile == "baseline" else {"k": 8, "max_items": 12}
        return select_evidence(conn, ranked.keys, groups=request.groups, **kw, **expansion)

    return (RunnableLambda(encode, name="encode_query")
            | RunnableLambda(rank_scoped, name="scoped_hybrid_rrf")
            | RunnableLambda(expand, name="expand_authorized_evidence"))


def make_retrieve_fn(conn, embed, clip_text=None):
    """Keep the graph's existing callable API, using the LCEL chain per query."""
    profile = retrieval_profile()
    # Lazily load the cross-encoder on the first authorized search only.
    # A download/score failure is an error, not an unrecorded downgrade.
    scorer = None

    def score(question, passages):
        nonlocal scorer
        if scorer is None:
            scorer = default_reranker()
        return scorer(question, passages)

    def bound(selected):
        chain = _make_retrieval_chain(conn, embed, clip_text, profile=selected,
                                      score_fn=score if selected == "rerank" else None)

        def retrieve(question: str, groups: list[str], *, document_ids=None):
            scope = None if document_ids is None else tuple(dict.fromkeys(document_ids))
            if scope == () or not groups:
                return []
            request = RetrievalRequest(question, list(groups), scope)
            # Do not send question, vectors, ACLs or evidence to LangSmith.
            with tracing_context(enabled=False, parent=False):
                return chain.invoke(request, config={"callbacks": [], "run_name": "maintidoc_retrieval"})
        return retrieve

    if profile != "adaptive":
        return bound(profile)
    chains = {name: bound(name) for name in ("wide", "rerank")}

    def for_request(question, *, has_image=False, observations=None):
        selected = resolve_profile(profile, question, has_image=has_image, observations=observations)
        return selected, chains[selected]

    def retrieve(question, groups, *, document_ids=None):
        _, fn = for_request(question)
        return fn(question, groups, document_ids=document_ids)

    # The graph selects once using the original question, not each facet or
    # model-generated repair hint. Both chains share one lazy local scorer.
    retrieve.for_request = for_request
    return retrieve
