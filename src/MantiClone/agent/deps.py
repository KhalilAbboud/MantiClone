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


def _make_retrieval_chain(conn, embed, clip_text=None) -> RunnableSequence:
    """Construct actual LCEL stages; only the original authorization reaches SQL."""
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
            lists = [dense_keys(conn, encoded.vector, 10, request.groups, **kw),
                     fulltext_keys(conn, request.question, 10, request.groups, **kw)]
            if encoded.image_vector is not None:
                lists.append(image_keys(conn, encoded.image_vector, 10, request.groups, **kw))
            return rrf(lists)[:10]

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
        return select_evidence(conn, ranked.keys, groups=request.groups, **kw)

    return (RunnableLambda(encode, name="encode_query")
            | RunnableLambda(rank_scoped, name="scoped_hybrid_rrf")
            | RunnableLambda(expand, name="expand_authorized_evidence"))


def make_retrieve_fn(conn, embed, clip_text=None):
    """Keep the graph's existing callable API, using the LCEL chain per query."""
    chain = _make_retrieval_chain(conn, embed, clip_text)

    def retrieve(question: str, groups: list[str], *, document_ids=None):
        scope = None if document_ids is None else tuple(dict.fromkeys(document_ids))
        if scope == () or not groups:
            return []
        request = RetrievalRequest(question, list(groups), scope)
        # Do not send question, vectors, ACLs or evidence to LangSmith, even if
        # tracing is enabled elsewhere. Explicitly detach inherited callbacks.
        with tracing_context(enabled=False, parent=False):
            return chain.invoke(request, config={"callbacks": [], "run_name": "maintidoc_retrieval"})

    return retrieve
