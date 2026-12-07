"""Explicit local retrieval ablations and their fingerprinted configuration."""
import os

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def retrieval_profile():
    """Ablation switch; never silently switch profiles or download a model by default."""
    profile = os.environ.get("MAINTIDOC_RETRIEVAL_PROFILE", "baseline").strip().lower()
    if profile not in {"baseline", "wide", "rerank"}:
        raise ValueError("MAINTIDOC_RETRIEVAL_PROFILE must be baseline, wide or rerank")
    return profile


def retrieval_manifest():
    profile = retrieval_profile()
    return {"profile": profile, "rank_depth": 10 if profile == "baseline" else 20,
            "direct_hits": 5 if profile == "baseline" else 8,
            "english_stopwords": profile != "baseline",
            "reranker": RERANK_MODEL if profile == "rerank" else None,
            "reranker_pool": 32 if profile == "rerank" else None}


