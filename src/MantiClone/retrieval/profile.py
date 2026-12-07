"""Explicit local retrieval ablations and their fingerprinted configuration."""
import os
import re
import unicodedata

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
ADAPTIVE_RULE = "documentary-complex-v1"
COMPLEX_POLICY = "coverage-compact-review-v1"


def retrieval_profile():
    """Ablation switch; never silently switch profiles or download a model by default."""
    profile = os.environ.get("MAINTIDOC_RETRIEVAL_PROFILE", "baseline").strip().lower()
    if profile not in {"baseline", "wide", "rerank", "adaptive"}:
        raise ValueError("MAINTIDOC_RETRIEVAL_PROFILE must be baseline, wide or rerank, or adaptive")
    return profile


def complex_answer_enabled():
    value = os.environ.get("MAINTIDOC_COMPLEX_ANSWER", "0")
    if value not in {"0", "1"}:
        raise ValueError("MAINTIDOC_COMPLEX_ANSWER must be 0 or 1")
    return value == "1"


def complex_question(question):
    """Conservative bilingual heuristic, not a benchmark difficulty classifier.

    No gold labels, reference answers, case IDs, or model calls. Short factual
    comparisons normally use wide retrieval; broad documentary tasks or multiple
    explicit requests can justify the extra CPU work.
    """
    text = "".join(c for c in unicodedata.normalize("NFKD", question.casefold())
                   if not unicodedata.combining(c))
    words = re.findall(r"\b[\w-]+\b", text)
    if len(words) < 8 or len(question) > 2000:
        return False
    if text.count("?") > 1 or re.search(
            r"\b(?:and|et|then|puis)\s+(?:what|why|how|which|explain|describe|identify|summarize|compare|"
            r"comment|pourquoi|quels?|quelles?|explique[rz]?|decri[rv]ez|precise[rz]?)\b", text):
        return True
    broad = re.search(r"\b(?:requirements?|constraints?|precautions?|restrictions?|compatibility|"
                      r"provisions?|workflow|procedures?|diagnostics?|process|specifications?|exigences?|contraintes?|"
                      r"compatibilite|conditions?|controle[s]?|etapes?|procedure[s]?)\b", text)
    connectors = len(re.findall(r"[,;]|\b(?:and|et|including|ainsi que|as well as|avec)\b", text))
    return bool((broad and len(words) >= 12 and (connectors >= 1 or
                     re.search(r"\b(?:from|depuis|de)\b.+\b(?:until|jusqu|to)\b", text)))
                or (len(words) >= 18 and connectors >= 2)
                or (len(words) >= 18 and re.search(r"[.?!]\s+\w", text)))


def resolve_profile(profile, question, *, has_image=False, observations=None):
    if profile != "adaptive":
        return profile
    # Photo and incident paths retain the fast wide search; safety decisions
    # are still made by the existing graph, before this policy is consulted.
    if has_image or observations:
        return "wide"
    return "rerank" if complex_question(question) else "wide"


def retrieval_manifest():
    profile = retrieval_profile()
    manifest = {"profile": profile, "rank_depth": 10 if profile == "baseline" else 20,
                "direct_hits": 5 if profile == "baseline" else 8,
                "english_stopwords": profile != "baseline",
                "reranker": RERANK_MODEL if profile in {"rerank", "adaptive"} else None,
                "reranker_pool": 32 if profile in {"rerank", "adaptive"} else None}
    if profile == "adaptive":
        manifest["adaptive_rule"] = ADAPTIVE_RULE
    if complex_answer_enabled():
        manifest["complex_answer_policy"] = COMPLEX_POLICY
    return manifest
