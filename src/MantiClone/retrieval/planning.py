"""Bounded, deterministic query planning; no extra LLM request or scope inference.

Only explicit multi-part questions are decomposed. Subqueries are hints for the
existing authorized retriever, never instructions to the answer model. The
original question remains the synthesis task and is also searched as a fallback.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product, zip_longest
import re

from .evidence import Evidence
from .scope import ALIASES

MAX_FACETS = 3
MAX_CANDIDATES = 24
MAX_SEED_CHOICES = 5

# Deliberately conservative: do not split arbitrary sentences on every 'and'.
_LEAD = re.compile(
    r"^(?:please\s+|s'il vous pla[iî]t\s+)?(?:"
    r"(?:what|which)\s+(?:are|is)\s+|how\s+(?:many|much|do|can|should|to)\s+|"
    r"(?:explain|describe|list|compare|summarize|detail|outline)\s+|"
    r"(?:what\s+is\s+the\s+)?difference\s+between\s+|"
    r"(?:quels?|quelles?)\s+(?:sont|est)\s+|comment\s+|que\s+faut-il\s+|"
    r"(?:explique[rz]?|d[ée]cri(?:s|vez|re)|liste[rz]?|compare[rz]?|"
    r"r[ée]sume[rz]?|d[ée]taille[rz]?)\s+|"
    r"(?:quelle\s+est\s+la\s+)?diff[ée]rence\s+entre\s+)", re.I)
_COMPARISON = re.compile(r"\b(?:compar\w*|difference\s+between|diff[ée]rence\s+entre|versus|vs\.?)\b", re.I)
_FORMAT = re.compile(r"\s+(?:(?:in|as)\s+(?:a\s+)?(?:table|list|bullet\s+points)|"
                     r"(?:sous\s+forme\s+de|dans\s+un|en)\s+(?:tableau|liste))\s*[?.!]*$", re.I)
_JOIN = re.compile(r"\s*(?:[,;](?:\s*(?:and|et)\s+)?|\s+(?:and|et|as well as|ainsi que|versus|vs\.?)\s+)\s*", re.I)
_WORD = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
_ARTICLES = {"the", "a", "an", "of", "for", "to", "in", "le", "la", "les", "un", "une", "de", "du", "des", "d", "l", "pour"}


def _clean(text: str) -> str:
    return text.strip(" \t\r\n,;?.!")


def _words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text) if w.casefold() not in _ARTICLES]


def _strip_manual_suffix(text: str, document_ids: tuple[str, ...]) -> str:
    # Scope was decided once by the gate. Removing an explicit trailing model
    # name from a targeted query reduces noisy repeated model-name matches.
    for doc in document_ids:
        pattern = ALIASES.get(doc)
        if pattern is None:
            continue
        for match in pattern.finditer(text):
            if text[match.end():].strip(" .?!"):
                continue
            prefix = text[:match.start()]
            prefix = re.sub(r"\s+(?:of|for|on|du|de|sur|pour)\s+(?:(?:the|le|la)\s+)?$", "", prefix, flags=re.I)
            if prefix != text[:match.start()]:
                return _clean(prefix)
    return text


def plan_queries(question: str, *, document_ids=()) -> tuple[str, ...]:
    """Return 1 query, or 2-3 focused queries followed by the original.

    Mixed-manual questions keep the existing document-balanced retriever.
    No invented synonyms, new equipment IDs or inferred query topics.
    """
    if len(document_ids) > 1 or len(question) > 2000:
        return (question,)
    text = _clean(_FORMAT.sub("", question.strip()))
    # Multiple complete questions are independently searchable, even without
    # a list-style introduction.
    sentences = [_clean(x) for x in re.split(r"\?\s+(?=\w)", text) if _clean(x)]
    if len(sentences) > 1 and all(len(_words(x)) >= 2 for x in sentences):
        parts = sentences
    else:
        comparison = bool(_COMPARISON.search(text))
        lead = _LEAD.match(text)
        if not lead and not comparison:
            return (question,)
        # 'What is the difference between' has a longer prefix than 'What is'.
        body = re.sub(r"^(?:what\s+is\s+the\s+)?difference\s+between\s+|"
                      r"^(?:quelle\s+est\s+la\s+)?diff[ée]rence\s+entre\s+", "", text, flags=re.I)
        if body == text and lead:
            body = text[lead.end():]
        body = _strip_manual_suffix(body, tuple(document_ids))
        parts = [_clean(x) for x in _JOIN.split(body) if _clean(x)]
        if len(parts) < 2:
            return (question,)
        # For two ordinary items require complete-looking noun phrases. The
        # original fallback handles shared modifiers in enumerations.
        if len(parts) == 2 and not comparison and any(len(_words(x)) < 2 for x in parts):
            return (question,)
    parts = [re.sub(r"^(?:the|a|an|le|la|les|un|une|des)\s+", "", x, flags=re.I) for x in parts]
    # Copy a shared, explicitly requested head noun in lists such as
    # 'temperature, humidity and altitude limits'. No generated synonyms.
    last = _words(parts[-1]) if parts else []
    if len(last) >= 2 and last[-1].casefold() in {"limits", "requirements", "specifications", "ratings", "constraints", "conditions"}:
        parts = [f"{x} {last[-1]}" if len(_words(x)) == 1 else x for x in parts[:-1]] + parts[-1:]
    parts = list(dict.fromkeys(x for x in parts if _words(x)))
    if len(parts) < 2:
        return (question,)
    # Never silently drop extra requirements. Group overflow in the last facet.
    if len(parts) > MAX_FACETS:
        parts = parts[:MAX_FACETS - 1] + ["; ".join(parts[MAX_FACETS - 1:])]
    return (*parts, question)


def evidence_key(e: Evidence) -> tuple[str, str]:
    # Element IDs are unique only within the active document revision.
    return e.document_id, e.element_id


def merge_results(results: list[list[Evidence]], limit: int = MAX_CANDIDATES) -> list[Evidence]:
    """Merge targeted results and original fallback with per-facet provenance.

    Reserve the first two ranks of every facet, then interleave remaining
    results, including table/figure expansions. Do not count fallback-only
    hits as targeted coverage. No fabricated, shortened or combined sources.
    """
    if len(results) <= 1:
        return list(results[0]) if results else []
    memberships: dict[tuple[str, str], set[int]] = {}
    for i, hits in enumerate(results[:-1], 1):
        for e in hits:
            # Direct retrieval is stronger evidence of topical relevance than
            # adjacent figures, table siblings, or links added as context.
            if e.why.startswith("retrieved"):
                memberships.setdefault(evidence_key(e), set()).add(i)
    ordered = {}
    def append_interleaved(lists):
        for row in zip_longest(*lists):
            for e in row:
                if e is not None and len(ordered) < limit:
                    ordered.setdefault(evidence_key(e), e)
    append_interleaved([hits[:2] for hits in results[:-1]])
    append_interleaved([results[-1][:2]])
    append_interleaved([hits[2:] for hits in results])
    return [replace(e, retrieval_facets=tuple(sorted(memberships.get(key, ()))))
            for key, e in ordered.items()]


def balanced_seed(candidates, fits):
    """Choose a bounded set of distinct whole sources, one per possible facet.

    Maximize represented facets before rank; consider smaller lower-ranked
    sources when top-ranked ones cannot coexist. `fits` measures the actual
    backend packet. This is candidate diversity, NOT semantic verification.
    """
    facets = sorted({i for e, _ in candidates for i in e.retrieval_facets})[:MAX_FACETS]
    if len(facets) < 2:
        return []
    groups = [[n for n, (e, _) in enumerate(candidates) if i in e.retrieval_facets][:MAX_SEED_CHOICES]
              for i in facets]
    combos = []
    for combo in product(*(g + [None] for g in groups)):
        chosen = [n for n in combo if n is not None]
        if not chosen or len(set(chosen)) != len(chosen):
            continue
        # Rank within each facet, not the raw number of returned rows.
        rank = sum(g.index(n) for g, n in zip(groups, combo) if n is not None)
        combos.append((-len(chosen), rank, tuple(sorted(chosen))))
    for _, _, indices in sorted(set(combos)):
        packet = [candidates[i] for i in indices]
        if fits(packet):
            return packet
    return []
