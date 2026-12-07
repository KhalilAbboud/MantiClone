"""Offline fact-reference coverage diagnostics. Never used to rank or generate answers."""
from __future__ import annotations


def fact_coverage(keys, gold_groups):
    """Fraction of reference-fact groups with at least one document-qualified hit."""
    have = {tuple(k) for k in keys}
    if not gold_groups:
        return None
    return sum(bool(have & {tuple(k) for k in group}) for group in gold_groups) / len(gold_groups)


def diagnose(row):
    """Partition missing reference groups into candidate, packing, or citation gaps.

    These are source-coverage proxies, not a semantic correctness judgment.
    Old retrieval-only runs lack gold groups; report unavailable rather than 0.
    """
    groups = row.get("gold_groups")
    candidate = row.get("candidate_keys")
    selected = row.get("packed_keys") if row.get("kind") == "retrieval" else row.get("selected_keys")
    cited = ([(c["document_id"], c["element_id"]) for c in row.get("citations", [])]
             if row.get("kind") == "graph" else None)
    if not groups or candidate is None:
        return None
    def hits(keys, group):
        return bool({tuple(k) for k in keys} & {tuple(k) for k in group})
    stages = {"missing_candidates": [], "missing_packet": [], "missing_citations": []}
    for i, group in enumerate(groups, 1):
        if not hits(candidate, group):
            stages["missing_candidates"].append(i)
        elif selected is not None and not hits(selected, group):
            stages["missing_packet"].append(i)
        elif cited is not None and selected is not None and not hits(cited, group):
            stages["missing_citations"].append(i)
    return {"candidate_coverage": fact_coverage(candidate, groups),
            "packet_coverage": fact_coverage(selected, groups) if selected is not None else None,
            "cited_coverage": fact_coverage(cited, groups) if cited is not None else None, **stages}


def simulate_packet(question, evidence, prompt, budget):
    """Reproduce initial text-only packing, without invoking a model.

    Gold is not an input to this function. The caller compares the returned
    keys to reference groups only after packing has completed.
    """
    from MantiClone.generation.synthesize import Synthesis, PromptTooLong

    class BudgetOnly:
        def groq_budget(self):
            return budget

    try:
        prepared = Synthesis(BudgetOnly(), "offline-packing", prompt).prepare(question, evidence, None, None)
    except PromptTooLong:
        return [], "PromptTooLong"
    return [(e.document_id, e.element_id) for e in prepared.evidence], None
