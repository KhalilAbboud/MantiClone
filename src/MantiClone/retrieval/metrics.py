"""Ranking metrics. `ranked` is a list of element_ids, best first; `gold` is a set of element_ids."""
import math


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return len(gold & set(ranked[:k])) / len(gold)

def hit_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return float(bool(gold & set(ranked[:k])))


def mrr_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    for rank, eid in enumerate(ranked[:k], 1):
        if eid in gold:
            return 1 / rank
    return 0.0


def ndcg_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """Binary relevance: DCG of the ranking over the DCG of the ideal one."""
    dcg = sum(1 / math.log2(rank + 1) for rank, eid in enumerate(ranked[:k], 1) if eid in gold)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0


def first_gold_rank(ranked: list[str], gold: set[str]) -> int | None:
    return next((rank for rank, eid in enumerate(ranked, 1) if eid in gold), None)
