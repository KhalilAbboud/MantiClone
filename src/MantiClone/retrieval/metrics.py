"""Ranking metrics. `ranked` is a list of element_ids, best first; `gold` is a set of element_ids."""


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return len(gold & set(ranked[:k])) / len(gold)


def hit_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return float(bool(gold & set(ranked[:k])))


def mrr_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    for rank, eid in enumerate(ranked[:k], 1):
        if eid in gold:
            return 1 / rank
    return 0.0


def first_gold_rank(ranked: list[str], gold: set[str]) -> int | None:
    return next((rank for rank, eid in enumerate(ranked, 1) if eid in gold), None)
