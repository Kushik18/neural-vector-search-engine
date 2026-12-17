"""
Ranking metrics with binary relevance.

`rel` is a list of 0/1 flags for one query's results, in rank order.
"""

import numpy as np


def precision_at_k(rel: list[int], k: int) -> float:
    """Fraction of the top-k results that are relevant."""
    if k <= 0:
        return 0.0
    return sum(rel[:k]) / k


def reciprocal_rank(rel: list[int]) -> float:
    """1 / rank of the first relevant result, 0 if none."""
    for i, r in enumerate(rel):
        if r:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(rel: list[int], k: int, n_relevant: int) -> float:
    """Normalised DCG: 1.0 means every slot that could hold a relevant item does."""
    ideal_hits = min(k, n_relevant)
    if ideal_hits == 0:
        return 0.0
    gains = np.asarray(rel[:k], dtype=float)
    dcg = (gains / np.log2(np.arange(2, len(gains) + 2))).sum()
    idcg = (1.0 / np.log2(np.arange(2, ideal_hits + 2))).sum()
    return float(dcg / idcg)
