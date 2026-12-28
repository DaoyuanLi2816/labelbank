"""Ranking metrics for closed-bank retrieval: MAP@K and Recall@K.

The MAP@K implementation keeps the exact semantics used to score the Eedi
competition (and Kaggle's reference metric): per-query average precision over
the top-K predictions, averaged across queries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

__all__ = ["apk", "mapk", "recall_at_k", "mrr_at_k", "ndcg_at_k", "evaluate_rankings"]


def apk(actual: Sequence, predicted: Sequence, k: int = 25) -> float:
    """Average precision at k for a single query.

    Args:
        actual: Relevant items for this query (order does not matter).
        predicted: Ranked predictions (order matters).
        k: Cutoff.

    Returns:
        AP@k. Predictions repeated earlier in the list are not credited twice.
    """
    if not actual:
        return 0.0

    if len(predicted) > k:
        predicted = predicted[:k]

    score = 0.0
    num_hits = 0.0

    for i, p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            num_hits += 1.0
            score += num_hits / (i + 1.0)

    return score / min(len(actual), k)


def mapk(actual: Sequence[Sequence], predicted: Sequence[Sequence], k: int = 25) -> float:
    """Mean average precision at k over a batch of queries."""
    return float(np.mean([apk(a, p, k) for a, p in zip(actual, predicted)]))


def recall_at_k(
    gold_ids: Sequence,
    ranked_ids: Sequence[Sequence],
    ks: Sequence[int] = (1, 10, 25, 50, 100),
) -> dict:
    """Fraction of queries whose single gold id appears in the top-k ranking.

    Args:
        gold_ids: One gold label id per query.
        ranked_ids: Full (or sufficiently deep) ranking per query.
        ks: Cutoffs to report.

    Returns:
        ``{"recall@k": value}`` for each requested ``k``.
    """
    scores = {}
    n = len(gold_ids)
    if n == 0:
        return {f"recall@{k}": 0.0 for k in ks}
    for k in ks:
        num_correct = sum(1 if gt in preds[:k] else 0 for gt, preds in zip(gold_ids, ranked_ids))
        scores[f"recall@{k}"] = num_correct / n
    return scores


def mrr_at_k(
    gold_ids: Sequence,
    ranked_ids: Sequence[Sequence],
    k: int = 10,
) -> float:
    """Mean Reciprocal Rank at cutoff *k* for single-gold closed-bank retrieval."""
    n = len(gold_ids)
    if n == 0:
        return 0.0
    total = 0.0
    for gt, preds in zip(gold_ids, ranked_ids):
        top = list(preds)[:k]
        for rank, pred in enumerate(top, start=1):
            if pred == gt:
                total += 1.0 / rank
                break
    return total / n


def ndcg_at_k(
    gold_ids: Sequence,
    ranked_ids: Sequence[Sequence],
    k: int = 10,
) -> float:
    """Normalized Discounted Cumulative Gain at *k* for binary single-gold relevance."""
    n = len(gold_ids)
    if n == 0:
        return 0.0
    total = 0.0
    for gt, preds in zip(gold_ids, ranked_ids):
        top = list(preds)[:k]
        for rank, pred in enumerate(top, start=1):
            if pred == gt:
                total += 1.0 / math.log2(rank + 1.0)
                break
    return total / n


def evaluate_rankings(
    gold_ids: Sequence,
    ranked_ids: Sequence[Sequence],
    *,
    ks: Sequence[int] = (1, 3, 5, 10, 25),
    map_k: int = 25,
    rank_k: int = 10,
) -> dict[str, float]:
    """Compute MAP@K, MRR@K, NDCG@K, and Recall@K over precomputed rankings."""
    out: dict[str, float] = {
        f"map@{map_k}": mapk(
            [[g] for g in gold_ids], [list(r)[:map_k] for r in ranked_ids], k=map_k
        ),
        f"mrr@{rank_k}": mrr_at_k(gold_ids, ranked_ids, k=rank_k),
        f"ndcg@{rank_k}": ndcg_at_k(gold_ids, ranked_ids, k=rank_k),
    }
    out.update(recall_at_k(gold_ids, ranked_ids, ks=ks))
    return out
