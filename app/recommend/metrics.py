"""Scores for one recommendation list: how many hidden items did it find, and how high?"""
import math


def recall_at_k(recommended, hidden, k):
    """Share of the hidden items that appear in the first k recommendations."""
    found = sum(1 for item in recommended[:k] if item in hidden)
    return found / len(hidden)


def ndcg_at_k(recommended, hidden, k):
    """Like recall, but a hit near the top counts more than a hit near the bottom.

    1.0 means the hidden items were recommended first, in the best possible order.
    """
    gain = sum(1.0 / math.log2(position + 1)
               for position, item in enumerate(recommended[:k], start=1) if item in hidden)
    best = sum(1.0 / math.log2(position + 1)
               for position in range(1, min(len(hidden), k) + 1))
    return gain / best
