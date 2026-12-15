"""Scores for one search: where did the first correct product appear?"""


def first_correct_rank(ranked_codes, relevant_codes):
    """1-based position of the first correct product in the ranking.

    If none of the correct products is in the ranking, returns len(ranking) + 1.
    """
    relevant = set(relevant_codes)
    for position, code in enumerate(ranked_codes, start=1):
        if code in relevant:
            return position
    return len(ranked_codes) + 1


def found_in_top(rank, k):
    """1 if a correct product is among the first k results, otherwise 0.

    This is the "Recall@K" used in the report: with several correct products
    for a query, a search succeeds when at least one of them is in the top K.
    """
    return 1 if rank <= k else 0


def reciprocal_rank(rank):
    return 1.0 / rank
