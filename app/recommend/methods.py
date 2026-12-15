"""The three recommendation methods compared in the experiment.

Each method is given the items already in the shopper's basket and returns the k products
most worth suggesting. Items in the basket are never suggested. If a method has fewer than
k suggestions of its own, the list is filled with the most popular products.
"""
from collections import Counter

import numpy as np
from scipy import sparse


class TrainData:
    """Training baskets as a 0/1 matrix (rows: baskets, columns: products)."""

    def __init__(self, baskets, min_item_count=20):
        counter = Counter(item for basket in baskets for item in set(basket))
        self.items = np.array(sorted(i for i, c in counter.items() if c >= min_item_count))
        self.index = {int(item): position for position, item in enumerate(self.items)}
        rows, cols, n = [], [], 0
        for basket in baskets:
            ids = sorted({self.index[i] for i in basket if i in self.index})
            if ids:
                rows.extend([n] * len(ids))
                cols.extend(ids)
                n += 1
        self.n_baskets = n
        self.X = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, len(self.items)))
        self.counts = np.asarray(self.X.sum(axis=0)).ravel()
        self._pairs = None

    def indices(self, shown):
        return [self.index[i] for i in shown if i in self.index]

    def pairs(self):
        """(row, column, times bought together) for every pair of different products."""
        if self._pairs is None:
            together = (self.X.T @ self.X).tocoo()
            keep = together.row != together.col
            self._pairs = (together.row[keep], together.col[keep], together.data[keep])
        return self._pairs


class Recommender:
    name = ""

    def __init__(self, data):
        self.data = data
        self.popular_order = np.argsort(-data.counts, kind="stable")

    def scores(self, shown_idx):
        raise NotImplementedError

    def recommend(self, shown, k):
        shown_idx = self.data.indices(shown)
        scores = np.array(self.scores(shown_idx), dtype=float)
        scores[shown_idx] = 0
        picked = [int(i) for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]
        taken = set(picked) | set(shown_idx)
        for i in self.popular_order:
            if len(picked) == k:
                break
            if int(i) not in taken:
                picked.append(int(i))
                taken.add(int(i))
        return [int(self.data.items[i]) for i in picked]


class Popularity(Recommender):
    """Baseline: suggest the products bought most often, whatever is in the basket."""
    name = "Popularity"

    def scores(self, shown_idx):
        return self.data.counts


class AssociationRules(Recommender):
    """Rules 'basket has A -> add B', kept when A and B are bought together often enough.

    confidence(A -> B) = share of baskets with A that also have B.
    A rule is kept if the pair was bought together at least min_pair times and
    lift > 1 (B is more likely with A than in a random basket).
    A product's score is the strongest confidence among the rules that fire.
    """
    name = "Association rules"

    def __init__(self, data, min_pair=5):
        super().__init__(data)
        rows, cols, together = data.pairs()
        confidence = together / data.counts[rows]
        lift = confidence * data.n_baskets / data.counts[cols]
        keep = (together >= min_pair) & (lift > 1)
        self.rules = sparse.csr_matrix(
            (confidence[keep], (rows[keep], cols[keep])), shape=(len(data.items),) * 2)

    def scores(self, shown_idx):
        if not shown_idx:
            return np.zeros(len(self.data.items))
        return self.rules[shown_idx].max(axis=0).toarray().ravel()


class ItemCF(Recommender):
    """Item-based collaborative filtering with cosine similarity.

    Two products are similar when they appear in the same baskets. A product's score is
    the sum of its similarity to every item already in the basket.
    """
    name = "Item-based CF"

    def __init__(self, data, min_pair=2):
        super().__init__(data)
        rows, cols, together = data.pairs()
        keep = together >= min_pair
        rows, cols, together = rows[keep], cols[keep], together[keep]
        cosine = together / np.sqrt(data.counts[rows] * data.counts[cols])
        self.similarity = sparse.csr_matrix(
            (cosine, (rows, cols)), shape=(len(data.items),) * 2)

    def scores(self, shown_idx):
        if not shown_idx:
            return np.zeros(len(self.data.items))
        return np.asarray(self.similarity[shown_idx].sum(axis=0)).ravel()
