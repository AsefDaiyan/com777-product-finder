"""The search methods compared in the experiments.

Every engine has rank(query) which returns the positions of all products in the
catalogue, best match first, and search(query, k) which returns the top k products.
"""
import re
import unicodedata

import numpy as np
from rank_bm25 import BM25Okapi


def plain_words(text):
    """Lower case words with accents removed ('Café' -> 'cafe')."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.findall(r"\w+", text)


def keyword_text(product):
    """Text the keyword search reads: name and brand."""
    return f"{product['name']} {product.get('brand', '')}"


def meaning_text(product):
    """Text the embedding model reads: name, brand and store section."""
    parts = [product["name"], product.get("brand", ""), product["category"]]
    return ", ".join(part for part in parts if part)


class Engine:
    def __init__(self, products):
        self.products = products

    def rank(self, query):
        raise NotImplementedError

    def search(self, query, k=10):
        return [self.products[i] for i in self.rank(query)[:k]]


class Bm25Engine(Engine):
    """Baseline: keyword matching with BM25."""

    def __init__(self, products):
        super().__init__(products)
        self.index = BM25Okapi([plain_words(keyword_text(p)) for p in products])

    def rank(self, query):
        scores = np.array(self.index.get_scores(plain_words(query)))
        return np.argsort(-scores, kind="stable")


class EmbeddingEngine(Engine):
    """Sentence-embedding search. Products and queries are compared by cosine similarity."""

    def __init__(self, products, model, query_prefix="", passage_prefix=""):
        super().__init__(products)
        self.model = model
        self.query_prefix = query_prefix
        texts = [passage_prefix + meaning_text(p) for p in products]
        self.vectors = model.encode(texts, normalize_embeddings=True)

    def rank(self, query):
        q = self.model.encode([self.query_prefix + query], normalize_embeddings=True)[0]
        return np.argsort(-(self.vectors @ q), kind="stable")


class HybridEngine(Engine):
    """Combines two engines with reciprocal rank fusion."""

    def __init__(self, first, second, constant=60):
        super().__init__(first.products)
        self.first = first
        self.second = second
        self.constant = constant

    def rank(self, query):
        score = np.zeros(len(self.products))
        for engine in (self.first, self.second):
            order = engine.rank(query)
            score[order] += 1.0 / (self.constant + np.arange(1, len(order) + 1))
        return np.argsort(-score, kind="stable")


class WeightedFusionEngine(Engine):
    """Combines any number of engines with weighted reciprocal rank fusion.

    A weight of 1.0 counts an engine fully; 0.5 makes its vote half as strong.
    """

    def __init__(self, engines, weights, constant=60):
        super().__init__(engines[0].products)
        self.engines = engines
        self.weights = weights
        self.constant = constant

    def rank(self, query):
        score = np.zeros(len(self.products))
        for engine, weight in zip(self.engines, self.weights):
            order = engine.rank(query)
            score[order] += weight / (self.constant + np.arange(1, len(order) + 1))
        return np.argsort(-score, kind="stable")
