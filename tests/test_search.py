import numpy as np

from app.search.engines import (
    Bm25Engine, EmbeddingEngine, HybridEngine, WeightedFusionEngine, plain_words,
)
from app.search.metrics import first_correct_rank, found_in_top, reciprocal_rank

PRODUCTS = [
    {"code": "1", "name": "Semi skimmed milk", "brand": "Dairy Co", "category": "Dairy and Eggs"},
    {"code": "2", "name": "Wholemeal bread", "brand": "Bake Co", "category": "Bakery"},
    {"code": "3", "name": "Cheddar cheese", "brand": "Dairy Co", "category": "Dairy and Eggs"},
    {"code": "4", "name": "Orange juice", "brand": "Juice Co", "category": "Drinks"},
]


class FakeModel:
    """Turns words into a bag-of-words vector so the engine can be tested offline."""
    vocabulary = ["milk", "bread", "cheese", "juice", "orange", "leche"]

    def encode(self, texts, normalize_embeddings=True):
        out = np.zeros((len(texts), len(self.vocabulary)))
        for row, text in enumerate(texts):
            for word in plain_words(text):
                if word == "leche":
                    word = "milk"
                if word in self.vocabulary:
                    out[row, self.vocabulary.index(word)] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def test_plain_words_removes_accents_and_case():
    assert plain_words("Café Crème!") == ["cafe", "creme"]


def test_first_correct_rank():
    assert first_correct_rank(["a", "b", "c"], ["c", "x"]) == 3
    assert first_correct_rank(["a", "b"], ["z"]) == 3


def test_top_k_and_reciprocal_rank():
    assert found_in_top(5, 5) == 1 and found_in_top(6, 5) == 0
    assert reciprocal_rank(4) == 0.25


def test_bm25_finds_exact_words():
    engine = Bm25Engine(PRODUCTS)
    assert engine.search("cheddar cheese", 1)[0]["code"] == "3"


def test_bm25_cannot_read_a_misspelling():
    engine = Bm25Engine(PRODUCTS)
    order = engine.rank("mlik")
    assert list(order) == [0, 1, 2, 3]       # no word matches, so catalogue order is kept


def test_embedding_engine_understands_other_language():
    engine = EmbeddingEngine(PRODUCTS, FakeModel())
    assert engine.search("leche", 1)[0]["code"] == "1"


def test_hybrid_ranks_every_product_once():
    hybrid = HybridEngine(Bm25Engine(PRODUCTS), EmbeddingEngine(PRODUCTS, FakeModel()))
    order = hybrid.rank("orange juice")
    assert sorted(order) == [0, 1, 2, 3]
    assert hybrid.search("orange juice", 1)[0]["code"] == "4"


def test_weighted_fusion_with_zero_weight_matches_single_engine():
    embedding = EmbeddingEngine(PRODUCTS, FakeModel())
    keyword = Bm25Engine(PRODUCTS)
    fused = WeightedFusionEngine([embedding, keyword], [1.0, 0.0])
    assert list(fused.rank("leche")) == list(embedding.rank("leche"))
