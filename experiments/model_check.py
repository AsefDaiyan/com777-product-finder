"""Quick check of which multilingual model understands product words in other languages.

Run from the finder folder:  python -m experiments.model_check
To test only some models, name them:  python -m experiments.model_check BAAI/bge-m3
Adds its results to experiments/results/model_check.txt

Each query is a product word in English, French or Spanish. A result counts as
correct when the product name contains one of the English keywords for that word.

The first round of this check also used Bengali and Hindi words. Those results
are kept in model_check.txt.
"""
import json
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

CATALOGUE = "data/processed/catalogue.json"
OUTPUT = "experiments/results/model_check.txt"

LANGUAGES = ["English", "French", "Spanish"]

# label: (English query, French query, Spanish query, English words that make a product correct)
QUERIES = {
    "milk": ("milk", "lait", "leche", ["milk"]),
    "bread": ("bread", "pain", "pan", ["bread", "loaf"]),
    "eggs": ("eggs", "œufs", "huevos", ["egg"]),
    "rice": ("rice", "riz", "arroz", ["rice"]),
    "butter": ("butter", "beurre", "mantequilla", ["butter"]),
    "cheese": ("cheese", "fromage", "queso", ["cheese"]),
    "chicken": ("chicken", "poulet", "pollo", ["chicken"]),
    "coffee": ("coffee", "café", "café", ["coffee"]),
    "apple": ("apple", "pomme", "manzana", ["apple"]),
    "fish": ("fish", "poisson", "pescado", ["fish"]),
}

MODELS = {
    "paraphrase-multilingual-MiniLM-L12-v2": ("", ""),
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
    "BAAI/bge-m3": ("", ""),
    "sentence-transformers/LaBSE": ("", ""),
}

# Larger models, only run when named on the command line.
SKIP_BY_DEFAULT = {"intfloat/multilingual-e5-base", "BAAI/bge-m3", "sentence-transformers/LaBSE"}


def is_correct(name, words):
    padded = " " + name.lower() + " "
    return any(word in padded for word in words)


def product_text(product):
    """What the model reads for each product: name, brand and store section."""
    parts = [product["name"], product.get("brand", ""), product["category"]]
    return ", ".join(part for part in parts if part)


def evaluate(model_name, query_prefix, passage_prefix, products):
    names = [p["name"] for p in products]
    model = SentenceTransformer(model_name)
    vectors = model.encode([passage_prefix + product_text(p) for p in products],
                           normalize_embeddings=True)
    scores = {language: [] for language in LANGUAGES}
    misses = []
    for label, entry in QUERIES.items():
        words = entry[-1]
        relevant = np.array([is_correct(n, words) for n in names])
        if not relevant.any():
            continue
        for language, text in zip(LANGUAGES, entry[:-1]):
            q = model.encode([query_prefix + text], normalize_embeddings=True)[0]
            order = np.argsort(-(vectors @ q))
            first = int(np.argmax(relevant[order])) + 1
            scores[language].append((label, first))
            if first > 5:
                shown = [names[i] for i in order[:5]]
                misses.append(f"         {language} '{text}' ({label}) gave: " + "; ".join(shown))
    return scores, misses


def main():
    with open(CATALOGUE, encoding="utf-8") as f:
        products = json.load(f)
    wanted = sys.argv[1:] or [m for m in MODELS if m not in SKIP_BY_DEFAULT]
    lines = []
    for model_name in wanted:
        query_prefix, passage_prefix = MODELS[model_name]
        lines.append(f"== {model_name} (English, French, Spanish; name + brand + section)")
        scores, miss_details = evaluate(model_name, query_prefix, passage_prefix, products)
        for language, results in scores.items():
            top5 = sum(1 for _, rank in results if rank <= 5)
            mrr = sum(1 / rank for _, rank in results) / len(results)
            lines.append(f"{language:8s} found in top 5: {top5}/{len(results)}   MRR {mrr:.2f}")
            misses = [label for label, rank in results if rank > 5]
            if misses:
                lines.append(f"         missed: {', '.join(misses)}")
        lines.extend(miss_details)
    text = "\n".join(lines)
    print(text)
    with open(OUTPUT, "a", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
