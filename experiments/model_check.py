"""Quick check of which multilingual model understands Bengali and Hindi product words.

Run from the finder folder:  python -m experiments.model_check
Writes experiments/results/model_check.txt

Each query is a product word in English, Bengali or Hindi. A result counts as
correct when the product name contains one of the English keywords for that word.
"""
import json

import numpy as np
from sentence_transformers import SentenceTransformer

CATALOGUE = "data/processed/catalogue.json"
OUTPUT = "experiments/results/model_check.txt"

# label: (English query, Bengali query, Hindi query, English words that make a product correct)
QUERIES = {
    "milk": ("milk", "দুধ", "दूध", ["milk"]),
    "bread": ("bread", "পাউরুটি", "ब्रेड", ["bread", "loaf"]),
    "eggs": ("eggs", "ডিম", "अंडे", ["egg"]),
    "rice": ("rice", "চাল", "चावल", ["rice"]),
    "butter": ("butter", "মাখন", "मक्खन", ["butter"]),
    "cheese": ("cheese", "পনির", "पनीर", ["cheese"]),
    "chicken": ("chicken", "মুরগি", "चिकन", ["chicken"]),
    "coffee": ("coffee", "কফি", "कॉफी", ["coffee"]),
    "chocolate": ("chocolate", "চকলেট", "चॉकलेट", ["chocolate"]),
    "pizza": ("pizza", "পিৎজা", "पिज़्ज़ा", ["pizza"]),
}

MODELS = {
    "paraphrase-multilingual-MiniLM-L12-v2": ("", ""),
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
}


def is_correct(name, words):
    padded = " " + name.lower() + " "
    return any(word in padded for word in words)


def evaluate(model_name, query_prefix, passage_prefix, names):
    model = SentenceTransformer(model_name)
    vectors = model.encode([passage_prefix + n for n in names], normalize_embeddings=True)
    scores = {"English": [], "Bengali": [], "Hindi": []}
    for label, (english, bengali, hindi, words) in QUERIES.items():
        relevant = np.array([is_correct(n, words) for n in names])
        if not relevant.any():
            continue
        for language, text in (("English", english), ("Bengali", bengali), ("Hindi", hindi)):
            q = model.encode([query_prefix + text], normalize_embeddings=True)[0]
            order = np.argsort(-(vectors @ q))
            first = int(np.argmax(relevant[order])) + 1
            scores[language].append((label, first))
    return scores


def main():
    with open(CATALOGUE, encoding="utf-8") as f:
        names = [p["name"] for p in json.load(f)]
    lines = []
    for model_name, (query_prefix, passage_prefix) in MODELS.items():
        lines.append(f"== {model_name}")
        scores = evaluate(model_name, query_prefix, passage_prefix, names)
        for language, results in scores.items():
            top5 = sum(1 for _, rank in results if rank <= 5)
            mrr = sum(1 / rank for _, rank in results) / len(results)
            lines.append(f"{language:8s} found in top 5: {top5}/{len(results)}   MRR {mrr:.2f}")
            misses = [label for label, rank in results if rank > 5]
            if misses:
                lines.append(f"         missed: {', '.join(misses)}")
    text = "\n".join(lines)
    print(text)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
