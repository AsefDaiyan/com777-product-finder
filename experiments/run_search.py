"""Compares the search methods on the 200 labelled queries.

Run from the finder folder:  python -m experiments.run_search
Writes experiments/results/search_results.csv (one row per query and method)
and experiments/results/search_summary.txt (the tables used in the report).

The queries are split in two halves. The settings of the combined methods
(for example how much weight BM25 gets) are chosen on the "tuning" half only.
The "test" half is used once, at the end, for the numbers reported.
Translation queries are split by word, so 'lait' and 'leche' are never separated.
"""
import csv
import statistics
import time

from sentence_transformers import SentenceTransformer

from app.catalogue import load_catalogue
from app.search.engines import (
    Bm25Engine, EmbeddingEngine, HybridEngine, WeightedFusionEngine,
)
from app.search.metrics import first_correct_rank, found_in_top, reciprocal_rank

CATALOGUE = "data/processed/catalogue.json"
QUERIES = "data/queries/queries.csv"
RESULTS = "experiments/results/search_results.csv"
SUMMARY = "experiments/results/search_summary.txt"

GROUP_ORDER = ["exact", "typo", "synonym", "translation French", "translation Spanish", "ALL"]
COLUMN = 15


def group_of(row):
    if row["type"] == "translation":
        return f"translation {row['language']}"
    return row["type"]


def load_queries():
    """Reads the queries and marks each one 'tuning' or 'test' (alternating)."""
    with open(QUERIES, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for kind in {r["type"] for r in rows}:
        of_kind = sorted((r for r in rows if r["type"] == kind), key=lambda r: int(r["id"]))
        step = 2 if kind == "translation" else 1      # French and Spanish of one word go together
        for i, row in enumerate(of_kind):
            row["split"] = "tuning" if (i // step) % 2 == 0 else "test"
    return rows


def build_engines(products):
    bm25 = Bm25Engine(products)
    minilm = EmbeddingEngine(products, SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2"))
    e5 = EmbeddingEngine(products, SentenceTransformer("intfloat/multilingual-e5-small"),
                         "query: ", "passage: ")
    return {
        "BM25": bm25,
        "MiniLM": minilm,
        "e5-small": e5,
        "MiniLM+BM25": HybridEngine(minilm, bm25),
        "e5+MiniLM": WeightedFusionEngine([e5, minilm], [1.0, 1.0]),
        "e5+ML+BM25 .25": WeightedFusionEngine([e5, minilm, bm25], [1.0, 1.0, 0.25]),
        "e5+ML+BM25 .5": WeightedFusionEngine([e5, minilm, bm25], [1.0, 1.0, 0.5]),
    }


def run(engines, products, queries):
    codes = [p["code"] for p in products]
    rows = []
    for name, engine in engines.items():
        engine.rank("milk")          # warm-up, so the first query is not slower
        for q in queries:
            relevant = q["relevant_codes"].split("|")
            began = time.perf_counter()
            order = engine.rank(q["query"])
            milliseconds = (time.perf_counter() - began) * 1000
            rank = first_correct_rank([codes[i] for i in order], relevant)
            rows.append({
                "method": name, "id": q["id"], "split": q["split"], "group": group_of(q),
                "query": q["query"], "rank": rank,
                "top1": found_in_top(rank, 1), "top5": found_in_top(rank, 5),
                "rr": round(reciprocal_rank(rank), 4), "ms": round(milliseconds, 2),
            })
    return rows


def summarise(rows, methods, metrics=(("Recall@1", "top1"), ("Recall@5", "top5"),
                                      ("MRR", "rr"), ("Median latency (ms)", "ms"))):
    lines = []
    header = f"{'':24s}" + "".join(f"{m:>{COLUMN}s}" for m in methods)
    for title, key in metrics:
        lines.append(title)
        lines.append(header)
        for group in GROUP_ORDER:
            cells = []
            for m in methods:
                values = [r[key] for r in rows
                          if r["method"] == m and (group == "ALL" or r["group"] == group)]
                value = statistics.median(values) if key == "ms" else statistics.mean(values)
                cells.append(f"{value:{COLUMN}.2f}" if key == "ms" else f"{value:{COLUMN}.3f}")
            count = len([r for r in rows if r["method"] == methods[0]
                         and (group == "ALL" or r["group"] == group)])
            lines.append(f"{group + ' (' + str(count) + ')':24s}" + "".join(cells))
        lines.append("")
    return "\n".join(lines)


def main():
    products = load_catalogue(CATALOGUE)
    queries = load_queries()
    engines = build_engines(products)
    rows = run(engines, products, queries)
    methods = list(engines)

    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    quality = (("Recall@1", "top1"), ("Recall@5", "top5"), ("MRR", "rr"))
    parts = []
    for label, split in (("TUNING HALF (use this to choose the settings)", "tuning"),
                         ("TEST HALF (report these numbers)", "test")):
        subset = [r for r in rows if r["split"] == split]
        parts.append(f"===== {label} =====\n" + summarise(subset, methods, quality))
    parts.append("===== ALL 200 QUERIES =====\n" + summarise(rows, methods))
    text = "\n".join(parts)
    print(text)
    with open(SUMMARY, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
