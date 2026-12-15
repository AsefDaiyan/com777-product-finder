"""Compares the recommendation methods on Instacart baskets.

Run from the finder folder:  python -m experiments.run_recommend
Options:  --data data/raw/instacart   --users 30000   (0 = every user; needs a lot of memory)

Method: users are split 80/20. The models learn from the baskets of the training users.
For each test user, one random basket is taken, 30% of its items are hidden, and the
method must suggest them from the remaining items. Scores are Recall@K and NDCG@K.
Writes experiments/results/recommend_results.csv and recommend_summary.txt.
"""
import argparse
import csv
import statistics
import time

import numpy as np

from app.recommend.data import load_baskets, make_test_cases, split_users
from app.recommend.methods import AssociationRules, ItemCF, Popularity, TrainData
from app.recommend.metrics import ndcg_at_k, recall_at_k

RESULTS = "experiments/results/recommend_results.csv"
SUMMARY = "experiments/results/recommend_summary.txt"
KS = (5, 10, 20)
MIN_ITEM_COUNT = 20      # products bought in fewer training baskets are ignored
SEED = 42


def evaluate(models, cases):
    rows = []
    for model in models:
        for user, shown, hidden in cases:
            began = time.perf_counter()
            recommended = model.recommend(shown, max(KS))
            milliseconds = (time.perf_counter() - began) * 1000
            row = {"method": model.name, "user": user, "shown": len(shown),
                   "hidden": len(hidden), "ms": round(milliseconds, 3)}
            for k in KS:
                row[f"recall@{k}"] = round(recall_at_k(recommended, hidden, k), 4)
                row[f"ndcg@{k}"] = round(ndcg_at_k(recommended, hidden, k), 4)
            rows.append(row)
    return rows


def column(rows, method, key):
    return np.array([r[key] for r in rows if r["method"] == method], dtype=float)


def interval(values, rng, repeats=1000):
    picks = rng.integers(0, len(values), size=(repeats, len(values)))
    low, high = np.percentile(values[picks].mean(axis=1), [2.5, 97.5])
    return low, high


def summarise(rows, methods, info):
    rng = np.random.default_rng(SEED)
    lines = list(info) + [""]
    header = f"{'':20s}" + "".join(f"{m:>20s}" for m in methods)
    for metric in ("recall", "ndcg"):
        for k in KS:
            lines.append(f"{metric.upper() if metric == 'ndcg' else 'Recall'}@{k}")
            lines.append(header)
            cells = [f"{column(rows, m, f'{metric}@{k}').mean():20.4f}" for m in methods]
            lines.append(f"{'mean':20s}" + "".join(cells))
            lines.append("")
    lines.append("95% confidence intervals (bootstrap over test baskets), K = 10")
    for key in ("recall@10", "ndcg@10"):
        for m in methods:
            values = column(rows, m, key)
            low, high = interval(values, rng)
            lines.append(f"  {key:10s} {m:20s} {values.mean():.4f}  [{low:.4f}, {high:.4f}]")
    lines.append("")
    lines.append("Difference from Popularity, NDCG@10 (paired bootstrap)")
    base = column(rows, methods[0], "ndcg@10")
    for m in methods[1:]:
        diff = column(rows, m, "ndcg@10") - base
        low, high = interval(diff, rng)
        lines.append(f"  {m:20s} {diff.mean():+.4f}  [{low:+.4f}, {high:+.4f}]")
    lines.append("")
    lines.append("Median time per recommendation (ms)")
    lines.append("  " + "   ".join(
        f"{m}: {statistics.median(column(rows, m, 'ms')):.2f}" for m in methods))
    return "\n".join(lines)


def examples(models, cases, names, best, how_many=5):
    model = next(m for m in models if m.name == best)
    rng = np.random.default_rng(SEED)
    lines = [f"Example recommendations from {best}"]
    for position in rng.choice(len(cases), size=min(how_many, len(cases)), replace=False):
        _, shown, hidden = cases[position]
        suggested = model.recommend(shown, 5)
        lines.append("  Basket:    " + "; ".join(names.get(i, str(i)) for i in shown[:6]))
        lines.append("  Hidden:    " + "; ".join(names.get(i, str(i)) for i in sorted(hidden)))
        lines.append("  Suggested: " + "; ".join(
            ("* " if i in hidden else "") + names.get(i, str(i)) for i in suggested))
        lines.append("")
    lines.append("  (* = was one of the hidden items)")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/instacart")
    parser.add_argument("--users", type=int, default=30000)
    args = parser.parse_args()

    print("Loading baskets...")
    by_user, names = load_baskets(args.data, args.users or None, SEED)
    train_baskets, test_users = split_users(by_user, 0.2, SEED)
    train = TrainData(train_baskets, MIN_ITEM_COUNT)
    cases = make_test_cases(by_user, test_users, set(train.index), seed=SEED)
    info = [f"users {len(by_user)}, training baskets {train.n_baskets}, "
            f"products modelled {len(train.items)}, test baskets {len(cases)}"]
    print(info[0])

    print("Building models...")
    models = [Popularity(train), AssociationRules(train), ItemCF(train)]
    print("Evaluating...")
    rows = evaluate(models, cases)
    methods = [m.name for m in models]

    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    best = max(methods, key=lambda m: column(rows, m, "ndcg@10").mean())
    text = summarise(rows, methods, info) + "\n\n" + examples(models, cases, names, best)
    print(text)
    with open(SUMMARY, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
