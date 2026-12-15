"""Checks how much the minimum-pair setting matters for each method (validation users only).

Run from the finder folder:  python -m experiments.tune_recommend
The test users used by run_recommend are never touched here.
Writes experiments/results/recommend_tuning.txt
"""
import argparse

import numpy as np

from app.recommend.data import load_baskets, make_test_cases, split_users
from app.recommend.methods import AssociationRules, ItemCF, TrainData
from app.recommend.metrics import ndcg_at_k, recall_at_k

OUTPUT = "experiments/results/recommend_tuning.txt"
GRID = {"Association rules": (AssociationRules, (2, 3, 5, 10, 20, 50)),
        "Item-based CF": (ItemCF, (1, 2, 3, 5, 10, 20))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/instacart")
    parser.add_argument("--users", type=int, default=30000)
    args = parser.parse_args()

    by_user, _ = load_baskets(args.data, args.users or None, 42)
    _, test_users = split_users(by_user, 0.2, 42)              # same test users as run_recommend
    dev = {u: b for u, b in by_user.items() if u not in set(test_users)}
    dev_train, validation_users = split_users(dev, 0.15, 7)
    data = TrainData(dev_train, 20)
    cases = make_test_cases(dev, validation_users, set(data.index), max_cases=3000, seed=7)
    lines = [f"Validation check: {data.n_baskets} training baskets, {len(cases)} validation baskets",
             "Minimum times a pair must be bought together (min_pair)", ""]
    for name, (method, values) in GRID.items():
        lines.append(name)
        for value in values:
            model = method(data, min_pair=value)
            ndcg = np.mean([ndcg_at_k(model.recommend(s, 10), h, 10) for _, s, h in cases])
            recall = np.mean([recall_at_k(model.recommend(s, 10), h, 10) for _, s, h in cases])
            lines.append(f"  min_pair {value:3d}   NDCG@10 {ndcg:.4f}   Recall@10 {recall:.4f}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
