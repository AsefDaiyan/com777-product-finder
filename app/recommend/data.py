"""Loads the Instacart baskets and prepares them for the recommendation experiment.

Instacart files used (put them in data/raw/instacart/):
    orders.csv                 order_id, user_id, eval_set, ...
    order_products__prior.csv  order_id, product_id, ...
    products.csv               product_id, product_name, ...
Only the 'prior' orders are used: they hold the full basket of every earlier order.
"""
import os
from collections import defaultdict

import numpy as np
import pandas as pd

CHUNK_ROWS = 2_000_000


def load_baskets(folder, max_users=None, seed=42):
    """Returns (baskets_by_user, product_names).

    baskets_by_user maps a user id to a list of baskets, each basket a list of product ids.
    max_users keeps a random sample of users, so the experiment fits in memory.
    """
    orders = pd.read_csv(os.path.join(folder, "orders.csv"),
                         usecols=["order_id", "user_id", "eval_set"])
    orders = orders[orders["eval_set"] == "prior"]
    if max_users and max_users < orders["user_id"].nunique():
        users = np.sort(orders["user_id"].unique())
        keep = np.random.default_rng(seed).choice(users, size=max_users, replace=False)
        orders = orders[orders["user_id"].isin(keep)]
    owner = dict(zip(orders["order_id"].tolist(), orders["user_id"].tolist()))
    wanted = orders["order_id"].to_numpy()

    pieces = []
    reader = pd.read_csv(os.path.join(folder, "order_products__prior.csv"),
                         usecols=["order_id", "product_id"], chunksize=CHUNK_ROWS)
    for chunk in reader:
        pieces.append(chunk[chunk["order_id"].isin(wanted)])
    lines = pd.concat(pieces)

    by_user = defaultdict(list)
    for order_id, items in lines.groupby("order_id")["product_id"]:
        by_user[owner[int(order_id)]].append(sorted({int(i) for i in items}))

    products = pd.read_csv(os.path.join(folder, "products.csv"),
                           usecols=["product_id", "product_name"])
    names = dict(zip(products["product_id"].tolist(), products["product_name"].tolist()))
    return dict(by_user), names


def split_users(by_user, test_fraction=0.2, seed=42):
    """Splits by user, so nobody's habits appear in both training and test.

    Returns (training baskets as one flat list, list of test user ids).
    """
    users = sorted(by_user)
    np.random.default_rng(seed).shuffle(users)
    n_test = int(len(users) * test_fraction)
    test_users = users[:n_test]
    train_baskets = [basket for user in users[n_test:] for basket in by_user[user]]
    return train_baskets, test_users


def make_test_cases(by_user, test_users, known_items, hide_fraction=0.3, min_items=4,
                    max_cases=5000, seed=42):
    """One test case per test user: a random basket with some items hidden.

    Only items the models know (known_items) are kept, so every method is judged on the
    same candidates. A case is (shown items, set of hidden items).
    """
    rng = np.random.default_rng(seed)
    cases = []
    for user in test_users:
        usable = []
        for basket in by_user[user]:
            items = [i for i in basket if i in known_items]
            if len(items) >= min_items:
                usable.append(items)
        if not usable:
            continue
        items = list(usable[rng.integers(len(usable))])
        rng.shuffle(items)
        n_hidden = max(1, round(hide_fraction * len(items)))
        cases.append((user, items[n_hidden:], set(items[:n_hidden])))
        if len(cases) == max_cases:
            break
    return cases
