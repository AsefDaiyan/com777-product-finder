import math

import pandas as pd

from app.recommend.data import load_baskets, make_test_cases, split_users
from app.recommend.methods import AssociationRules, ItemCF, Popularity, TrainData
from app.recommend.metrics import ndcg_at_k, recall_at_k

# Product 1 (pasta) is always bought with 2 (sauce); 3 (milk) is bought most often overall.
BASKETS = ([[1, 2, 3]] * 6 + [[1, 2]] * 4 + [[3, 4]] * 10 + [[3]] * 10 + [[5, 4]] * 3)


def make_data():
    return TrainData(BASKETS, min_item_count=2)


def test_recall_and_ndcg():
    assert recall_at_k([9, 1, 2], {1, 2, 3}, 3) == 2 / 3
    assert recall_at_k([9, 8, 1], {1}, 2) == 0
    assert ndcg_at_k([1, 9], {1}, 2) == 1.0
    assert math.isclose(ndcg_at_k([9, 1], {1}, 2), 1 / math.log2(3))


def test_popularity_skips_items_in_basket():
    model = Popularity(make_data())
    assert model.recommend([3], 1) == [4]      # milk is in the basket, so next most popular
    assert model.recommend([], 1) == [3]


def test_association_rules_suggest_the_partner():
    model = AssociationRules(make_data(), min_pair=2)
    assert model.recommend([1], 1) == [2]


def test_item_cf_suggests_the_partner():
    model = ItemCF(make_data(), min_pair=2)
    assert model.recommend([2], 1) == [1]


def test_unknown_items_fall_back_to_popular():
    model = ItemCF(make_data(), min_pair=2)
    assert model.recommend([999], 1) == [3]


def test_split_by_user_keeps_users_apart():
    by_user = {u: [[u, u + 100]] for u in range(10)}
    train, test_users = split_users(by_user, 0.3, seed=1)
    assert len(test_users) == 3
    assert not any(b[0] in test_users for b in train)


def test_test_cases_hide_items():
    by_user = {1: [[1, 2, 3, 4, 5, 6]]}
    (user, shown, hidden), = make_test_cases(by_user, [1], known_items={1, 2, 3, 4, 5, 6})
    assert len(hidden) == 2 and len(shown) == 4 and not hidden & set(shown)


def test_load_baskets(tmp_path):
    pd.DataFrame({"order_id": [1, 2, 3], "user_id": [7, 7, 8],
                  "eval_set": ["prior", "prior", "train"]}).to_csv(tmp_path / "orders.csv", index=False)
    pd.DataFrame({"order_id": [1, 1, 2, 3], "product_id": [10, 20, 10, 30]}
                 ).to_csv(tmp_path / "order_products__prior.csv", index=False)
    pd.DataFrame({"product_id": [10, 20, 30], "product_name": ["Milk", "Eggs", "Tea"]}
                 ).to_csv(tmp_path / "products.csv", index=False)
    by_user, names = load_baskets(str(tmp_path))
    assert by_user == {7: [[10, 20], [10]]}
    assert names[10] == "Milk"
