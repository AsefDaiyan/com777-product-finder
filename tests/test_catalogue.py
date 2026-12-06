import json

import pytest

from app import catalogue
from app.catalogue import OFF_CATEGORIES, place_in_bays
from app.layout import load_layout

LAYOUT = load_layout("data/layouts/store_a.json")
BOTH_LAYOUTS = ["data/layouts/store_a.json", "data/layouts/store_b.json"]


def test_products_get_a_bay_that_exists():
    products = [
        {"code": "1", "name": "Semi skimmed milk", "category": "Dairy and Eggs"},
        {"code": "2", "name": "Wholemeal bread", "category": "Bakery"},
    ]
    placed = place_in_bays(products, LAYOUT)
    assert placed[0]["bay"] == "C"
    assert placed[1]["bay"] == "B"


@pytest.mark.parametrize("path", BOTH_LAYOUTS)
def test_saved_catalogue_fits_both_layouts(path):
    layout = load_layout(path)
    products = catalogue.load_catalogue("data/processed/catalogue.json")
    placed = place_in_bays(products, layout)
    assert len(placed) == len(products)
    for product in placed:
        assert layout.bays[product["bay"]]["category"] == product["category"]


def test_unknown_category_is_rejected():
    with pytest.raises(ValueError):
        place_in_bays([{"code": "3", "name": "Mystery", "category": "Toys"}], LAYOUT)


def test_every_download_category_has_a_bay_in_store_a():
    layout_categories = {info["category"] for info in LAYOUT.bays.values()}
    assert set(OFF_CATEGORIES) <= layout_categories


class FakeResponse:
    def __init__(self, status_code, products=None):
        self.status_code = status_code
        self._products = products or []

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("http error")

    def json(self):
        return {"products": self._products}


def test_fetch_retries_when_server_is_busy(monkeypatch):
    answers = [FakeResponse(503), FakeResponse(503), FakeResponse(200, [{"code": "1"}])]
    monkeypatch.setattr(catalogue.requests, "get", lambda *a, **k: answers.pop(0))
    monkeypatch.setattr(catalogue.time, "sleep", lambda seconds: None)
    assert catalogue.fetch_category("milks") == [{"code": "1"}]


def test_fetch_gives_up_after_the_last_attempt(monkeypatch):
    monkeypatch.setattr(catalogue.requests, "get", lambda *a, **k: FakeResponse(503))
    monkeypatch.setattr(catalogue.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError):
        catalogue.fetch_category("milks")


def test_rerun_adds_only_the_requested_categories(monkeypatch, tmp_path):
    saved_file = tmp_path / "catalogue.json"
    old = [{"code": "1", "name": "Old loaf", "brand": "", "category": "Bakery"}]
    saved_file.write_text(json.dumps(old), encoding="utf-8")
    fetched = []

    def fake_fetch(off_category):
        fetched.append(off_category)
        return [{"code": "2", "product_name": "Vanilla ice cream", "brands": "Co"}]

    monkeypatch.setattr(catalogue, "fetch_category", fake_fetch)
    monkeypatch.setattr(catalogue.time, "sleep", lambda seconds: None)
    catalogue.build_catalogue(str(saved_file), only=["ice-creams"])

    assert fetched == ["ice-creams"]
    saved = json.loads(saved_file.read_text(encoding="utf-8"))
    assert {p["code"] for p in saved} == {"1", "2"}
    new_product = [p for p in saved if p["code"] == "2"][0]
    assert new_product["category"] == "Frozen Food"


def test_import_file_adds_products_to_the_chosen_category(tmp_path):
    saved_file = tmp_path / "catalogue.json"
    saved_file.write_text(json.dumps([]), encoding="utf-8")
    by_hand = tmp_path / "frozen.json"
    by_hand.write_text(json.dumps({"products": [
        {"code": "10", "product_name": "Garden peas", "brands": "Co"},
        {"code": "11", "product_name": "", "brands": "Co"},
    ]}), encoding="utf-8")
    catalogue.import_file(str(by_hand), "Frozen Food", str(saved_file))
    saved = json.loads(saved_file.read_text(encoding="utf-8"))
    assert [p["code"] for p in saved] == ["10"]
    assert saved[0]["category"] == "Frozen Food"


def test_import_file_rejects_an_unknown_category(tmp_path):
    with pytest.raises(ValueError):
        catalogue.import_file("nothing.json", "Toys", str(tmp_path / "catalogue.json"))
