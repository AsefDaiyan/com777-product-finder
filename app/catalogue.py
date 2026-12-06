"""Builds the product catalogue from Open Food Facts and places products in bays."""
import json
import sys
import time

import requests

OFF_SEARCH_URL = "https://world.openfoodfacts.org/api/v2/search"
# Open Food Facts asks for a contact address in the User-Agent.
# Replace YOUR_EMAIL_HERE with your own email before running the download.
USER_AGENT = "GrocerProductFinder/0.1 (student project; Chowdhury-AAD@ulster.ac.uk)"
SECONDS_BETWEEN_REQUESTS = 7   # the API allows 10 search requests per minute
PAGE_SIZE = 50
MAX_ATTEMPTS = 3               # tries per category when the server is busy
FIRST_WAIT = 20                # seconds to wait after the first failure, doubled each time
BUSY_CODES = {429, 500, 502, 503, 504}

# Store category -> Open Food Facts category tags to download for it.
# The store category names must match the categories in the layout files.
OFF_CATEGORIES = {
    "Fruit and Vegetables": ["fruits", "vegetables"],
    "Bakery": ["breads", "pastries"],
    "Dairy and Eggs": ["milks", "cheeses", "yogurts", "eggs"],
    "Meat and Fish": ["meats", "fishes", "sausages"],
    "Tins and Packets": ["canned-foods", "soups", "breakfast-cereals"],
    "Pasta, Rice and Cooking Sauces": ["pastas", "rices", "sauces"],
    "Snacks and Biscuits": ["biscuits", "chocolates", "crisps"],
    "Drinks": ["waters", "sodas", "fruit-juices", "coffees"],
    "Frozen Food": ["frozen-foods", "ice-creams", "frozen-vegetables",
                    "frozen-ready-made-meals", "frozen-pizzas", "frozen-fishes"],
}


def fetch_category(off_category):
    """Download one page of UK products for one Open Food Facts category.

    The server sometimes answers 503 when it is busy, so wait and try again.
    """
    params = {
        "countries_tags_en": "united-kingdom",
        "categories_tags_en": off_category,
        "fields": "code,product_name,brands",
        "page_size": PAGE_SIZE,
    }
    wait = FIRST_WAIT
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(OFF_SEARCH_URL, params=params,
                                    headers={"User-Agent": USER_AGENT}, timeout=60)
            if response.status_code not in BUSY_CODES:
                response.raise_for_status()
                return response.json().get("products", [])
            problem = f"server busy ({response.status_code})"
        except (requests.ConnectionError, requests.Timeout):
            problem = "no answer"
        print(f"  {off_category}: {problem}, attempt {attempt} of {MAX_ATTEMPTS}")
        if attempt < MAX_ATTEMPTS:
            time.sleep(wait)
            wait *= 2
    raise RuntimeError(f"Open Food Facts did not answer for '{off_category}'")


def add_products(products, downloaded, store_category):
    """Add downloaded products to the `products` dict (keyed by barcode).

    Products without a barcode or name, and barcodes already stored, are skipped.
    Returns how many were added.
    """
    kept = 0
    for p in downloaded:
        code = p.get("code")
        name = (p.get("product_name") or "").strip()
        if not code or not name or code in products:
            continue
        products[code] = {
            "code": code,
            "name": name,
            "brand": (p.get("brands") or "").strip(),
            "category": store_category,
        }
        kept += 1
    return kept


def import_file(json_path, store_category, output_path):
    """Add products from a JSON file that was saved by hand from the Open Food Facts API."""
    if store_category not in OFF_CATEGORIES:
        raise ValueError(f"Unknown store category '{store_category}'. "
                         f"Choose one of: {', '.join(OFF_CATEGORIES)}")
    with open(json_path, encoding="utf-8") as f:
        downloaded = json.load(f).get("products", [])
    products = {p["code"]: p for p in load_catalogue(output_path)}
    kept = add_products(products, downloaded, store_category)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(list(products.values()), f, ensure_ascii=False, indent=1)
    print(f"{store_category}: {len(downloaded)} in the file, {kept} added. "
          f"The catalogue now has {len(products)} products.")


def build_catalogue(output_path, only=None):
    """Download products for every store category and save them as JSON.

    If `only` is a list of Open Food Facts category names, just those are
    downloaded and added to the catalogue that is already saved.
    """
    if "YOUR_EMAIL_HERE" in USER_AGENT:
        raise ValueError("Put your email address in USER_AGENT in app/catalogue.py first")
    products = {}   # keyed by barcode so a product is never stored twice
    if only:
        for product in load_catalogue(output_path):
            products[product["code"]] = product
    failed = []
    for store_category, off_categories in OFF_CATEGORIES.items():
        for off_category in off_categories:
            if only and off_category not in only:
                continue
            try:
                downloaded = fetch_category(off_category)
            except RuntimeError as error:
                print(f"{store_category} / {off_category}: skipped. {error}")
                failed.append(off_category)
                time.sleep(SECONDS_BETWEEN_REQUESTS)
                continue
            kept = add_products(products, downloaded, store_category)
            print(f"{store_category} / {off_category}: {len(downloaded)} downloaded, {kept} kept")
            time.sleep(SECONDS_BETWEEN_REQUESTS)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(list(products.values()), f, ensure_ascii=False, indent=1)
    print(f"Saved {len(products)} products to {output_path}")
    if failed:
        print("Categories that failed (run again later):", ", ".join(failed))


def load_catalogue(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def place_in_bays(products, layout):
    """Give each product a bay from the layout that carries its category.

    If a category has several bays, products are spread across them in turn.
    """
    bays_by_category = {}
    for bay_id, info in layout.bays.items():
        bays_by_category.setdefault(info["category"], []).append(bay_id)

    placed = []
    counter = {}
    for product in products:
        category = product["category"]
        if category not in bays_by_category:
            raise ValueError(f"The layout has no bay for category '{category}'")
        bays = bays_by_category[category]
        turn = counter.get(category, 0)
        counter[category] = turn + 1
        placed.append({**product, "bay": bays[turn % len(bays)]})
    return placed


if __name__ == "__main__":
    # python -m app.catalogue                      downloads everything
    # python -m app.catalogue meats ice-creams      downloads just those categories
    # python -m app.catalogue --import FILE "Frozen Food"   adds a file saved by hand
    catalogue_file = "data/processed/catalogue.json"
    if len(sys.argv) == 4 and sys.argv[1] == "--import":
        import_file(sys.argv[2], sys.argv[3], catalogue_file)
    else:
        build_catalogue(catalogue_file, only=sys.argv[1:])
