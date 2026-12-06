"""Compares route planning methods on random shopping lists.

Run from the finder folder:  python -m experiments.run_routing
Writes experiments/results/routing_results.csv
"""
import csv
import random
import time

from app.layout import load_layout
from app.routing.planner import (
    Floor, exact_route, list_order_route, nearest_neighbour, pickup_cell,
    plan_route, route_length,
)

LAYOUTS = ["data/layouts/store_a.json", "data/layouts/store_b.json"]
LIST_SIZES = [5, 6, 7, 8, 10, 15, 20, 25, 30]
LISTS_PER_SIZE = 50
EXACT_LIMIT = 8
OUTPUT = "experiments/results/routing_results.csv"


def main():
    rng = random.Random(2027)
    rows = []
    for path in LAYOUTS:
        layout = load_layout(path)
        floor = Floor(layout)
        for size in LIST_SIZES:
            for number in range(LISTS_PER_SIZE):
                items = [pickup_cell(layout, rng.choice(list(layout.bays)), rng.random())
                         for _ in range(size)]
                row = {"layout": layout.name, "items": size, "list_no": number}

                row["list_order"] = route_length(list_order_route(items), floor)

                began = time.perf_counter()
                nn_route = nearest_neighbour(items, floor)
                row["nearest_neighbour"] = route_length(nn_route, floor)
                row["nn_ms"] = round((time.perf_counter() - began) * 1000, 3)

                began = time.perf_counter()
                row["nn_2opt"] = route_length(plan_route(items, floor), floor)
                row["nn_2opt_ms"] = round((time.perf_counter() - began) * 1000, 3)

                if size <= EXACT_LIMIT:
                    row["exact"] = route_length(exact_route(items, floor), floor)
                else:
                    row["exact"] = ""
                rows.append(row)

    columns = ["layout", "items", "list_no", "list_order", "nearest_neighbour",
               "nn_2opt", "exact", "nn_ms", "nn_2opt_ms"]
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} rows to {OUTPUT}")
    for path in LAYOUTS:
        name = load_layout(path).name
        for size in LIST_SIZES:
            subset = [r for r in rows if r["layout"] == name and r["items"] == size]
            base = sum(r["list_order"] for r in subset) / len(subset)
            best = sum(r["nn_2opt"] for r in subset) / len(subset)
            saving = 100 * (base - best) / base
            print(f"{name}, {size:2d} items: list order {base:6.1f} steps, "
                  f"NN+2-opt {best:6.1f} steps, {saving:4.1f}% shorter")


if __name__ == "__main__":
    main()
