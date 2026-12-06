import random

import pytest

from app.layout import load_layout
from app.routing.planner import (
    Floor, dijkstra, exact_route, list_order_route, nearest_neighbour, pickup_cell,
    plan_route, route_cells, route_length, shortest_path, two_opt,
)

LAYOUT_FILES = ["data/layouts/store_a.json", "data/layouts/store_b.json"]


@pytest.fixture(params=LAYOUT_FILES)
def floor(request):
    return Floor(load_layout(request.param))


def random_items(floor, count, rng):
    bays = list(floor.layout.bays)
    return [pickup_cell(floor.layout, rng.choice(bays), rng.random()) for _ in range(count)]


def test_dijkstra_distance_on_open_floor():
    layout = load_layout("data/layouts/store_a.json")
    dist = dijkstra(layout, layout.find("@"))
    assert dist[(1, 1)] == 0
    assert dist[layout.find("$")] == 17          # straight along the top row


def test_shortest_path_matches_dijkstra(floor):
    start, end = floor.start, floor.end
    path = shortest_path(floor.layout, start, end)
    assert path[0] == start and path[-1] == end
    assert len(path) - 1 == floor.steps(start, end)


def test_distances_are_symmetric(floor):
    for a in floor.cells[::7]:
        for b in floor.cells[::5]:
            assert floor.steps(a, b) == floor.steps(b, a)


def test_pickup_cell_is_stable_and_next_to_the_bay(floor):
    layout = floor.layout
    for bay_id in layout.bays:
        cell = pickup_cell(layout, bay_id, "5000112637922")
        assert cell == pickup_cell(layout, bay_id, "5000112637922")
        assert cell in layout.access_points(bay_id)


def test_heuristic_never_worse_than_list_order(floor):
    rng = random.Random(7)
    for _ in range(30):
        items = random_items(floor, rng.randint(5, 30), rng)
        assert route_length(plan_route(items, floor), floor) <= route_length(
            list_order_route(items), floor)


def test_two_opt_never_makes_route_longer(floor):
    rng = random.Random(3)
    for _ in range(20):
        items = random_items(floor, rng.randint(5, 15), rng)
        start = nearest_neighbour(items, floor)
        assert route_length(two_opt(start, floor), floor) <= route_length(start, floor)


def test_heuristic_close_to_exact_on_short_lists(floor):
    rng = random.Random(11)
    for _ in range(8):
        items = random_items(floor, 7, rng)
        best = route_length(exact_route(items, floor), floor)
        found = route_length(plan_route(items, floor), floor)
        assert best <= found <= best * 1.25


def test_route_keeps_every_item(floor):
    items = random_items(floor, 12, random.Random(5))
    assert sorted(plan_route(items, floor)) == sorted(items)


def test_exact_search_refuses_long_lists(floor):
    with pytest.raises(ValueError):
        exact_route(random_items(floor, 9, random.Random(1)), floor)


def test_walked_route_is_continuous_and_matches_its_length(floor):
    items = random_items(floor, 10, random.Random(2))
    order = plan_route(items, floor)
    cells = route_cells(order, floor)
    assert cells[0] == floor.start and cells[-1] == floor.end
    for (r1, c1), (r2, c2) in zip(cells, cells[1:]):
        assert abs(r1 - r2) + abs(c1 - c2) == 1
    assert len(cells) - 1 == route_length(order, floor)
    assert all(item in cells for item in items)
