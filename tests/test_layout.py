from collections import deque

import pytest

from app.layout import load_layout, validate

LAYOUT_FILES = ["data/layouts/store_a.json", "data/layouts/store_b.json"]


def reachable_cells(layout):
    start = layout.find("@")
    seen = {start}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if (nr, nc) not in seen and layout.is_walkable(nr, nc):
                seen.add((nr, nc))
                queue.append((nr, nc))
    return seen


def test_store_a_loads():
    layout = load_layout("data/layouts/store_a.json")
    assert layout.width == 20 and layout.height == 11
    assert layout.find("@") == (1, 1)


def test_store_b_loads():
    layout = load_layout("data/layouts/store_b.json")
    assert layout.width == 22 and layout.height == 13
    assert layout.find("@") == (11, 1)
    assert layout.find("$") == (11, 20)


@pytest.mark.parametrize("path", LAYOUT_FILES)
def test_layout_passes_validation(path):
    validate(load_layout(path))


@pytest.mark.parametrize("path", LAYOUT_FILES)
def test_every_bay_is_reachable(path):
    layout = load_layout(path)
    for bay_id in layout.bays:
        assert layout.access_points(bay_id)


@pytest.mark.parametrize("path", LAYOUT_FILES)
def test_entrance_connects_to_every_bay_and_the_checkout(path):
    layout = load_layout(path)
    cells = reachable_cells(layout)
    assert layout.find("$") in cells
    for bay_id in layout.bays:
        assert any(point in cells for point in layout.access_points(bay_id))
