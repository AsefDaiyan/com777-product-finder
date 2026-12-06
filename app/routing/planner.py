"""Shortest walking routes through a store.

The shop floor is a grid. Dijkstra gives walking distances, and the order of
stops is chosen with nearest-neighbour followed by 2-opt. A shopper starts at
the entrance and finishes at the checkout.

A stop is a single floor cell: the spot in front of the shelf where the item
sits (see pickup_cell). Using real cells keeps every route a continuous walk.
"""
import heapq
import itertools
import zlib

STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def dijkstra(layout, source):
    """Walking distance from `source` (row, col) to every reachable cell."""
    dist = {source: 0}
    queue = [(0, source)]
    while queue:
        d, (r, c) = heapq.heappop(queue)
        if d > dist[(r, c)]:
            continue
        for dr, dc in STEPS:
            nxt = (r + dr, c + dc)
            if layout.is_walkable(*nxt) and d + 1 < dist.get(nxt, float("inf")):
                dist[nxt] = d + 1
                heapq.heappush(queue, (d + 1, nxt))
    return dist


def shortest_path(layout, source, goal):
    """List of cells from source to goal, or None if the goal cannot be reached."""
    dist = {source: 0}
    came_from = {}
    queue = [(0, source)]
    while queue:
        d, cell = heapq.heappop(queue)
        if cell == goal:
            break
        if d > dist[cell]:
            continue
        r, c = cell
        for dr, dc in STEPS:
            nxt = (r + dr, c + dc)
            if layout.is_walkable(*nxt) and d + 1 < dist.get(nxt, float("inf")):
                dist[nxt] = d + 1
                came_from[nxt] = cell
                heapq.heappush(queue, (d + 1, nxt))
    if goal not in dist:
        return None
    path = [goal]
    while path[-1] != source:
        path.append(came_from[path[-1]])
    return path[::-1]


class Floor:
    """Walking distances between every cell where a shopper might stop."""

    def __init__(self, layout):
        self.layout = layout
        self.start = layout.find("@")
        self.end = layout.find("$")
        cells = {self.start, self.end}
        for bay_id in layout.bays:
            cells.update(layout.access_points(bay_id))
        self.cells = sorted(cells)
        self._steps = {}
        for cell in self.cells:
            dist = dijkstra(layout, cell)
            for other in self.cells:
                self._steps[(cell, other)] = dist[other]

    def steps(self, a, b):
        return self._steps[(a, b)]


def pickup_cell(layout, bay_id, key):
    """The cell in front of the shelf where a product is picked up.

    The same product (same key) always maps to the same cell, and different
    products in a bay are spread along it.
    """
    points = layout.access_points(bay_id)
    return points[zlib.crc32(str(key).encode("utf-8")) % len(points)]


def route_length(order, floor):
    """Total steps for entrance -> each stop in `order` -> checkout."""
    path = [floor.start] + list(order) + [floor.end]
    return sum(floor.steps(a, b) for a, b in zip(path, path[1:]))


def list_order_route(items):
    """Baseline: walk to the items in the order they were written down."""
    return list(items)


def nearest_neighbour(items, floor):
    """Always walk to the closest item that is still left."""
    left = list(items)
    order = []
    here = floor.start
    while left:
        best = min(left, key=lambda cell: floor.steps(here, cell))
        left.remove(best)
        order.append(best)
        here = best
    return order


def two_opt(order, floor):
    """Reverse stretches of the route while that makes it shorter."""
    best = list(order)
    best_len = route_length(best, floor)
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                trial = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                trial_len = route_length(trial, floor)
                if trial_len < best_len:
                    best, best_len = trial, trial_len
                    improved = True
    return best


def plan_route(items, floor):
    """Nearest-neighbour start, then 2-opt clean-up."""
    return two_opt(nearest_neighbour(items, floor), floor)


def exact_route(items, floor, limit=8):
    """Try every order. Only for short lists, used to check the heuristic."""
    if len(items) > limit:
        raise ValueError(f"Exact search is limited to {limit} items")
    best = min(itertools.permutations(items), key=lambda p: route_length(p, floor))
    return list(best)


def route_cells(order, floor):
    """Every cell walked, in order, for drawing the route on the map."""
    stops = [floor.start] + list(order) + [floor.end]
    cells = [floor.start]
    for a, b in zip(stops, stops[1:]):
        cells.extend(shortest_path(floor.layout, a, b)[1:])
    return cells
