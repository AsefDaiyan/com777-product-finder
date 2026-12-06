"""Loads a store layout from a JSON file and checks that it makes sense."""
import json
from dataclasses import dataclass

WALKABLE = {".", "@", "$"}


@dataclass
class Layout:
    name: str
    grid: list[str]
    bays: dict[str, dict]

    @property
    def height(self):
        return len(self.grid)

    @property
    def width(self):
        return len(self.grid[0])

    def find(self, symbol):
        """Return (row, col) of the cell that holds this symbol."""
        cells = [(r, c) for r, row in enumerate(self.grid)
                 for c, ch in enumerate(row) if ch == symbol]
        return cells[0]

    def is_walkable(self, r, c):
        return (0 <= r < self.height and 0 <= c < self.width
                and self.grid[r][c] in WALKABLE)

    def access_points(self, bay_id):
        """Walkable cells next to any cell of this bay (up, down, left, right)."""
        points = set()
        for r, row in enumerate(self.grid):
            for c, ch in enumerate(row):
                if ch == bay_id:
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        if self.is_walkable(r + dr, c + dc):
                            points.add((r + dr, c + dc))
        return sorted(points)


def load_layout(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    layout = Layout(data["name"], data["grid"], data["bays"])
    validate(layout)
    return layout


def validate(layout):
    """Stop early with a clear message if a layout file is wrong."""
    if len({len(row) for row in layout.grid}) != 1:
        raise ValueError("All grid rows must have the same length")
    joined = "".join(layout.grid)
    for symbol, name in (("@", "entrance"), ("$", "checkout")):
        if joined.count(symbol) != 1:
            raise ValueError(f"Layout needs exactly one {name} ({symbol})")
    for bay_id in layout.bays:
        if bay_id not in joined:
            raise ValueError(f"Bay {bay_id} is defined but not on the map")
        if not layout.access_points(bay_id):
            raise ValueError(f"Bay {bay_id} has no walkable cell next to it")
    for ch in set(joined) - WALKABLE - {"#"}:
        if ch not in layout.bays:
            raise ValueError(f"Map symbol {ch} has no bay definition")
