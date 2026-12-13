"""Split helpers and the leakage guard.

Every split in this project is a split of cells, never of rows: cycles from one cell must not
appear on both sides. `assert_disjoint` enforces that, and the tests call it on every split.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations

import pandas as pd


class LeakageError(AssertionError):
    """The same group (cell) appears in more than one split."""


def assert_disjoint(**groups: Iterable[str]) -> None:
    """Raise LeakageError if any id appears in two of the named groups."""
    sets = {name: set(ids) for name, ids in groups.items()}
    for a, b in combinations(sets, 2):
        overlap = sets[a] & sets[b]
        if overlap:
            shown = ", ".join(sorted(overlap)[:5])
            raise LeakageError(f"{len(overlap)} ids in both {a!r} and {b!r}, e.g. {shown}")


def official_split_ids(cells: pd.DataFrame) -> dict[str, list[str]]:
    """Cell ids per split of the paper's split, from the processed cells table."""
    cohort = cells[cells["in_cohort"]]
    return {str(name): sorted(group["cell_id"]) for name, group in cohort.groupby("official_split")}
