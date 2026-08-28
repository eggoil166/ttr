"""Tiling counts for chain residues.

A chain finish places SEVEN pieces (28 cells) into the complement of a
twelve-cell bridge residue inside the bottom four rows. The seven come from
``{bridge-end hold} + bag 3``, eight pieces of which one is left in hold, so
the placed multiset is either one of each tetromino (the held piece is the one
left behind) or "two of H', none of X".

Counts every tiling of a region by a given multiset, by exact cover driven from
the lowest uncovered cell.
"""
from __future__ import annotations

import functools
import itertools
from collections import Counter

from ttr.board import CELLS

PIECES = "IJLOSTZ"
ROWS = 4
COLS = 10


@functools.lru_cache(maxsize=None)
def placements(piece: str, cells: frozenset) -> tuple[frozenset, ...]:
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    found = set()
    for offsets in CELLS[piece].values():
        for ar in range(min(rows) - 3, max(rows) + 4):
            for ac in range(min(cols) - 3, max(cols) + 4):
                shape = frozenset((ar + dr, ac + dc) for dr, dc in offsets)
                if shape <= cells:
                    found.add(shape)
    return tuple(sorted(found, key=sorted))


def count_tilings(cells: frozenset, multiset: str, limit: int | None = None) -> int:
    """Number of ways to tile ``cells`` with exactly ``multiset``'s pieces."""
    if len(cells) != 4 * len(multiset):
        return 0
    place = {p: placements(p, cells) for p in set(multiset)}
    total = 0

    def walk(uncovered: frozenset, remaining: tuple[str, ...]) -> None:
        nonlocal total
        if limit is not None and total >= limit:
            return
        if not uncovered:
            total += 1
            return
        if not remaining:
            return
        target = min(uncovered)
        seen = set()
        for index, piece in enumerate(remaining):
            if piece in seen:
                continue
            seen.add(piece)
            rest = remaining[:index] + remaining[index + 1:]
            for shape in place[piece]:
                if target in shape and shape <= uncovered:
                    walk(uncovered - shape, rest)

    walk(cells, tuple(sorted(multiset)))
    return total


def region(rows: int = ROWS, cols: int = COLS) -> frozenset:
    return frozenset((r, c) for r in range(rows) for c in range(cols))


def mask_cells(mask: int, rows: int = ROWS, cols: int = COLS) -> frozenset:
    """Cells of a bottom-region bitmask, row 0 = top of the region."""
    return frozenset(
        (r, c) for r in range(rows) for c in range(cols)
        if mask >> (r * cols + c) & 1
    )


def cells_mask(cells: frozenset, cols: int = COLS) -> int:
    return sum(1 << (r * cols + c) for r, c in cells)


def render(cells: frozenset, rows: int = ROWS, cols: int = COLS) -> str:
    return "\n".join(
        "".join("#" if (r, c) in cells else "." for c in range(cols))
        for r in range(rows)
    )


def list_tilings(cells: frozenset, multiset: str):
    """Every tiling of ``cells`` by ``multiset``, as ``((piece, cells), ...)``."""
    if len(cells) != 4 * len(multiset):
        return ()
    place = {p: placements(p, cells) for p in set(multiset)}
    results = []
    chosen = []

    def walk(uncovered, remaining):
        if not uncovered:
            if not remaining:
                results.append(tuple(chosen))
            return
        if not remaining:
            return
        target = min(uncovered)
        seen = set()
        for index, piece in enumerate(remaining):
            if piece in seen:
                continue
            seen.add(piece)
            rest = remaining[:index] + remaining[index + 1:]
            for shape in place[piece]:
                if target in shape and shape <= uncovered:
                    chosen.append((piece, shape))
                    walk(uncovered - shape, rest)
                    chosen.pop()

    walk(cells, tuple(sorted(multiset)))
    return tuple(results)
