"""Every 16-cell residue stage A could leave, and the piece multisets tiling it.

The frontier walk in ``probe_constrained_reach`` proposes shapes, but its
frontier is capped at 400 states a level and every landing saturates that cap,
so its reach sets are a biased 400-sample of something larger and the count of
distinct shapes it reports says more about the cap than about the structure.

This enumerates the universe instead, and exactly. Stage A never clears a line,
so its four placements are four real tetrominoes tiling the residue's sixteen
cells; a residue with a buried empty cell cannot be filled by a stage that only
drops, and every shape the conversion screen measured is flat. So the universe
is the flat 16-cell masks -- column heights 0..4 summing to 16, 587,400 of them
-- filtered to those four tetrominoes can tile.

For each surviving mask it records the SET of four-piece multisets that tile
it. That set is the exact necessary condition on reach: a landing whose four
leftovers are not one of those multisets cannot build the shape, whatever the
order. It is not sufficient -- order, hold and the final swap still have to
work out -- so it gives an upper bound that a real build has to confirm.

Memoised on the remaining cells, with the multiset set held as an integer
bitset over the multisets of that size (7, 28, 84, 210), which is what keeps
the memo to one machine word an entry instead of a set of strings.
"""
from __future__ import annotations

import itertools
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from build_opener_routes import piece_placements

PIECES = "IJLOSTZ"
ROWS = 4
COLS = 10

# Multisets of each size, and the index of "this multiset plus one piece".
MULTISETS = [
    tuple("".join(c) for c in itertools.combinations_with_replacement(PIECES, k))
    for k in range(5)
]
INDEX = [{m: i for i, m in enumerate(level)} for level in MULTISETS]
ADD = [
    {piece: tuple(INDEX[k + 1]["".join(sorted(m + piece))]
                  for m in MULTISETS[k])
     for piece in PIECES}
    for k in range(4)
]


def _placements() -> list[list[tuple[int, str]]]:
    """``by_cell[i]`` -- every tetromino placement covering cell ``i``."""
    cells = frozenset((r, c) for r in range(ROWS) for c in range(COLS))
    by_cell: list[list[tuple[int, str]]] = [[] for _ in range(ROWS * COLS)]
    for piece in PIECES:
        for placement in piece_placements(piece, cells):
            mask = sum(1 << (r * COLS + c) for r, c in placement)
            for r, c in placement:
                by_cell[r * COLS + c].append((mask, piece))
    return by_cell


BY_CELL = _placements()


def flat_masks(cells: int = 16):
    """Masks whose columns are filled from the bottom up, ``cells`` cells total."""
    def walk(col, remaining, mask):
        if col == COLS:
            if remaining == 0:
                yield mask
            return
        for height in range(min(ROWS, remaining) + 1):
            column = 0
            for row in range(ROWS - height, ROWS):
                column |= 1 << (row * COLS + col)
            yield from walk(col + 1, remaining - height, mask | column)
    return walk(0, cells, 0)


def build_universe(cells: int = 16) -> dict[int, int]:
    """``{mask: bitset over MULTISETS[cells // 4]}`` for every tileable mask."""
    memo: dict[int, int] = {}

    def solve(remaining: int, depth: int) -> int:
        if remaining == 0:
            return 1
        cached = memo.get(remaining)
        if cached is not None:
            return cached
        low = (remaining & -remaining).bit_length() - 1
        out = 0
        for placement, piece in BY_CELL[low]:
            if placement & remaining != placement:
                continue
            below = solve(remaining ^ placement, depth - 1)
            if not below:
                continue
            table = ADD[depth - 1][piece]
            bits = below
            while bits:
                bit = bits & -bits
                out |= 1 << table[bit.bit_length() - 1]
                bits ^= bit
        memo[remaining] = out
        return out

    depth = cells // 4
    universe = {}
    for mask in flat_masks(cells):
        bits = solve(mask, depth)
        if bits:
            universe[mask] = bits
    return universe


def multisets_of(bits: int, size: int = 4) -> list[str]:
    out = []
    while bits:
        bit = bits & -bits
        out.append(MULTISETS[size][bit.bit_length() - 1])
        bits ^= bit
    return out


if __name__ == "__main__":
    import time
    started = time.time()
    universe = build_universe()
    print(f"flat 16-cell masks tileable by four tetrominoes: {len(universe)}")
    counts = sorted(bin(b).count("1") for b in universe.values())
    print(f"multisets per mask: min {counts[0]}, median "
          f"{counts[len(counts) // 2]}, max {counts[-1]}")
    print(f"{time.time() - started:.1f}s")


def complement_tilings(masks, cap: int = 200) -> dict[int, int]:
    """``{mask: tilings of its 24 free cells by six tetrominoes}``, capped.

    The hard half of the screen, and the one that was missing. The two shapes
    the multiset cover ranked first both converted **0/25**: their free region
    admits no six-tetromino tiling at all, and no bag-3 ordering rescues that.
    Every shape the conversion screen has measured above zero has a tileable
    complement, and the one with 51 tilings converts 0.440 against 0.48-1.00
    for the ones at the 200 cap.

    Repeats are allowed even though stage B places six DISTINCT letters, and
    that is deliberate. The distinct-letter version -- "which piece can be
    withheld" -- does not predict conversion at all: five shapes converting
    0.760-0.880 can withhold nothing. Stage B clears lines as it fills, and a
    lock placed after a clear does not occupy a tetromino-shaped set of the
    original region, so exact cover is a screen with false negatives rather
    than a model. Taken as a screen it earns its place; taken as a model it
    does not.
    """
    memo: dict[int, int] = {}
    full = (1 << (ROWS * COLS)) - 1

    def count(remaining: int) -> int:
        if remaining == 0:
            return 1
        cached = memo.get(remaining)
        if cached is not None:
            return cached
        low = (remaining & -remaining).bit_length() - 1
        total = 0
        for placement, _piece in BY_CELL[low]:
            if placement & remaining != placement:
                continue
            total += count(remaining ^ placement)
            if total >= cap:
                total = cap
                break
        memo[remaining] = total
        return total

    return {mask: count(full & ~mask) for mask in masks}
