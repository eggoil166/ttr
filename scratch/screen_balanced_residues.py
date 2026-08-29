"""Which opener residues can spare their T?

Parity binds stage 1 and nothing else. A setup route never clears a line, so
its six placements are six real tetrominoes tiling the residue's 24 cells; only
the T is checkerboard-unbalanced, so a residue unbalanced by two needs an odd
number of Ts among the six, and one bag supplies one. The T is then always
placed and can never be withheld -- which is what the PCO shape does.

Parity does NOT bind stage 2: a completion clears lines, and a lock placed
after a clear is not a tetromino in the original region, so its four pieces do
not tile the sixteen free cells. That is why the opener converts 85% where a
static parity argument would cap it at 4/7, and it is why the ONLY place a
different shape can help is stage 1.

Enumerated by HEIGHT PROFILE rather than by unions of placements. A union walk
revisits the same mask through every order that reaches it and blows up -- 28
million masks at four pieces of six. A residue with no covered cells is exactly
a column-height profile summing to 24, of which there are a few thousand, and
each is one exact-cover test away from an answer. Shapes with one pocket (the
PCO residue has exactly one) are the same profiles at 25 cells with one
supported cell removed.

    py -3 scratch/screen_balanced_residues.py [report]
"""
from __future__ import annotations

import sys
import time
from collections import Counter
from functools import lru_cache

from build_chain_routes import cells_to_mask, multiset_tilings, region_cells
from tiling_count import placements
from ttr.agent.blitz.patterns import MIRRORED_PCO_HOLD_I, STANDARD_PCO_HOLD_I

COLS = 10
ROWS = 4
NO_T = "IJLOSZ"
FULL = frozenset((r, c) for r in range(ROWS) for c in range(COLS))
_PLACEMENTS = {
    piece: [cells_to_mask(shape) for shape in placements(piece, FULL)]
    for piece in "IJLOSTZ"
}


def profiles(total: int):
    """Every column-height profile in 0..4 summing to ``total``."""
    out = []
    stack = [([], 0)]
    while stack:
        heights, used = stack.pop()
        column = len(heights)
        if column == COLS:
            if used == total:
                out.append(tuple(heights))
            continue
        remaining = COLS - column - 1
        for height in range(5):
            if used + height + 4 * remaining < total or used + height > total:
                continue
            stack.append((heights + [height], used + height))
    return out


def profile_mask(heights) -> int:
    mask = 0
    for col, height in enumerate(heights):
        for row in range(ROWS - height, ROWS):
            mask |= 1 << (row * COLS + col)
    return mask


def imbalance(mask: int) -> int:
    black = sum(
        1 for r in range(ROWS) for c in range(COLS)
        if mask >> (r * COLS + c) & 1 and (r + c) % 2 == 0
    )
    return 2 * black - bin(mask).count("1")


@lru_cache(maxsize=None)
def t_free_tilings(mask: int, cap: int = 8) -> int:
    """How many ways six T-free tetrominoes tile ``mask``, up to ``cap``.

    Exact cover driven from the lowest uncovered cell: whichever piece covers
    it must do so, so the walk cannot produce the same tiling twice and cannot
    revisit a mask through a different order -- which is what made the union
    walk explode.
    """
    total = 0

    def walk(uncovered: int, depth: int) -> None:
        nonlocal total
        if total >= cap:
            return
        if not uncovered:
            if depth == 6:
                total += 1
            return
        if depth == 6:
            return
        low = (uncovered & -uncovered).bit_length() - 1
        for piece in NO_T:
            for pmask in _PLACEMENTS[piece]:
                if pmask >> low & 1 and not pmask & ~uncovered:
                    walk(uncovered & ~pmask, depth + 1)

    walk(mask, 0)
    return total


def render(mask: int) -> str:
    return "\n".join(
        "    " + "".join(
            "#" if mask >> (r * COLS + c) & 1 else "." for c in range(COLS))
        for r in range(ROWS)
    )


def main():
    report = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    started = time.time()
    flat = profiles(24)
    print(f"{len(flat)} flat height profiles of 24 cells "
          f"({time.time() - started:.1f}s)", flush=True)
    tally = Counter()
    keepers = []
    for heights in flat:
        mask = profile_mask(heights)
        tally["profiles"] += 1
        if imbalance(mask):
            tally["unbalanced"] += 1
            continue
        tally["balanced"] += 1
        count = t_free_tilings(mask)
        if count:
            tally["t_free_tileable"] += 1
            keepers.append((count, mask))
    print(f"  balanced: {tally['balanced']}/{tally['profiles']}")
    print(f"  and T-free tileable: {tally['t_free_tileable']}")

    for name, pattern in (("standard", STANDARD_PCO_HOLD_I),
                          ("mirrored", MIRRORED_PCO_HOLD_I)):
        pco = cells_to_mask(region_cells(pattern))
        print(f"  PCO {name}: imbalance {imbalance(pco)}, "
              f"T-free tilings {t_free_tilings(pco)}")

    keepers.sort(key=lambda item: -item[0])
    print(f"\ntop {report} by T-free tilings (the stage-1 freedom):")
    for count, mask in keepers[:report]:
        free = frozenset((r, c) for r in range(ROWS) for c in range(COLS)
                         if not mask >> (r * COLS + c) & 1)
        print(f"  mask={mask} t_free_tilings={count} "
              f"completion tilings={len(multiset_tilings(free, 4))}")
        print(render(mask))
    print(f"\n{time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
