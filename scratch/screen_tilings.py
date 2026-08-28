"""How rigid is a chain residue? Count the finish tilings of its complement.

A chain PC is three bridge placements (twelve cells) then seven finish
placements (twenty-eight cells). The finish draws on ``{bridge-end hold H'} +
bag 3`` -- eight pieces, seven placed, one left in hold -- so the placed
multiset is one of each tetromino (the leftover is H') or two H' and no X.

T-parity picks between them. A 4x10 region is checkerboard-balanced and only T
is unbalanced, so the ten placed pieces must contain an even number of Ts:

  * residue balanced (bridge placed no T): one-of-each is impossible. The
    finish must leave bag 3's T in hold -- multiset "two H', no T" -- or, when
    H' is itself a T, place both.
  * residue unbalanced (bridge placed the T): one-of-each works, the finish is
    exactly bag 3, and hold is never touched, so H' is unconstrained.

Usage:  py -3 scratch/screen_tilings.py [max-residue-rows] [limit]
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict

from tiling_count import COLS, PIECES, ROWS, cells_mask, count_tilings, placements, region

FULL = region()
ROW_MASK = (1 << COLS) - 1


def supported_mask(mask: int) -> bool:
    for row in range(ROWS - 1):
        if ((mask >> (row * COLS)) & ROW_MASK) & ~((mask >> ((row + 1) * COLS)) & ROW_MASK):
            return False
    return True


def mask_cells(mask: int):
    return frozenset(
        (r, c) for r in range(ROWS) for c in range(COLS)
        if mask >> (r * COLS + c) & 1
    )


def render(mask: int) -> str:
    return "\n".join(
        "".join("#" if mask >> (r * COLS + c) & 1 else "." for c in range(COLS))
        for r in range(ROWS)
    )


def enumerate_residues(max_rows: int):
    """``{mask: {multiset}}`` for supported unions of three tetrominoes.

    ``max_rows`` confines the residue to that many bottom rows, which is the
    "flat" screen: a residue that reaches the top of the region leaves the
    finish a shape it has to build around.
    """
    allowed = 0
    for row in range(ROWS - max_rows, ROWS):
        allowed |= ROW_MASK << (row * COLS)
    place = {
        piece: [cells_mask(shape) for shape in placements(piece, FULL)
                if cells_mask(shape) & ~allowed == 0]
        for piece in PIECES
    }
    level = {0: {()}}
    for _ in range(3):
        nxt = defaultdict(set)
        for mask, multisets in level.items():
            for piece in PIECES:
                for pmask in place[piece]:
                    if mask & pmask:
                        continue
                    combined = mask | pmask
                    for multiset in multisets:
                        nxt[combined].add(tuple(sorted(multiset + (piece,))))
        level = nxt
    return {
        mask: {"".join(m) for m in multisets}
        for mask, multisets in level.items()
        if supported_mask(mask)
    }


def finish_table(complement):
    """``{H': [(multiset, tilings)]}`` -- every legal finish multiset."""
    one_each = count_tilings(complement, PIECES)
    table = {}
    for held in PIECES:
        options = []
        if one_each:
            options.append((PIECES, one_each))
        for missing in PIECES:
            if missing == held:
                continue
            multiset = "".join(sorted(PIECES.replace(missing, "", 1) + held))
            n = count_tilings(complement, multiset)
            if n:
                options.append((multiset, n))
        table[held] = options
    return table


def main():
    max_rows = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    started = time.time()
    residues = enumerate_residues(max_rows)
    print(f"{len(residues)} supported residues inside the bottom {max_rows} rows"
          f" ({time.time() - started:.0f}s)", flush=True)
    scored = []
    for index, (mask, multisets) in enumerate(residues.items()):
        table = finish_table(FULL - mask_cells(mask))
        holds = sum(1 for options in table.values() if options)
        total = sum(n for options in table.values() for _m, n in options)
        worst = min(sum(n for _m, n in table[h]) for h in PIECES)
        scored.append((holds, worst, total, mask, sorted(multisets), table))
        if index % 250 == 249:
            print(f"  scored {index + 1}/{len(residues)} "
                  f"({time.time() - started:.0f}s)", flush=True)
    scored.sort(key=lambda item: (-item[0], -item[1], -item[2]))
    print()
    print(f"holds-covered histogram: "
          f"{dict(sorted(defaultdict(int, {h: sum(1 for s in scored if s[0] == h) for h in range(8)}).items()))}")
    print()
    for holds, worst, total, mask, multisets, table in scored[:limit]:
        print(f"--- mask={mask} holds={holds}/7 worst={worst} total={total}")
        print(render(mask))
        print(f"  bridge multisets: {multisets}")
        for held in PIECES:
            options = table[held]
            print(f"    H'={held}: " +
                  (", ".join(f"{m}x{n}" for m, n in options) or "NONE"))
        print(flush=True)
    with open(f"scratch/screen_rows{max_rows}.json", "w", newline="\n") as handle:
        json.dump([
            {"mask": mask, "holds": holds, "worst": worst, "total": total,
             "bridge_multisets": multisets,
             "finish": {h: [[m, n] for m, n in table[h]] for h in PIECES}}
            for holds, worst, total, mask, multisets, table in scored
        ], handle)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
