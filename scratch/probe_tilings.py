"""How rigid is a chain residue? Count the tilings of its complement."""
import itertools
import sys

from tiling_count import PIECES, count_tilings, region, render

FULL = region()


def report(name, residue_cells):
    complement = FULL - residue_cells
    print(f"=== {name} ===")
    print(render(residue_cells))
    print(f"residue {len(residue_cells)} cells, complement {len(complement)}")
    # the residue itself: can three tetrominoes tile it, and how many ways?
    res = 0
    for combo in itertools.combinations_with_replacement(PIECES, 3):
        res += count_tilings(residue_cells, "".join(combo))
    print(f"  residue tilings by 3 tetrominoes (any multiset): {res}")
    one_each = count_tilings(complement, PIECES)
    print(f"  complement tilings, one of each: {one_each}")
    doubles = {}
    for double in PIECES:
        for missing in PIECES:
            if missing == double:
                continue
            multiset = "".join(sorted(PIECES.replace(missing, "") + double))
            n = count_tilings(complement, multiset)
            if n:
                doubles[(double, missing)] = n
    print(f"  complement tilings, doubled/missing multisets: "
          f"{sum(doubles.values())} over {len(doubles)} multisets")
    if doubles:
        top = sorted(doubles.items(), key=lambda kv: -kv[1])[:6]
        print(f"    top: {top}")
    print()


def main():
    # A 4x3 block against the left wall -- complement is a clean 4x7 rectangle.
    report("left 4x3 block", frozenset((r, c) for r in range(4) for c in range(3)))
    # The same block in the middle: complement is two rectangles.
    report("mid 4x3 block", frozenset((r, c) for r in range(4) for c in range(3, 6)))
    # Flat two-row residue: bottom row plus two cells.
    report("bottom row + 2 left",
           frozenset((3, c) for c in range(10)) | {(2, 0), (2, 1)})
    report("bottom row + 2 mid",
           frozenset((3, c) for c in range(10)) | {(2, 4), (2, 5)})
    # A 12-cell flat slab: rows 2-3 columns 0-5 minus nothing = 2x6
    report("bottom-left 2x6 slab",
           frozenset((r, c) for r in (2, 3) for c in range(6)))
    report("bottom-mid 2x6 slab",
           frozenset((r, c) for r in (2, 3) for c in range(2, 8)))
    # Three flat columns of height 4 split 2/1
    report("left 4x2 + right 4x1",
           frozenset((r, c) for r in range(4) for c in (0, 1))
           | frozenset((r, 9) for r in range(4)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
