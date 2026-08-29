"""How many ways does the PCO residue split 3 + 3, and how reachable are they?

The chain rebuilds the opener's OWN residue from a bag-phase-5 empty board:
three placements out of the tail of bag 2 (with the landing hold), three out of
the head of bag 3, then the four-lock completion. This sizes the middle of that
-- the twelve-cell half-residues the first three placements can leave.
"""
import itertools
import sys

from tiling_count import PIECES, count_tilings, list_tilings
from build_opener_routes import pattern_cells
from ttr.agent.blitz.patterns import STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I

REGION_TOP = 36


def region_cells(pattern):
    return frozenset((row - REGION_TOP, col) for row, col in pattern_cells(pattern))


def render(cells, mark="#"):
    return "\n".join(
        "".join(mark if (r, c) in cells else "." for c in range(10))
        for r in range(4)
    )


def six_piece_tilings(residue):
    """Every tiling of the residue by six tetrominoes, repeats allowed.

    Repeats matter here and did not for the opener: the opener's six pieces are
    a bag minus one, so one of each. The chain's six come from the tail of one
    bag and the head of the next, with a hold buffer on each side, so a letter
    can appear twice.
    """
    out = []
    for combo in itertools.combinations_with_replacement(PIECES, 6):
        out.extend(list_tilings(residue, "".join(combo)))
    return out


def halves(residue):
    """``{twelve-cell half: how many tilings put those three pieces first}``.

    A half is any three pieces of any six-piece tiling: the other three are the
    complement's tiling by construction, so no separate check is needed.
    """
    found = {}
    for tiling in six_piece_tilings(residue):
        for chosen in itertools.combinations(range(6), 3):
            cells = frozenset().union(*(tiling[index][1] for index in chosen))
            found[cells] = found.get(cells, 0) + 1
    return found


def main():
    for name, pattern in (("standard", STANDARD_PCO_HOLD_I),
                          ("mirrored", MIRRORED_PCO_HOLD_I)):
        residue = region_cells(pattern)
        table = halves(residue)
        print(f"=== {name}: {len(table)} twelve-cell halves whose complement tiles")
        best = sorted(table.items(), key=lambda kv: -kv[1])[:4]
        for cells, count in best:
            print(f"  complement tilings {count}")
            print(render(cells, "1").replace("\n", "\n  "))
        print(f"  total (half, complement-tiling) pairs: {sum(table.values())}")
        print(flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
