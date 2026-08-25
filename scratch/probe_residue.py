"""Screen 12-cell residues for a seven-placement, one-full-bag completion.

At any empty board, playing out the rest of the current bag (k = (1-phase) mod 7
placements, all of them certain) lands the board at a phase-1 boundary with a
COMPLETE fresh bag visible. For the landing phase of the committed opener
(phase 5) that bridge is three placements = twelve cells, and the remaining
seven placements of a four-line PC come out of that one fresh bag.

So a chain library needs a twelve-cell residue that a full bag can finish. This
screens candidate residues by the fraction of bag orderings that complete.

    py -3 scratch/probe_residue.py <orderings-per-residue> [hold]
"""
import itertools
import random
import sys
import time

from ttr.agent.blitz.rust_core import solve_rust_pc_boundary

PIECES = "IJLOSTZ"
REGION = 4
COMPLETION_LOCKS = 7


def mask_of(cells):
    """cells are (local_row, col) with local_row 0 = top of the 4-row region."""
    mask = 0
    for row, col in cells:
        mask |= 1 << (row * 10 + col)
    return mask


def rect(rows, cols):
    return [(r, c) for r in rows for c in cols]


CANDIDATES = {
    # bottom two rows, left six columns
    "left_2x6": rect((2, 3), range(6)),
    # bottom two rows, right six columns
    "right_2x6": rect((2, 3), range(4, 10)),
    # bottom two rows, middle six
    "mid_2x6": rect((2, 3), range(2, 8)),
    # bottom row full + two cells: bottom row (10) plus 2 above at the left
    "floor_plus2L": rect((3,), range(10)) + [(2, 0), (2, 1)],
    "floor_plus2R": rect((3,), range(10)) + [(2, 8), (2, 9)],
    "floor_plus2M": rect((3,), range(10)) + [(2, 4), (2, 5)],
    # three full columns on the left (4 rows x 3 cols)
    "left_4x3": rect(range(4), range(3)),
    "right_4x3": rect(range(4), range(7, 10)),
    # bottom three rows, left four columns
    "left_3x4": rect((1, 2, 3), range(4)),
    "right_3x4": rect((1, 2, 3), range(6, 10)),
    # split: bottom two rows left three + bottom two rows right three
    "split_2x3x2": rect((2, 3), range(3)) + rect((2, 3), range(7, 10)),
}


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    hold = sys.argv[2] if len(sys.argv) > 2 else "-"
    rng = random.Random(20260825)
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    sample = [rng.choice(orders) for _ in range(count)]
    for name, cells in CANDIDATES.items():
        assert len(set(cells)) == 12, (name, len(set(cells)))
        mask = mask_of(cells)
        solved = 0
        started = time.perf_counter()
        for order in sample:
            result = solve_rust_pc_boundary(
                current=order[0],
                hold=None if hold == "-" else hold,
                preview=order[1:],
                bag_index=1,
                initial_mask=mask,
                max_locks=COMPLETION_LOCKS,
                max_lines=REGION,
                candidate_limit=64,
                max_states=200_000,
                signatures="any",
                include_soft_drop=True,
            )
            solved += bool(result.plans)
        elapsed = time.perf_counter() - started
        print(
            f"{name:>14} mask={mask:<20} solved={solved}/{count} "
            f"= {solved / count:6.1%}  {elapsed / count:.2f}s/solve",
            flush=True,
        )


if __name__ == "__main__":
    main()
