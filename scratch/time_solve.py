"""Timing/coverage of the seven-placement completion at several solver budgets."""
import itertools
import random
import sys
import time

from ttr.agent.blitz.rust_core import solve_rust_pc_boundary

PIECES = "IJLOSTZ"


def mask_of(cells):
    m = 0
    for r, c in cells:
        m |= 1 << (r * 10 + c)
    return m


def rect(rows, cols):
    return [(r, c) for r in rows for c in cols]


NAME = sys.argv[1] if len(sys.argv) > 1 else "left_2x6"
COUNT = int(sys.argv[2]) if len(sys.argv) > 2 else 6
CAND = int(sys.argv[3]) if len(sys.argv) > 3 else 20
STATES = int(sys.argv[4]) if len(sys.argv) > 4 else 12000
SOFT = int(sys.argv[5]) if len(sys.argv) > 5 else 1

CANDIDATES = {
    "left_2x6": rect((2, 3), range(6)),
    "right_2x6": rect((2, 3), range(4, 10)),
    "mid_2x6": rect((2, 3), range(2, 8)),
    "floor_plus2L": rect((3,), range(10)) + [(2, 0), (2, 1)],
    "floor_plus2R": rect((3,), range(10)) + [(2, 8), (2, 9)],
    "floor_plus2M": rect((3,), range(10)) + [(2, 4), (2, 5)],
    "left_4x3": rect(range(4), range(3)),
    "right_4x3": rect(range(4), range(7, 10)),
    "left_3x4": rect((1, 2, 3), range(4)),
    "right_3x4": rect((1, 2, 3), range(6, 10)),
    "split_2x3x2": rect((2, 3), range(3)) + rect((2, 3), range(7, 10)),
    "empty": [],
}

cells = CANDIDATES[NAME]
mask = mask_of(cells)
locks = (40 - len(cells)) // 4
rng = random.Random(20260825)
orders = ["".join(p) for p in itertools.permutations(PIECES)]
sample = [rng.choice(orders) for _ in range(COUNT)]
solved = 0
started = time.perf_counter()
for order in sample:
    r = solve_rust_pc_boundary(
        current=order[0],
        hold=None,
        preview=order[1:],
        bag_index=1,
        initial_mask=mask,
        max_locks=locks,
        max_lines=4,
        candidate_limit=CAND,
        max_states=STATES,
        signatures="any",
        include_soft_drop=bool(SOFT),
    )
    solved += bool(r.plans)
elapsed = time.perf_counter() - started
print(
    f"{NAME} cells={len(cells)} locks={locks} mask={mask} "
    f"cand={CAND} states={STATES} soft={SOFT} "
    f"solved={solved}/{COUNT} {elapsed / COUNT:.2f}s/solve"
)
