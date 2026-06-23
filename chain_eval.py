"""Measure how deep 4-line PCs chain from a BLITZ boundary.

Samples bag-consistent concrete continuations from the boundary and runs the
Rust chain solver (full-foresight within its preview window) on each, recording
the number of consecutive perfect clears achieved. This is an upper bound on
live belief-play chain depth, and a fast first read on whether a boundary is
chainable at all.
"""
from __future__ import annotations

import random
import sys
import time
from collections import Counter

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.cost import clone_board
from ttr.agent.blitz import solve_rust_pc_chain

BAG = "IJLOSTZ"


def sample_continuation(rng: random.Random, missing: str, *, bags: int) -> str:
    # The visible window holds 6 of the 7 bag pieces; the single missing piece is
    # forced next to complete the bag. Then fresh shuffled bags follow. This
    # keeps the concrete queue bag-consistent (else the solver sees illegal
    # sequences and under-reports PCs).
    out = [missing]
    for _ in range(bags):
        bag = list(BAG)
        rng.shuffle(bag)
        out.append("".join(bag))
    return "".join(out)


def main(argv: list[str]) -> int:
    boundary = argv[0] if argv else "T,-,OSILZ,1"
    samples = int(argv[1]) if len(argv) > 1 else 200
    max_pcs = int(argv[2]) if len(argv) > 2 else 8
    rng = random.Random(1234)

    current, hold, preview, bag_index = _parse_blitz_rust_boundary(boundary)
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)

    visible = current + preview
    missing = sorted(set(BAG) - set(visible))
    if len(missing) != 1:
        raise SystemExit(f"expected exactly one missing bag piece, got {missing}")
    forced = missing[0]

    depths = Counter()
    reasons = Counter()
    t0 = time.perf_counter()
    for i in range(1, samples + 1):
        cont = sample_continuation(rng, forced, bags=max_pcs * 2 + 3)
        b = clone_board(board)
        b._queue = list(board._queue) + list(cont)
        result = solve_rust_pc_chain(
            b,
            max_pcs=max_pcs,
            max_total_locks=(max_pcs + 1) * 10,
            preview_pieces=16,
            max_locks=10,
            max_lines=4,
            candidate_limit=64,
            branch_limit=16,
            max_states=80_000,
            signatures="any",
        )
        depths[result.all_clears] += 1
        reasons[result.stopped_reason] += 1
        print(f"  [{i}/{samples}] depth={result.all_clears} stop={result.stopped_reason} "
              f"sec={time.perf_counter()-t0:.0f}", file=sys.stderr, flush=True)

    n = samples
    print(f"\nboundary={boundary} samples={n} max_pcs={max_pcs}")
    mean = sum(d * c for d, c in depths.items()) / n
    print(f"mean chain depth = {mean:.2f}")
    print("depth distribution:")
    for d in sorted(depths):
        print(f"  {d} PCs: {depths[d]:4d}  ({depths[d]/n:.1%})")
    print("stop reasons:", dict(reasons))
    # Fraction reaching at least k PCs.
    for k in (1, 2, 3, 5, max_pcs):
        atleast = sum(c for d, c in depths.items() if d >= k)
        print(f"  >= {k} PCs: {atleast/n:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
