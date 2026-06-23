"""Measure PC chain depth UNDER a committed opener, vs free first-PC choice.

The free study (chain_eval.py) lets the chain solver pick any first PC. This
study fixes the first move to the promoted coverage-optimal opener (hold->O col0
for T,-,OSILZ,1) and measures how deep the chain then runs. The first PC must
complete the partial region the opener leaves; everything after the first PC
clears is free (full foresight), identical to the free study.

It reuses the exact RNG seed and sampler of chain_eval.py, so sample i here is
the SAME concrete continuation as sample i there -> a paired comparison of
committed_depth[i] vs free_depth[i].
"""
from __future__ import annotations

import random
import sys
import time
from collections import Counter

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.cost import DEFAULT_HANDLING, clone_board, replay_inputs
from ttr.agent.input_planner import cached_legal_locks
from ttr.agent.blitz import solve_rust_pc_chain
from ttr.agent.blitz.rust_core import _bottom_region_mask

BAG = "IJLOSTZ"

# The promoted opener for T,-,OSILZ,1: use hold (empty -> swaps T to hold and
# brings O current), drop O flat at column 0. Matched on the boundary board.
OPENER_KEY = ("O", 0, 0, True)  # (piece, final_rot, final_col, used_hold)


def sample_continuation(rng: random.Random, missing: str, *, bags: int) -> str:
    out = [missing]
    for _ in range(bags):
        bag = list(BAG)
        rng.shuffle(bag)
        out.append("".join(bag))
    return "".join(out)


def find_opener_lock(board):
    for lock in cached_legal_locks(
        board, allow_hold=True, handling=DEFAULT_HANDLING, include_soft_drop=False
    ):
        if (
            lock.piece == OPENER_KEY[0]
            and lock.final_rot == OPENER_KEY[1]
            and lock.final_col == OPENER_KEY[2]
            and lock.used_hold == OPENER_KEY[3]
            and lock.board.lock_metadata[-1].lines_cleared == 0
        ):
            return lock
    raise SystemExit(f"committed opener {OPENER_KEY} not legal on boundary")


def main(argv: list[str]) -> int:
    boundary = argv[0] if argv else "T,-,OSILZ,1"
    samples = int(argv[1]) if len(argv) > 1 else 200
    max_pcs = int(argv[2]) if len(argv) > 2 else 8
    rng = random.Random(1234)

    current, hold, preview, bag_index = _parse_blitz_rust_boundary(boundary)
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    opener = find_opener_lock(board)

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
        # Commit the opener on the concrete board, then chain from the partial
        # post-opener state (its occupied cells all sit in the bottom 4 region).
        post = replay_inputs(b, opener.input_sequence, handling=DEFAULT_HANDLING)
        root_mask = _bottom_region_mask(post, 4)
        if root_mask is None:
            depths[0] += 1
            reasons["opener_left_region"] += 1
            print(f"  [{i}/{samples}] depth=0 stop=opener_left_region "
                  f"sec={time.perf_counter()-t0:.0f}", file=sys.stderr, flush=True)
            continue
        result = solve_rust_pc_chain(
            post,
            max_pcs=max_pcs,
            max_total_locks=(max_pcs + 1) * 10,
            preview_pieces=16,
            max_locks=10,
            max_lines=4,
            candidate_limit=64,
            branch_limit=16,
            max_states=80_000,
            signatures="any",
            root_initial_mask=root_mask,
        )
        depths[result.all_clears] += 1
        reasons[result.stopped_reason] += 1
        print(f"  [{i}/{samples}] depth={result.all_clears} stop={result.stopped_reason} "
              f"sec={time.perf_counter()-t0:.0f}", file=sys.stderr, flush=True)

    n = samples
    print(f"\nboundary={boundary} committed-opener={OPENER_KEY} samples={n} max_pcs={max_pcs}")
    mean = sum(d * c for d, c in depths.items()) / n
    print(f"mean chain depth = {mean:.2f}")
    print("depth distribution:")
    for d in sorted(depths):
        print(f"  {d} PCs: {depths[d]:4d}  ({depths[d]/n:.1%})")
    print("stop reasons:", dict(reasons))
    for k in (1, 2, 3, 5, max_pcs):
        atleast = sum(c for d, c in depths.items() if d >= k)
        print(f"  >= {k} PCs: {atleast/n:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
