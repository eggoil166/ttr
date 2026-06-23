"""Reproduce the sample-9 trap: committed opener 12->1 vs free.

Re-derives the exact concrete continuation for sample index 9 under the shared
seed, then reports the bag-phase / hold trajectory of the committed line so we
can see why hold->O col0 dead-ends there.
"""
from __future__ import annotations

import random

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.cost import DEFAULT_HANDLING, clone_board, replay_inputs
from ttr.agent.input_planner import cached_legal_locks
from ttr.agent.blitz import solve_rust_pc_chain
from ttr.agent.blitz.rust_core import _bottom_region_mask

BAG = "IJLOSTZ"
OPENER_KEY = ("O", 0, 0, True)


def sample_continuation(rng, missing, *, bags):
    out = [missing]
    for _ in range(bags):
        b = list(BAG)
        rng.shuffle(b)
        out.append("".join(b))
    return "".join(out)


def find_opener_lock(board):
    for lock in cached_legal_locks(board, allow_hold=True, handling=DEFAULT_HANDLING, include_soft_drop=False):
        if (lock.piece, lock.final_rot, lock.final_col, lock.used_hold) == OPENER_KEY and lock.board.lock_metadata[-1].lines_cleared == 0:
            return lock
    raise SystemExit("opener not legal")


def main():
    boundary = "T,-,OSILZ,1"
    max_pcs = 12
    rng = random.Random(1234)
    current, hold, preview, bag_index = _parse_blitz_rust_boundary(boundary)
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    opener = find_opener_lock(board)
    forced = "J"

    target = 9
    cont = None
    for i in range(1, target + 1):
        cont = sample_continuation(rng, forced, bags=max_pcs * 2 + 3)
    print(f"sample {target} continuation (first 30): {cont[:30]}")
    print(f"boundary queue: current={current} preview={preview} forced-next={forced}")

    b = clone_board(board)
    b._queue = list(board._queue) + list(cont)

    # Free line
    free = solve_rust_pc_chain(
        clone_board(b), max_pcs=max_pcs, max_total_locks=(max_pcs + 1) * 10,
        preview_pieces=16, max_locks=10, max_lines=4, candidate_limit=64,
        branch_limit=16, max_states=80_000, signatures="any",
    )
    print(f"\nFREE: depth={free.all_clears} stop={free.stopped_reason}")
    for step in free.steps[:3]:
        first = step.locks[0]
        print(f"  PC{step.pc_index} first-lock: {first.piece} rot{first.final_rot} col{first.final_col} hold={first.used_hold} sig={step.plan.signature}")

    # Committed line
    post = replay_inputs(b, opener.input_sequence, handling=DEFAULT_HANDLING)
    root_mask = _bottom_region_mask(post, 4)
    comm = solve_rust_pc_chain(
        post, max_pcs=max_pcs, max_total_locks=(max_pcs + 1) * 10,
        preview_pieces=16, max_locks=10, max_lines=4, candidate_limit=64,
        branch_limit=16, max_states=80_000, signatures="any", root_initial_mask=root_mask,
    )
    print(f"\nCOMMITTED: depth={comm.all_clears} stop={comm.stopped_reason}")
    print(f"  opener: hold->O col0 ; post-opener current={post.current.piece} hold={post.hold} queue(8)={''.join(post._queue[:8])}")
    for step in comm.steps[:3]:
        first = step.locks[0]
        print(f"  PC{step.pc_index} first-lock: {first.piece} rot{first.final_rot} col{first.final_col} hold={first.used_hold} sig={step.plan.signature}")
    # Show the dead-end boundary the committed line reaches.
    fb = comm.final_board
    print(f"  committed final board: current={None if fb.current is None else fb.current.piece} hold={fb.hold} phase={fb.pieces_dealt % 7} queue(8)={''.join(fb._queue[:8])}")


if __name__ == "__main__":
    main()
