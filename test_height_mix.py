"""Does allowing a 6-row PC rescue the sample-9 dead-end?

The committed line dies at (hold=S, phase=5) with no 4-row PC. Theory says
mixing PC height realigns the bag. Re-run sample 9's committed line allowing
6-row PCs (max_lines=6, up to 15 locks/PC) and see if it now chains past 1.
"""
from __future__ import annotations

import random
import time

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
        b = list(BAG); rng.shuffle(b); out.append("".join(b))
    return "".join(out)


def find_opener_lock(board):
    for lock in cached_legal_locks(board, allow_hold=True, handling=DEFAULT_HANDLING, include_soft_drop=False):
        if (lock.piece, lock.final_rot, lock.final_col, lock.used_hold) == OPENER_KEY and lock.board.lock_metadata[-1].lines_cleared == 0:
            return lock
    raise SystemExit("opener not legal")


def main():
    rng = random.Random(1234)
    current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    opener = find_opener_lock(board)
    cont = None
    for _ in range(9):
        cont = sample_continuation(rng, "J", bags=27)
    b = clone_board(board); b._queue = list(board._queue) + list(cont)
    post = replay_inputs(b, opener.input_sequence, handling=DEFAULT_HANDLING)
    root_mask = _bottom_region_mask(post, 4)

    for tag, max_lines, max_locks in [("4-row only", 4, 10), ("4/6-row mix", 6, 15)]:
        t0 = time.perf_counter()
        r = solve_rust_pc_chain(
            clone_board(post), max_pcs=4, max_total_locks=80,
            preview_pieces=16, max_locks=max_locks, max_lines=max_lines,
            candidate_limit=64, branch_limit=12, max_states=40_000,
            signatures="any", root_initial_mask=root_mask,
        )
        heights = [st.plan.goal_lines for st in r.steps]
        print(f"{tag:14s}: depth={r.all_clears} stop={r.stopped_reason} "
              f"pc_heights={heights} sec={time.perf_counter()-t0:.0f}")


if __name__ == "__main__":
    main()
