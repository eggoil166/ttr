"""Verify on-demand height escalation: same depth as always-6, base-speed on deep.

Sample 3 (deep: hits the cap on 4-line alone) must NOT trigger a 6-line search,
so escalating ~ always-4 time. Sample 9 (committed dead-end at 1) must escalate
to 6-line and reproduce the rescue (depth 6), so escalating depth == always-6.
"""
from __future__ import annotations

import random
import time

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.cost import DEFAULT_HANDLING, clone_board, replay_inputs
from ttr.agent.input_planner import cached_legal_locks
from ttr.agent.blitz import solve_rust_pc_chain, solve_rust_pc_chain_escalating
from ttr.agent.blitz.rust_core import _bottom_region_mask

BAG = "IJLOSTZ"
OPENER_KEY = ("O", 0, 0, True)
MAX_PCS = 6
COMMON = dict(max_pcs=MAX_PCS, max_total_locks=(MAX_PCS + 2) * 15, preview_pieces=16,
              candidate_limit=64, branch_limit=12, max_states=40_000, signatures="any")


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


def timed(fn):
    t0 = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t0


def main():
    rng = random.Random(1234)
    current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    opener = find_opener_lock(board)

    posts = {}
    for i in range(1, 31):
        cont = sample_continuation(rng, "J", bags=27)
        if i in (3, 9):
            b = clone_board(board); b._queue = list(board._queue) + list(cont)
            post = replay_inputs(b, opener.input_sequence, handling=DEFAULT_HANDLING)
            posts[i] = (post, _bottom_region_mask(post, 4))

    for i in (3, 9):
        post, mask = posts[i]
        tag = "DEEP (caps on 4-line)" if i == 3 else "DEAD-END (needs 6-line)"
        print(f"\n--- sample {i}: {tag} ---")
        r4, t4 = timed(lambda: solve_rust_pc_chain(clone_board(post), max_locks=10, max_lines=4, root_initial_mask=mask, **COMMON))
        r6, t6 = timed(lambda: solve_rust_pc_chain(clone_board(post), max_locks=15, max_lines=6, root_initial_mask=mask, **COMMON))
        re, te = timed(lambda: solve_rust_pc_chain_escalating(clone_board(post), base_max_lines=4, base_max_locks=10, escalate_max_lines=6, escalate_max_locks=15, root_initial_mask=mask, **COMMON))
        print(f"  always-4   : depth={r4.all_clears} stop={r4.stopped_reason:9s} {t4:7.0f}s")
        print(f"  always-6   : depth={r6.all_clears} stop={r6.stopped_reason:9s} {t6:7.0f}s")
        print(f"  escalating : depth={re.all_clears} stop={re.stopped_reason:9s} {te:7.0f}s")
        ok_depth = re.all_clears == r6.all_clears
        print(f"  CHECK depth(escalating)==depth(always-6): {ok_depth}  "
              f"escalating/always-6 time = {te/t6 if t6 else 0:.2f}")


if __name__ == "__main__":
    main()
