"""Phase A: how much of the 4-row dead-end cluster is a height-mixing artifact?

Re-runs the committed-opener line on the exact continuations that dead-ended
(committed depth <= 2 under 4-row-only), now allowing 4/6-row PC mixing. Same
seed 1234 and bags=27 as chain_eval_committed.py so sample i is byte-identical.
Reports, per dead-ender, the 4-row baseline vs the height-mixed depth + the PC
heights used (a 6 in the list = a bag-realignment escape).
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
OPENER_KEY = ("O", 0, 0, True)

# Committed 4-row-only depths from chain_eval_committed.py (sample -> depth).
BASELINE = {7: 1, 8: 2, 9: 1, 15: 2, 16: 2, 18: 2, 25: 2, 26: 2, 27: 1, 29: 2, 30: 0}
TARGETS = sorted(BASELINE)
MAX_PCS = 6  # enough to confirm escape past the 4-row dead-end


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

    results = {}
    t0 = time.perf_counter()
    for i in range(1, 31):
        cont = sample_continuation(rng, "J", bags=27)  # advance RNG for every i
        if i not in BASELINE:
            continue
        b = clone_board(board); b._queue = list(board._queue) + list(cont)
        post = replay_inputs(b, opener.input_sequence, handling=DEFAULT_HANDLING)
        root_mask = _bottom_region_mask(post, 4)
        r = solve_rust_pc_chain(
            post, max_pcs=MAX_PCS, max_total_locks=(MAX_PCS + 2) * 15,
            preview_pieces=16, max_locks=15, max_lines=6,
            candidate_limit=64, branch_limit=12, max_states=40_000,
            signatures="any", root_initial_mask=root_mask,
        )
        heights = [st.plan.goal_lines for st in r.steps]
        results[i] = (r.all_clears, r.stopped_reason, heights)
        print(f"  sample {i:2d}: 4row={BASELINE[i]} -> mix={r.all_clears} "
              f"stop={r.stopped_reason} heights={heights} sec={time.perf_counter()-t0:.0f}",
              file=sys.stderr, flush=True)

    print("\n=== Phase A: height-mixing rescue of 4-row dead-enders ===")
    print(f"targets (committed 4-row depth <= 2): {TARGETS}")
    escaped = 0
    used_tall = 0
    for i in TARGETS:
        depth, reason, heights = results[i]
        tall = any(h > 4 for h in heights)
        escaped += int(depth >= 3)
        used_tall += int(tall)
        print(f"  sample {i:2d}: 4row={BASELINE[i]}  mix={depth} ({reason})  heights={heights}"
              f"{'  <-- used tall PC' if tall else ''}")
    n = len(TARGETS)
    print(f"\nrescued to >=3 PCs: {escaped}/{n}  ({escaped/n:.0%})")
    print(f"used a 6-row PC:    {used_tall}/{n}")
    print(f"mix depth dist: {dict(Counter(results[i][0] for i in TARGETS))}")


if __name__ == "__main__":
    main()
