"""Find the true PC coverage of the fixed opener hold->O col0 on T,-,OSILZ,1.

Pass 1 (cheap): identify tails where the opener fails at a low search budget.
Pass 2 (expensive): re-solve only those failures at a high budget to separate
genuine no-PC-after-opener tails from continuation-search artifacts.
"""
from __future__ import annotations

import sys
import time

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.cost import DEFAULT_HANDLING, clone_board, replay_inputs
from ttr.agent.blitz import (
    possible_unseen_prefix_counts,
    solve_rust_pc_boundary,
    visible_blitz_state,
)
from ttr.agent.blitz.rust_core import _bottom_region_mask

BOUNDARY = "T,-,OSILZ,1"
REGION_LINES = 4
OPENER_INPUTS = ("hold", "moveLeft", "moveLeft", "moveLeft", "moveLeft", "hardDrop")


def opener_state(board, preview, tail):
    fb = clone_board(board)
    fb._queue = list(preview + tail)
    after = replay_inputs(fb, OPENER_INPUTS, handling=DEFAULT_HANDLING)
    mask = _bottom_region_mask(after, REGION_LINES)
    if mask is None or after.current is None:
        return None
    return (
        after.current.piece,
        after.hold,
        "".join(after._queue),
        after.pieces_dealt % 7,
        mask,
    )


def opener_has_pc(st, *, candidate_limit, max_states):
    cur, hld, prev, bi, mask = st
    r = solve_rust_pc_boundary(
        current=cur,
        hold="-" if hld is None else hld,
        preview=prev,
        bag_index=bi,
        initial_mask=mask,
        max_locks=9,
        max_lines=REGION_LINES,
        tail_limit=1,
        candidate_limit=candidate_limit,
        max_states=max_states,
        signatures="any",
    )
    return len(r.plans) > 0, any(p.exhausted for p in r.plans)


def main() -> int:
    current, hold, preview, bag_index = _parse_blitz_rust_boundary(BOUNDARY)
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    state = visible_blitz_state(board, preview_pieces=5)
    tails = ["".join(p) for p, _ in possible_unseen_prefix_counts(state, length=4, prefix_length=4)]

    t0 = time.perf_counter()
    fails = []
    low_ok = 0
    for i, tail in enumerate(tails, 1):
        st = opener_state(board, preview, tail)
        ok, _ = opener_has_pc(st, candidate_limit=20, max_states=8000)
        if ok:
            low_ok += 1
        else:
            fails.append((tail, st))
        if i % 40 == 0:
            print(f"  pass1 [{i}/{len(tails)}] ok={low_ok} fails={len(fails)} "
                  f"sec={time.perf_counter()-t0:.0f}", file=sys.stderr)
    print(f"pass1 low-budget opener coverage: {low_ok}/{len(tails)}; "
          f"rechecking {len(fails)} failures at high budget", file=sys.stderr)

    flipped = []
    still_fail = []
    exhausted_any = 0
    for j, (tail, st) in enumerate(fails, 1):
        ok, exh = opener_has_pc(st, candidate_limit=80, max_states=120_000)
        exhausted_any += int(exh)
        (flipped if ok else still_fail).append(tail)
        print(f"  pass2 [{j}/{len(fails)}] {tail} -> {'PC' if ok else 'no-PC'}"
              f"{' (exhausted!)' if exh else ''} sec={time.perf_counter()-t0:.0f}",
              file=sys.stderr)

    n = len(tails)
    true_ok = low_ok + len(flipped)
    print()
    print(f"opener hold->O col0 TRUE coverage: {true_ok}/{n} = {true_ok/n:.1%}")
    print(f"  low-budget found: {low_ok}; flipped at high budget: {len(flipped)}")
    print(f"  genuinely no-PC-after-opener: {len(still_fail)}")
    print(f"  pass2 exhausted (inexact) calls: {exhausted_any}")
    if flipped:
        print(f"\nflipped (were artifacts): {' '.join(flipped)}")
    if still_fail:
        print(f"\nstill-fail tails: {' '.join(still_fail)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
