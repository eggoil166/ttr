"""Exact ground-truth measurement for the T,-,OSILZ,1 blitz boundary.

For each of the 210 bag-consistent hidden tails (length 4: forced J then a
fresh-bag 3-prefix), determine via the exhaustive Rust `solve`:

  * upper bound: does ANY 4-line PC exist from the original boundary?
  * opener coverage: does a 4-line PC exist after committing a fixed opener?

The Rust solver works on a fully concrete queue, so these are exact (within
max_states) — no belief sampling / depth limits.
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
MAX_STATES = 8_000
CANDIDATE_LIMIT = 20

# Top opener from the depth-2 belief sweep: hold -> O flush-left, rot 0, col 0.
OPENER_INPUTS = ("hold", "moveLeft", "moveLeft", "moveLeft", "moveLeft", "hardDrop")
OPENER_LABEL = "hold->O col0 rot0"


def has_pc(*, current, hold, preview, bag_index, initial_mask, max_locks):
    result = solve_rust_pc_boundary(
        current=current,
        hold="-" if hold is None else hold,
        preview=preview,
        bag_index=bag_index,
        initial_mask=initial_mask,
        max_locks=max_locks,
        max_lines=REGION_LINES,
        tail_limit=1,
        candidate_limit=CANDIDATE_LIMIT,
        max_states=MAX_STATES,
        signatures="any",
    )
    exhausted = any(p.exhausted for p in result.plans)
    return len(result.plans) > 0, exhausted


def main() -> int:
    current, hold, preview, bag_index = _parse_blitz_rust_boundary(BOUNDARY)
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    state = visible_blitz_state(board, preview_pieces=5)
    partitions = possible_unseen_prefix_counts(state, length=4, prefix_length=4)
    tails = ["".join(prefix) for prefix, _count in partitions]
    print(f"boundary={BOUNDARY}  tails={len(tails)}  region_lines={REGION_LINES}")

    upper_ok = []
    upper_fail = []
    opener_ok = []
    opener_fail_but_pcable = []
    exhausted_calls = 0

    started = time.perf_counter()
    for i, tail in enumerate(tails, 1):
        full_preview = preview + tail  # T current; O S I L Z then J x y z
        ub, ub_exh = has_pc(
            current=current,
            hold=hold,
            preview=full_preview,
            bag_index=bag_index,
            initial_mask=0,
            max_locks=10,
        )
        exhausted_calls += int(ub_exh)
        (upper_ok if ub else upper_fail).append(tail)

        # Opener coverage: pre-apply opener on the concrete board, then solve.
        full_board = clone_board(board)
        full_board._queue = list(preview + tail)
        after = replay_inputs(full_board, OPENER_INPUTS, handling=DEFAULT_HANDLING)
        mask = _bottom_region_mask(after, REGION_LINES)
        op = False
        if mask is not None and after.current is not None:
            op, op_exh = has_pc(
                current=after.current.piece,
                hold=after.hold,
                preview="".join(after._queue),
                bag_index=after.pieces_dealt % 7,
                initial_mask=mask,
                max_locks=9,
            )
            exhausted_calls += int(op_exh)
        if op:
            opener_ok.append(tail)
        elif ub:
            opener_fail_but_pcable.append(tail)

        if i % 30 == 0:
            print(
                f"  [{i}/{len(tails)}] upper={len(upper_ok)} "
                f"opener={len(opener_ok)} sec={time.perf_counter()-started:.1f}",
                file=sys.stderr,
            )

    n = len(tails)
    print()
    print(f"UPPER BOUND (any PC exists):  {len(upper_ok)}/{n} = {len(upper_ok)/n:.1%}")
    print(f"OPENER {OPENER_LABEL}:        {len(opener_ok)}/{n} = {len(opener_ok)/n:.1%}")
    print(
        f"  of PC-able tails, opener covers "
        f"{len(opener_ok)}/{len(upper_ok)} = "
        f"{(len(opener_ok)/len(upper_ok) if upper_ok else 0):.1%}"
    )
    print(f"  opener fails but PC exists (gap): {len(opener_fail_but_pcable)}")
    print(f"exhausted_calls={exhausted_calls} (>0 means some verdicts are not exact)")
    print(f"wall-sec={time.perf_counter()-started:.1f}")
    if upper_fail:
        print(f"\nno-PC tails ({len(upper_fail)}): {' '.join(upper_fail[:40])}")
    if opener_fail_but_pcable:
        print(
            f"\nopener-gap tails ({len(opener_fail_but_pcable)}): "
            f"{' '.join(opener_fail_but_pcable[:40])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
