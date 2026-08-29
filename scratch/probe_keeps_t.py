"""With a T withheld, does the completion leave it in the buffer?

A balanced residue can spare its T at stage 1, which is the only way to get one
into hold. But the completion then places four of {T} + bag2[0:4], and the T
survives only if it places four queue pieces and never swaps. That is the
number the whole balanced-shape idea turns on: withholding a T is worth nothing
if stage 2 spends it.

    py -3 scratch/probe_keeps_t.py [mask] [prefixes] [seed]
"""
import collections
import itertools
import random
import sys

from build_opener_routes import (
    _REGION_LINES,
    combination_pattern,
    completion_leftover,
    completion_start_board,
    residue_board,
)
from ttr.agent.blitz.patterns import _route_observation
from ttr.agent.blitz.rust_core import _replay_rust_locks, solve_rust_pc_boundary
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import clear_legal_locks_cache


def main():
    mask = int(sys.argv[1]) if len(sys.argv) > 1 else 67711859775
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 140
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 20260830)
    anchor = residue_board(
        "ISTZLOJ", pattern=combination_pattern("standard"), held="I"
    )
    prefixes = ["".join(p) for p in itertools.permutations("IJLOSTZ", 4)]
    rng.shuffle(prefixes)
    tally = collections.Counter()
    for index, prefix in enumerate(prefixes[:count]):
        bag2 = prefix + "".join(p for p in "IJLOSTZ" if p not in prefix)
        start = completion_start_board(anchor, bag2, mask=mask, held="T")
        result = solve_rust_pc_boundary(
            current=prefix[0], hold="T", preview=prefix[1:],
            bag_index=_route_observation(start).next_queue_bag_index,
            initial_mask=mask, max_locks=4, max_lines=_REGION_LINES,
            candidate_limit=64, max_states=200_000,
            signatures="any", include_soft_drop=True, use_cargo=False,
        )
        first, keeps = None, False
        for plan in result.plans:
            bridged = _replay_rust_locks(
                start, plan.locks, allow_hold=True,
                handling=DEFAULT_HANDLING, include_soft_drop=True,
            )
            if bridged is None:
                continue
            left = completion_leftover("T", prefix, bridged[1])
            if first is None:
                first = left
            if left == "T":
                keeps = True
                break
        if first is None:
            continue
        tally["solved"] += 1
        tally["first_keeps_T"] += first == "T"
        tally["some_keeps_T"] += keeps
        if index % 20 == 19:
            clear_legal_locks_cache()
            print(f"  {index + 1}/{count} {dict(sorted(tally.items()))}",
                  flush=True)
    solved = tally["solved"]
    print(f"\nmask {mask}, withholding T: solved {solved}/{count}")
    print(f"  first plan keeps the T: {tally['first_keeps_T']}/{solved} = "
          f"{tally['first_keeps_T'] / solved:.3f}")
    print(f"  SOME plan keeps the T:  {tally['some_keeps_T']}/{solved} = "
          f"{tally['some_keeps_T'] / solved:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
