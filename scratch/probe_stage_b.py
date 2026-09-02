"""The number the whole per-leftover library turns on: does the six-lock finish solve?

Stage B commits at bag phase 2 with all of bag 3 visible -- hold bag3[0],
current bag3[1], preview bag3[2..6] -- and places six of those seven into the
24 free cells. This is the analogue of the opener's stage 2 (85.36%), and it is
what a per-leftover library would convert at once its shape is reached.

    py -3 scratch/probe_stage_b.py <mask> [orderings] [seed]
"""
import collections
import itertools
import random
import sys
import time

from ttr.agent.blitz.patterns import _route_observation
from ttr.agent.blitz.route_exec import board_is_empty
from ttr.agent.blitz.rust_core import _replay_rust_locks, solve_rust_pc_boundary
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.cli import _board_from_blitz_rust_boundary

PIECES = "IJLOSTZ"
REGION = 4
BOUNDARY_PHASE = 2


def render(mask: int) -> str:
    return "\n".join(
        "  " + "".join(
            "#" if mask >> (r * 10 + c) & 1 else "." for c in range(10))
        for r in range(REGION)
    )


def main():
    mask = int(sys.argv[1])
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 20260902)
    # The budget is the whole cost question: 5040 keys per shape means a factor
    # of six on the solve time is a factor of six on the bill.
    cheap = len(sys.argv) > 4 and sys.argv[4] == "cheap"
    candidates, states = (12, 12_000) if cheap else (32, 60_000)
    print(f"budget: candidate_limit={candidates} max_states={states}")
    print(f"residue {mask}, {bin(mask).count('1')} cells filled, "
          f"{40 - bin(mask).count('1')} free")
    print(render(mask))
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    rng.shuffle(orders)
    tally = collections.Counter()
    times = []
    started = time.time()
    for index, bag3 in enumerate(orders[:count]):
        # hold bag3[0], current bag3[1], preview bag3[2..6] -- and a filler bag
        # behind, because six placements need a seventh piece to spawn past.
        board = _board_from_blitz_rust_boundary(
            bag3[1], bag3[0], bag3[2:] + PIECES, BOUNDARY_PHASE,
            initial_mask=mask, mask_lines=REGION,
        )
        clock = time.time()
        result = solve_rust_pc_boundary(
            current=bag3[1], hold=bag3[0], preview=bag3[2:],
            bag_index=_route_observation(board).next_queue_bag_index,
            initial_mask=mask, max_locks=6, max_lines=REGION,
            candidate_limit=candidates, max_states=states,
            signatures="any", include_soft_drop=True, use_cargo=False,
        )
        times.append(time.time() - clock)
        cleared = False
        for plan in result.plans:
            bridged = _replay_rust_locks(
                board, plan.locks, allow_hold=True,
                handling=DEFAULT_HANDLING, include_soft_drop=True,
            )
            if bridged is not None and board_is_empty(bridged[0]):
                cleared = True
                break
        tally["solved"] += cleared
        tally["tested"] += 1
        clear_legal_locks_cache()
        if index % 10 == 9:
            print(f"  {tally['solved']}/{tally['tested']} = "
                  f"{tally['solved'] / tally['tested']:.3f}, "
                  f"{time.time() - started:.0f}s", flush=True)
    print()
    print(f"stage-B conversion: {tally['solved']}/{tally['tested']} = "
          f"{tally['solved'] / tally['tested']:.4f}   "
          f"(opener stage 2 is 0.8536)")
    print(f"six-lock solve: mean {sum(times) / len(times):.1f}s, "
          f"max {max(times):.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
