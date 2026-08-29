"""Bags that complete two perfect clears, for a test to pin.

At the measured chain rate a random-bag test needs hundreds of draws to be
reliable, which is both slow and flaky. Naming the bags makes the test
deterministic and makes a regression legible: if a named bag stops chaining,
something changed.
"""
import itertools
import random
import sys

from ttr.agent.blitz.opener_routes import load_chained_route_libraries
from ttr.agent.blitz.recovery import RecoveryConfig, _CommitmentState, _default_pc_hook
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import Board


def main():
    wanted = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 99)
    setup, completion = load_chained_route_libraries()
    config = RecoveryConfig(
        pc_max_locks=1, pc_max_lines=1, pc_tail_limit=1,
        pc_candidate_limit=1, pc_max_states=1,
        opener_route_library=setup, completion_route_library=completion,
    )
    orders = ["".join(p) for p in itertools.permutations("IJLOSTZ")]
    found = []
    for index in range(4000):
        queue = "".join(rng.choice(orders) for _ in range(4))
        board = Board(list(queue))
        state = _CommitmentState()
        clears = []
        for _ in range(20):
            decision = _default_pc_hook(board, config, state)
            if decision is None:
                break
            board = decision.lock.board
            if board.lock_metadata and board.lock_metadata[-1].all_clear:
                clears.append(len(board.lock_history))
        if len(clears) >= 2:
            found.append((queue, clears, dict(state.funnel.items())))
            print(f"{queue!r}  clears at {clears}  "
                  f"commits={state.funnel.route_commit} "
                  f"pieces={state.funnel.route_pieces} "
                  f"bails={state.funnel.route_bail}", flush=True)
            if len(found) >= wanted:
                break
        if index % 50 == 49:
            clear_legal_locks_cache()
            print(f"  {index + 1} bags, {len(found)} found", flush=True)
    return 0 if found else 1


if __name__ == "__main__":
    raise SystemExit(main())
