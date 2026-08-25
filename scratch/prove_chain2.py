"""End to end: opener PC, then a SECOND PC, both driven by committed routes.

Builds the two chain routes offline (bridge + one-bag completion), puts them in
a PcTransitionLibrary alongside the committed opener libraries, and then drives
``_default_pc_hook`` piece by piece from the real starting board -- so the
second PC is completed by the runtime, from a library, not by a solver call at
play time.

Prints the route JSON of a working chain so it can be baked into a test.

    py -3 scratch/prove_chain2.py [seed-index]
"""
import itertools
import json
import random
import sys

from ttr.agent.blitz.patterns import (
    PcRoute,
    PcTransitionLibrary,
    _route_observation,
    load_pc_routes_json,
    pc_route_to_data,
)
from ttr.agent.blitz.recovery import (
    RecoveryConfig,
    _CommitmentState,
    _default_pc_hook,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route, target_from_lock
from ttr.agent.blitz.rust_core import (
    _bottom_region_mask,
    _replay_rust_locks,
    solve_rust_pc_boundary,
)
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import cached_legal_locks, clear_legal_locks_cache
from ttr.board import BOARD_COLS, Board

from build_opener_routes import COMPLETION_PATH, SETUP_PATH

PIECES = "IJLOSTZ"
REGION = 4
_TOP_ROWS = 2


def flat_bridges(board, depth=3):
    frontier = {(_bottom_region_mask(board, REGION) or 0, board.hold): board}
    for _ in range(depth):
        following = {}
        for state in frontier.values():
            for lock in cached_legal_locks(
                state, allow_hold=True, include_soft_drop=True
            ):
                if lock.lines_cleared:
                    continue
                mask = _bottom_region_mask(lock.board, REGION)
                if mask is None:
                    continue
                if mask & ((1 << (_TOP_ROWS * BOARD_COLS)) - 1):
                    continue
                key = (mask, lock.board.hold)
                if key not in following:
                    following[key] = lock.board
        frontier = following
    return frontier


def bumpiness(mask):
    heights = []
    for col in range(BOARD_COLS):
        height = 0
        for row in range(REGION):
            if mask >> (row * BOARD_COLS + col) & 1:
                height = REGION - row
                break
        heights.append(height)
    return sum(abs(a - b) for a, b in zip(heights, heights[1:]))


def opener_landing(rng):
    """Replay the committed opener to its post-PC empty board."""
    setup_routes = load_pc_routes_json(SETUP_PATH)
    completion_lib = PcTransitionLibrary(load_pc_routes_json(COMPLETION_PATH))
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    while True:
        setup = rng.choice(setup_routes)
        bag1 = setup.name.rsplit("-", 1)[-1]
        rest = "".join(rng.choice(orders) for _ in range(3))
        start = Board(list(bag1 + rest))
        residue = replay_route(start, setup)
        if residue is None:
            continue
        for completion in completion_lib.routes_for_observation(
            _route_observation(residue)
        ):
            landed = replay_route(residue, completion)
            if landed is not None and board_is_empty(landed):
                return bag1, rest, start, setup, completion, landed
        clear_legal_locks_cache()


def main():
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 20260825)
    bag1, rest, start, setup, completion, landed = opener_landing(rng)
    observation = _route_observation(landed)
    print(f"opener bag1={bag1} rest={rest[:14]}...")
    print(f"landing: current={observation.current} hold={observation.hold} "
          f"preview={''.join(observation.preview)} "
          f"phase={observation.next_queue_bag_index}")

    candidates = sorted(flat_bridges(landed).items(), key=lambda kv: bumpiness(kv[0]))
    for (mask, _hold), bridged in [((k[0], k[1]), v) for k, v in candidates][:6]:
        after = _route_observation(bridged)
        result = solve_rust_pc_boundary(
            current=after.current,
            hold=after.hold,
            preview="".join(bridged._queue[:6]),
            bag_index=after.next_queue_bag_index,
            initial_mask=mask,
            max_locks=7,
            max_lines=REGION,
            candidate_limit=32,
            max_states=50_000,
            signatures="any",
            include_soft_drop=True,
        )
        if not result.plans:
            continue
        for plan in result.plans:
            bridged_locks = _replay_rust_locks(
                bridged, plan.locks, allow_hold=True,
                handling=DEFAULT_HANDLING, include_soft_drop=True,
            )
            if bridged_locks is None:
                continue
            final, locks = bridged_locks
            if not board_is_empty(final):
                continue

            # The bridge's own targets: the last three locks of the
            # representative board's history, re-derived by replaying from the
            # landing so each target is a genuine LegalLock.
            bridge_targets = []
            state = landed
            for entry in bridged.lock_history[len(landed.lock_history):]:
                piece, rot, row, col, cleared = entry
                match = next(
                    lock
                    for lock in cached_legal_locks(
                        state, allow_hold=True, include_soft_drop=True
                    )
                    if (lock.piece, lock.final_rot, lock.final_row,
                        lock.final_col, lock.lines_cleared) == entry
                )
                bridge_targets.append(target_from_lock(match))
                state = match.board

            bridge_route = PcRoute(
                name=f"chain-bridge-{bag1}",
                targets=tuple(bridge_targets),
                start_observation=observation,
            )
            finish_route = PcRoute(
                name=f"chain-finish-{bag1}",
                targets=tuple(target_from_lock(lock) for lock in locks),
                start_observation=after,
            )

            # Drive the RUNTIME from the landing board. The bridge goes in the
            # stage-1 library, which fires at the empty board; the finish goes
            # in the stage-2 library, which fires at the residue the bridge
            # leaves -- exactly the handoff the opener already uses, and the
            # reason the finish may legitimately depend on pieces that were not
            # visible when the bridge was committed.
            config = RecoveryConfig(
                pc_max_locks=1, pc_max_lines=1, pc_tail_limit=1,
                pc_candidate_limit=1, pc_max_states=1,
                opener_route_library=PcTransitionLibrary((bridge_route,)),
                completion_route_library=PcTransitionLibrary((finish_route,)),
            )
            commitment = _CommitmentState()
            board = landed
            sources = []
            for _ in range(10):
                decision = _default_pc_hook(board, config, commitment)
                if decision is None:
                    break
                sources.append(decision.source)
                board = decision.lock.board
            all_clear = bool(board.lock_metadata) and board.lock_metadata[-1].all_clear

            print()
            print(f"bridge mask={mask} targets={len(bridge_targets)} "
                  f"finish targets={len(locks)}")
            print(f"runtime sources: {sources}")
            print(f"second PC completed: {all_clear and board_is_empty(board)}")
            print(f"funnel: {dict(commitment.funnel)}")
            print()
            print(json.dumps(
                {"routes": [pc_route_to_data(bridge_route),
                            pc_route_to_data(finish_route)],
                 "landing_queue": bag1 + rest},
                indent=1,
            ))
            return 0
    print("no chain found in the first six bridges")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
