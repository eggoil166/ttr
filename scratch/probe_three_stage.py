"""Is the chain cheap if the finish is split, and what stops the runtime hosting it?

A two-stage chain -- bridge at the empty board, then ONE route that empties it
-- forces a seven-lock solve, measured at 47-130s each. Splitting the finish
into three no-clear placements (a cell assignment, so free) and a four-lock
completion (the opener's own stage-2 shape and budget, ~3s) is far cheaper.

The runtime cannot host that split as it stands. Stage 2 commits through
``_commit_library_route(..., require_all_clear=True)``, which replays every
candidate to an EMPTY board before committing it, and a three-placement setup
route leaves sixteen cells. This measures both halves: the cost saving, and
that ``require_all_clear`` is the single thing in the way -- by mutating it,
the same way the prior investigation isolated ``completion_trigger_max_covered``.

    py -3 scratch/probe_three_stage.py [seed]
"""
import itertools
import random
import sys
import time

from ttr.agent.blitz import recovery
from ttr.agent.blitz.patterns import (
    PcRoute,
    PcTransitionLibrary,
    _route_observation,
    load_pc_routes_json,
)
from ttr.agent.blitz.recovery import (
    RecoveryConfig,
    _CommitmentState,
    _default_pc_hook,
    _visible_grid,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route, target_from_lock
from ttr.agent.blitz.rust_core import (
    _bottom_region_mask,
    _replay_rust_locks,
    solve_rust_pc_boundary,
)
from ttr.agent.blitz.value_eval import covered_cells
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import cached_legal_locks, clear_legal_locks_cache
from ttr.board import BOARD_COLS, Board

PIECES = "IJLOSTZ"
REGION = 4
SETUP = "data/blitz/pco_setup_routes.json"
COMPLETION = "data/blitz/pco_completion_routes.json"


def flat_steps(board, depth, top_rows):
    """Reachable no-clear extensions: {(mask, hold): (board, targets)}.

    Targets are carried rather than re-derived from ``lock_history``: history
    entries say nothing about hold provenance, so a re-derivation can leave the
    executed route on a different held piece than the next stage was solved
    against, silently.
    """
    frontier = {(_bottom_region_mask(board, REGION) or 0, board.hold): (board, ())}
    for _ in range(depth):
        following = {}
        for state, targets in frontier.values():
            for lock in cached_legal_locks(
                state, allow_hold=True, include_soft_drop=True
            ):
                if lock.lines_cleared:
                    continue
                mask = _bottom_region_mask(lock.board, REGION)
                if mask is None:
                    continue
                if mask & ((1 << (top_rows * BOARD_COLS)) - 1):
                    continue
                key = (mask, lock.board.hold)
                if key not in following:
                    following[key] = (
                        lock.board, targets + (target_from_lock(lock),)
                    )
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
    setup_routes = load_pc_routes_json(SETUP)
    completion_lib = PcTransitionLibrary(load_pc_routes_json(COMPLETION))
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    while True:
        setup = rng.choice(setup_routes)
        bag1 = setup.name.rsplit("-", 1)[-1]
        rest = "".join(rng.choice(orders) for _ in range(4))
        start = Board(list(bag1 + rest))
        residue = replay_route(start, setup)
        if residue is None:
            continue
        for completion in completion_lib.routes_for_observation(
            _route_observation(residue)
        ):
            landed = replay_route(residue, completion)
            if landed is not None and board_is_empty(landed):
                return bag1, landed, setup.name
        clear_legal_locks_cache()


def solve_four(board, mask, held, preview, bag_index):
    started = time.time()
    result = solve_rust_pc_boundary(
        current=board.current.piece, hold=held, preview=preview,
        bag_index=bag_index, initial_mask=mask, max_locks=4, max_lines=REGION,
        candidate_limit=64, max_states=200_000, signatures="any",
        include_soft_drop=True, use_cargo=False,
    )
    elapsed = time.time() - started
    for plan in result.plans:
        bridged = _replay_rust_locks(
            board, plan.locks, allow_hold=True,
            handling=DEFAULT_HANDLING, include_soft_drop=True,
        )
        if bridged is None:
            continue
        final, locks = bridged
        if board_is_empty(final):
            return tuple(target_from_lock(lock) for lock in locks), elapsed
    return None, elapsed


def drive(landing, bridge, setup, finish, patched):
    """Run the hook ten times from ``landing``; return sources, board, funnel."""
    original = recovery.route_reaches_empty
    if patched:
        # The mutation: let stage 2 commit a route that does not itself empty
        # the board. Reverted in the finally, so nothing outside this call runs
        # against a different runtime.
        recovery.route_reaches_empty = lambda *args, **kwargs: True
    try:
        config = RecoveryConfig(
            pc_max_locks=1, pc_max_lines=1, pc_tail_limit=1,
            pc_candidate_limit=1, pc_max_states=1,
            completion_trigger_max_covered=8,
            opener_route_library=PcTransitionLibrary((bridge,)),
            completion_route_library=PcTransitionLibrary((setup, finish)),
        )
        state = _CommitmentState()
        board = landing
        sources = []
        for _ in range(10):
            decision = _default_pc_hook(board, config, state)
            if decision is None:
                break
            sources.append(decision.source)
            board = decision.lock.board
        return sources, board, dict(state.funnel.items())
    finally:
        recovery.route_reaches_empty = original


def main():
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 20260828)
    bag1, landing, setup_name = opener_landing(rng)
    observation = _route_observation(landing)
    print(f"opener {setup_name}  bag1={bag1}")
    print(f"landing: current={observation.current} hold={observation.hold} "
          f"preview={''.join(observation.preview)} "
          f"phase={observation.next_queue_bag_index}", flush=True)

    every = flat_steps(landing, 3, 2)
    # Overhang-free first, not merely flat: a covered cell is what
    # completion_trigger_max_covered turns away, and generating bridges that
    # carry none is the belt-and-braces version of raising that budget.
    bridges = sorted(
        (item for item in every.items()
         if not covered_cells(_visible_grid(item[1][0], RecoveryConfig()))),
        key=lambda kv: bumpiness(kv[0][0]),
    )
    print(f"{len(every)} flat three-placement bridges at this landing, "
          f"{len(bridges)} of them overhang-free", flush=True)
    for (bridge_mask, _hold), (bridged, bridge_targets) in bridges[:25]:
        after = _route_observation(bridged)
        setups = sorted(
            (item for item in flat_steps(bridged, 3, 0).items()
             if covered_cells(_visible_grid(item[1][0], RecoveryConfig())) <= 4),
            key=lambda kv: bumpiness(kv[0][0]),
        )
        print(f"\nbridge mask={bridge_mask} phase={after.next_queue_bag_index} "
              f"hold={after.hold} -> {len(setups)} flat three-placement setups",
              flush=True)
        for (setup_mask, _h2), (staged, setup_targets) in setups[:50]:
            stage2 = _route_observation(staged)
            targets, elapsed = solve_four(
                staged, setup_mask, stage2.hold,
                "".join(staged._queue[:5]), stage2.next_queue_bag_index,
            )
            if targets is None:
                continue
            if targets is None:
                continue
            print(f"  setup mask={setup_mask} -> four-lock solve HIT "
                  f"in {elapsed:.1f}s", flush=True)
            bridge = PcRoute(f"chain-bridge-{bag1}", tuple(bridge_targets),
                             observation)
            setup = PcRoute(f"chain-setup-{bag1}", tuple(setup_targets), after)
            finish = PcRoute(f"chain-finish-{bag1}", targets, stage2)
            for patched in (False, True):
                sources, board, funnel = drive(
                    landing, bridge, setup, finish, patched
                )
                label = ("require_all_clear MUTATED OFF" if patched
                         else "runtime as shipped")
                print(f"    {label}: {len(sources)} decisions "
                      f"{sorted(set(sources))} empty={board_is_empty(board)}")
                live = {key: value for key, value in funnel.items() if value}
                print(f"      funnel: {live}", flush=True)
            return 0
    print("no three-stage chain found in the bridges tried")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
