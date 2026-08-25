"""Is a SECOND perfect clear deterministically reachable after the opener's?

The opener leaves an empty board at bag phase 5 with a piece in hold. Three
placements later -- the rest of bag 2, all of it already visible -- the board is
at phase 1 with a COMPLETE fresh bag in view. Seven placements then finish a
four-line PC. Both halves are certain: nothing in this chain needs an unseen
piece, unlike the opener itself, whose stage 1 has to commit before bag 2 is
visible.

So "PC #2 is reachable" is a concrete question with a yes/no answer per landing:
is there a three-placement bridge whose twelve-cell residue the next bag clears?
This measures it. Each candidate bridge is scored cheaply and only the top few
are put to the (expensive) seven-lock solve.

    py -3 scratch/probe_chain2.py <landings> <bridges-per-landing>
"""
import itertools
import random
import sys
import time
from collections import Counter

from ttr.agent.blitz.patterns import (
    PcTransitionLibrary,
    _route_observation,
    load_pc_routes_json,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route
from ttr.agent.blitz.rust_core import _bottom_region_mask, solve_rust_pc_boundary
from ttr.agent.input_planner import cached_legal_locks, clear_legal_locks_cache
from ttr.board import BOARD_COLS, Board

from build_opener_routes import COMPLETION_PATH, SETUP_PATH

PIECES = "IJLOSTZ"
REGION = 4
BRIDGE_PLACEMENTS = 3
# Rows of the four-row region the bridge must leave empty: three tetrominoes are
# twelve cells and the bottom two rows hold twenty, so a flat bridge fits.
_TOP_ROWS = 2
COMPLETION_LOCKS = 7
# Budget for the seven-lock completion. A negative at this budget is not proof
# that no completion exists, so the reported rate is a LOWER bound.
CANDIDATE_LIMIT = 32
MAX_STATES = 50_000


def bumpiness(mask: int) -> int:
    """Sum of adjacent column-height differences, as a flatness proxy."""
    heights = []
    for col in range(BOARD_COLS):
        height = 0
        for row in range(REGION):
            if mask >> (row * BOARD_COLS + col) & 1:
                height = REGION - row
                break
        heights.append(height)
    return sum(abs(a - b) for a, b in zip(heights, heights[1:]))


def bridge_masks(board: Board, depth: int = BRIDGE_PLACEMENTS):
    """Distinct bottom-region masks reachable by ``depth`` no-clear placements.

    Deduplicated by ``(mask, hold)`` at EVERY level, not only at the leaves.
    The queue position is not part of the key because it cannot differ: the
    hold starts occupied and every placement -- swap or no swap -- leaves it
    occupied, so ``pieces_dealt`` advances by exactly one per placement whatever
    route got here. What CAN differ is which piece sits in hold, and the
    completion cares, so that stays in the key. Without the per-level dedup this
    is a ~200^3 walk and does not finish.
    """
    start = _bottom_region_mask(board, REGION)
    frontier: dict[tuple[int, str | None], Board] = {(start or 0, board.hold): board}
    for _ in range(depth):
        following: dict[tuple[int, str | None], Board] = {}
        for state in frontier.values():
            for lock in cached_legal_locks(
                state, allow_hold=True, include_soft_drop=True
            ):
                if lock.lines_cleared:
                    continue
                mask = _bottom_region_mask(lock.board, REGION)
                if mask is None:
                    continue
                # Keep the bridge flat: everything it places stays in the
                # bottom BRIDGE_ROWS rows. Twelve cells inside a two-row strip
                # is the residue shape the next bag finishes most often, and the
                # restriction is what makes this walk finish at all -- without
                # it the third level is a million lock enumerations. Region row
                # 0 is the TOP of the four-row window, so the rows to keep clear
                # are the low bits.
                if mask & ((1 << (_TOP_ROWS * BOARD_COLS)) - 1):
                    continue
                key = (mask, lock.board.hold)
                if key in following:
                    continue
                following[key] = lock.board
        frontier = following
    return {key[0]: state for key, state in frontier.items()}


def landings(sample: int, rng: random.Random):
    """Replay the committed opener to its post-PC empty board, ``sample`` times."""
    setup_routes = load_pc_routes_json(SETUP_PATH)
    completion_lib = PcTransitionLibrary(load_pc_routes_json(COMPLETION_PATH))
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    produced = 0
    attempts = 0
    while produced < sample and attempts < sample * 6:
        attempts += 1
        route = rng.choice(setup_routes)
        bag1 = route.name.rsplit("-", 1)[-1]
        rest = "".join(rng.choice(orders) for _ in range(3))
        board = Board(list(bag1 + rest))
        residue = replay_route(board, route)
        if residue is None:
            continue
        done = None
        for cand in completion_lib.routes_for_observation(_route_observation(residue)):
            result = replay_route(residue, cand)
            if result is not None and board_is_empty(result):
                done = result
                break
        if done is None:
            continue
        produced += 1
        yield bag1, rest, done
        clear_legal_locks_cache()


def main():
    sample = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    per_node = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    rng = random.Random(20260825)

    outcome = Counter()
    solves = 0
    started = time.perf_counter()
    for index, (bag1, rest, board) in enumerate(landings(sample, rng), 1):
        observation = _route_observation(board)
        assert observation.next_queue_bag_index == 5, observation
        assert observation.hold is not None, observation
        candidates = bridge_masks(board)
        ranked = sorted(candidates.items(), key=lambda kv: bumpiness(kv[0]))
        found = None
        for mask, bridged in ranked[:per_node]:
            after = _route_observation(bridged)
            assert after.next_queue_bag_index == 1, after
            solves += 1
            result = solve_rust_pc_boundary(
                current=after.current,
                hold=after.hold,
                preview="".join(bridged._queue[:6]),
                bag_index=1,
                initial_mask=mask,
                max_locks=COMPLETION_LOCKS,
                max_lines=REGION,
                candidate_limit=CANDIDATE_LIMIT,
                max_states=MAX_STATES,
                signatures="any",
                include_soft_drop=True,
            )
            if result.plans:
                found = mask
                break
        outcome["nodes"] += 1
        outcome["chained"] += found is not None
        print(
            f"[{index}] bag1={bag1} landing hold={observation.hold} "
            f"phase={observation.next_queue_bag_index} "
            f"bridges={len(candidates)} tried={min(per_node, len(ranked))} "
            f"pc2={'YES' if found else 'no'}",
            flush=True,
        )
        clear_legal_locks_cache()

    elapsed = time.perf_counter() - started
    nodes = outcome["nodes"]
    print()
    print(f"landings={nodes} chained={outcome['chained']} "
          f"= {outcome['chained'] / nodes:.1%} (lower bound: "
          f"{per_node} bridges tried, budget-limited solve)")
    print(f"{solves} completion solves in {elapsed:.0f}s "
          f"= {elapsed / max(solves, 1):.1f}s/solve")


if __name__ == "__main__":
    main()
