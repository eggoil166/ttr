"""Which 16-cell shapes can stage A ACTUALLY build, landing by landing?

Part 10's cover was measured on an unconstrained frontier, and that overstated
reach by fourteen points of second-PC rate. A walk allowed to spend bag3[0]
reaches far more shapes -- and destroys the property the whole structure rests
on, because the boundary then no longer holds all seven pieces of bag 3.

So this enumerates the frontier stage A is actually allowed: four placements,
no clears, every piece drawn from the four leftovers, and the last placement
taken from the buffer so bag3[0] is never spent. One frontier walk per landing
gives every shape that landing can reach, which is far cheaper than asking a
DFS per candidate shape.

Writes scratch/constrained_reach.json, which the cover then reads.

    py -3 scratch/probe_constrained_reach.py [landings] [seed]
"""
import collections
import itertools
import json
import pathlib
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
from ttr.agent.blitz.rust_core import _bottom_region_mask
from ttr.agent.input_planner import cached_legal_locks, clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"
REGION = 4
LOCKS = 4


FRONTIER = 400


def bumpiness(mask: int) -> int:
    heights = []
    for col in range(10):
        height = 0
        for row in range(REGION):
            if mask >> (row * 10 + col) & 1:
                height = REGION - row
                break
        heights.append(height)
    return sum(abs(a - b) for a, b in zip(heights, heights[1:]))


def covered_cells(mask: int) -> int:
    """Empty cells with something above them -- what the stage-2 gate counts."""
    total = 0
    for col in range(10):
        seen = False
        for row in range(REGION):
            if mask >> (row * 10 + col) & 1:
                seen = True
            elif seen:
                total += 1
    return total


def constrained_shapes(landing) -> set[int]:
    """Sixteen-cell masks four constrained placements can leave.

    Deduplicated on ``(mask, hold, budget)``: two ways of reaching the same
    cells leave different pieces in the buffer and different pieces still to
    spend, and both change what the remaining placements can do.
    """
    leftovers = Counter(
        landing.hold + landing.current.piece + "".join(landing._queue[:2])
    )
    start = (0, landing.hold, tuple(sorted(leftovers.items())))
    frontier = {start: landing}
    for step in range(LOCKS):
        following = {}
        for (_mask, _hold, budget), state in frontier.items():
            remaining = Counter(dict(budget))
            for lock in cached_legal_locks(
                state, allow_hold=True, include_soft_drop=True
            ):
                if lock.lines_cleared or remaining[lock.piece] <= 0:
                    continue
                # The last placement must come from the buffer; that is what
                # leaves bag3[0] untouched, and a letter budget cannot express
                # it because the incoming piece may share a leftover's letter.
                if step == LOCKS - 1 and not lock.used_hold:
                    continue
                mask = _bottom_region_mask(lock.board, REGION)
                if mask is None:
                    continue
                # Overhangs are only judged at the END. An intermediate state
                # may carry one and have it filled by a later soft-drop tuck,
                # so refusing them at every step -- which is what an earlier
                # version did -- rules out shapes that are perfectly reachable.
                if step == LOCKS - 1 and covered_cells(mask) > 1:
                    continue
                spent = Counter(remaining)
                spent[lock.piece] -= 1
                key = (mask, lock.board.hold,
                       tuple(sorted(i for i in spent.items() if i[1])))
                following.setdefault(key, lock.board)
        # Capped, cleanest first. Unpruned this is four levels of lock
        # enumeration over a frontier that reaches six figures; with the
        # overhang test moved to the end there is nothing else holding it down.
        # The cap makes every reach count below a LOWER bound, which is the
        # safe direction for a coverage decision.
        frontier = dict(
            sorted(
                following.items(),
                key=lambda kv: (covered_cells(kv[0][0]), bumpiness(kv[0][0])),
            )[:FRONTIER]
        )
    return {key[0] for key in frontier if bin(key[0]).count("1") == 16}


def opener_landing(rng, setup_routes, setups, completions):
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    while True:
        bag1 = rng.choice(setup_routes).name.rsplit("-", 1)[-1]
        rest = "".join(rng.choice(orders) for _ in range(4))
        start = Board(list(bag1 + rest))
        candidates = setups.routes_for_board(start)
        if not candidates:
            continue
        residue = replay_route(start, candidates[0])
        if residue is None:
            continue
        for completion in completions.routes_for_board(residue):
            landed = replay_route(residue, completion)
            if landed is not None and board_is_empty(landed):
                return landed, candidates[0].name.split("-")[2]
        clear_legal_locks_cache()


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20260906)
    setup_routes = load_pc_routes_json("data/blitz/pco_setup_routes.json")
    setups = PcTransitionLibrary(setup_routes)
    completions = PcTransitionLibrary(
        load_pc_routes_json("data/blitz/pco_completion_routes.json")
    )
    rows = []
    path = pathlib.Path("scratch/constrained_reach.json")
    started = time.time()
    for index in range(count):
        landing, family = opener_landing(rng, setup_routes, setups, completions)
        observation = _route_observation(landing)
        shapes = constrained_shapes(landing)
        rows.append({
            "family": family,
            "leftovers": observation.hold + observation.current
                        + "".join(observation.preview[:2]),
            "shapes": sorted(shapes),
        })
        path.write_bytes(json.dumps(rows).encode() + bytes([10]))
        clear_legal_locks_cache()
        print(f"[{index + 1}/{count}] {family} "
              f"{rows[-1]['leftovers']}: {len(shapes)} shapes, "
              f"{time.time() - started:.0f}s", flush=True)
    sizes = [len(r["shapes"]) for r in rows]
    print(f"\nconstrained shapes per landing: min {min(sizes)}, "
          f"median {sorted(sizes)[len(sizes) // 2]}, max {max(sizes)}")
    print(f"landings reaching none: {sum(1 for s in sizes if not s)}/{len(rows)}")
    universe = set().union(*(set(r["shapes"]) for r in rows))
    print(f"distinct shapes: {len(universe)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
