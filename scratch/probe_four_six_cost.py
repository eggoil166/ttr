"""Cost the per-leftover shape library: what a 4+6 structure would need.

The arithmetic of the two commitment points first, because it decides whether a
library can capture the ceiling at all.

At the landing (bag phase 5, dealt 12) the visible pieces are hold, current
bag2[4], and preview bag2[5], bag2[6], bag3[0], bag3[1], bag3[2]. FOUR
placements later, dealt is 16 and bag phase is 2: current is bag3[1], preview
is bag3[2..6], and hold carries bag3[0] if the four placed were exactly the
leftovers. So at that second point **every piece the last six placements will
use is visible** -- hold plus current plus a five-deep preview is all seven of
bag 3.

That is the whole reason the published tables key on the leftover multiset: the
first four placements depend only on the leftovers, and the last six on a bag 3
that is fully in view by the time they are chosen. A library therefore loses
nothing to hidden information at the SECOND point. What it can lose is at the
first: the residue shape has to be picked knowing the leftovers and bag3[0..2],
not the bag-3 order the finish will actually face.

Measures, per landing:
  * how many distinct sixteen-cell residues the four leftovers can leave;
  * what a six-lock clearing solve on one of them costs.

    py -3 scratch/probe_four_six_cost.py [landings] [seed]
"""
import collections
import itertools
import json
import pathlib
import random
import sys
import time

from ttr.agent.blitz.patterns import (
    PcTransitionLibrary,
    _route_observation,
    load_pc_routes_json,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route
from ttr.agent.blitz.rust_core import (
    _bottom_region_mask,
    _replay_rust_locks,
    solve_rust_pc_boundary,
)
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import cached_legal_locks, clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"
REGION = 4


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


def leftover_residues(landing):
    """Sixteen-cell residues the four leftovers can leave, no clears.

    Keyed on ``(mask, hold)``: two ways of reaching the same cells leave
    different pieces in the buffer, and the buffer is one of the seven the
    finish gets. Collapsing them is the hold-provenance trap.

    Only sequences that place exactly the four leftovers count -- the ones that
    leave bag3[0] in hold -- because that is what makes the second commitment
    point see all of bag 3.
    """
    wanted = landing._queue[2]
    frontier = {(0, landing.hold): landing}
    for _ in range(4):
        following = {}
        for state in frontier.values():
            for lock in cached_legal_locks(
                state, allow_hold=True, include_soft_drop=True
            ):
                if lock.lines_cleared:
                    continue
                mask = _bottom_region_mask(lock.board, REGION)
                if mask is None or not _supported(mask):
                    continue
                following.setdefault((mask, lock.board.hold), lock.board)
        # Capped, flattest first. Unpruned this is 50^4 placements deduplicated
        # into six figures and a lock enumeration each -- an hour a landing.
        # The cap makes every count below a LOWER bound on the residues the four
        # leftovers can reach, which is the direction that matters for costing:
        # the real library is at least this big.
        frontier = dict(
            sorted(following.items(), key=lambda kv: _bumpiness(kv[0][0]))[:FRONTIER]
        )
    return {
        key: board for key, board in frontier.items() if key[1] == wanted
    }


FRONTIER = 300


def _supported(mask: int) -> bool:
    """No overhangs: what a four-lock stage should leave for a six-lock finish."""
    for row in range(REGION - 1):
        above = (mask >> (row * 10)) & 0x3FF
        below = (mask >> ((row + 1) * 10)) & 0x3FF
        if above & ~below:
            return False
    return True


def _bumpiness(mask: int) -> int:
    heights = []
    for col in range(10):
        height = 0
        for row in range(REGION):
            if mask >> (row * 10 + col) & 1:
                height = REGION - row
                break
        heights.append(height)
    return sum(abs(a - b) for a, b in zip(heights, heights[1:]))


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20260901)
    setup_routes = load_pc_routes_json("data/blitz/pco_setup_routes.json")
    setups = PcTransitionLibrary(setup_routes)
    completions = PcTransitionLibrary(
        load_pc_routes_json("data/blitz/pco_completion_routes.json")
    )
    shapes = collections.Counter()
    solves = []
    collected = []
    for index in range(count):
        landing, combination = opener_landing(
            rng, setup_routes, setups, completions
        )
        observation = _route_observation(landing)
        leftovers = (observation.hold + observation.current
                     + "".join(observation.preview[:2]))
        residues = leftover_residues(landing)
        masks = {key[0] for key in residues}
        shapes[len(masks)] += 1
        print(f"[{index + 1}/{count}] {combination} leftovers={leftovers} "
              f"-> {len(residues)} (mask, hold) states, {len(masks)} distinct "
              f"16-cell residues", flush=True)
        collected.append({
            "combination": combination,
            "leftovers": leftovers,
            "masks": sorted(masks),
        })
        pathlib.Path("scratch/foursix_masks.json").write_bytes(
            json.dumps(collected).encode() + bytes([10])
        )
        # Cost one six-lock clearing solve on the flattest of them, on the
        # first few landings only -- the timing settles long before the mask
        # sets do, and the sets are what the cost turns on.
        if residues and index < 5:
            key, board = min(residues.items(), key=lambda kv: kv[0][0])
            after = _route_observation(board)
            started = time.time()
            result = solve_rust_pc_boundary(
                current=after.current, hold=after.hold,
                preview="".join(board._queue[:6]),
                bag_index=after.next_queue_bag_index,
                initial_mask=key[0], max_locks=6, max_lines=REGION,
                candidate_limit=12, max_states=12_000,
                signatures="any", include_soft_drop=True, use_cargo=False,
            )
            elapsed = time.time() - started
            cleared = False
            for plan in result.plans:
                bridged = _replay_rust_locks(
                    board, plan.locks, allow_hold=True,
                    handling=DEFAULT_HANDLING, include_soft_drop=True,
                )
                if bridged is not None and board_is_empty(bridged[0]):
                    cleared = True
                    break
            solves.append(elapsed)
            print(f"    six-lock finish: {'HIT' if cleared else 'miss'} "
                  f"in {elapsed:.1f}s", flush=True)
        clear_legal_locks_cache()
    print()
    print(f"distinct 16-cell residues per landing: {dict(sorted(shapes.items()))}")
    if solves:
        print(f"six-lock solve: mean {sum(solves) / len(solves):.1f}s "
              f"over {len(solves)}, max {max(solves):.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
