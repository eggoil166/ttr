"""The second-PC rate of the 4+6 library, weighted by real landings.

Stage-A coverage measured over the key space would be weighted wrong: the
landing hold is far from uniform (the block holds a T on 0.30 of its landings,
the PCO families an I on 0.19), so what matters is how often a REAL landing's
key builds a shape, not how many of the 1470 keys do.

So this draws landings from the committed opener the way the runtime produces
them, runs stage A against the shapes in emission order, and multiplies by that
shape's measured stage-B conversion. No stage-B sweep is needed for the rate --
only for the library.

    py -3 scratch/probe_leftover_rate.py [landings] [seed]
"""
import collections
import itertools
import random
import sys
import time
from collections import Counter

from build_chain_routes import build_stage_route, multiset_tilings, _stage_board
from build_leftover_routes import (
    _LANDING_PHASE,
    _STAGE_A_LOCKS,
    _STAGE_A_PREVIEW_DEPTH,
    mask_cells,
)
from ttr.agent.blitz.patterns import (
    PcTransitionLibrary,
    _route_observation,
    load_pc_routes_json,
    route_board_mask,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"
# Shapes in emission order -- descending MEASURED stage-B conversion -- with
# the conversion each was measured at.
SHAPES = (
    (1083389575680, 1.000),
    (1083372929536, 0.920),
    (1035024073216, 0.880),
    (1083372864256, 0.800),
    (1083389641216, 0.800),
    (33318517763, 0.800),
    (1083388837904, 0.800),
)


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
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20260903)
    setup_routes = load_pc_routes_json("data/blitz/pco_setup_routes.json")
    setups = PcTransitionLibrary(setup_routes)
    completions = PcTransitionLibrary(
        load_pc_routes_json("data/blitz/pco_completion_routes.json")
    )
    tilings = {mask: multiset_tilings(mask_cells(mask), _STAGE_A_LOCKS)
               for mask, _rate in SHAPES}
    tally = collections.Counter()
    expected = 0.0
    started = time.time()
    for index in range(count):
        landing, family = opener_landing(rng, setup_routes, setups, completions)
        observation = _route_observation(landing)
        hold = observation.hold
        tail = observation.current + "".join(observation.preview[:2])
        tally["landings"] += 1
        tally[f"{family}/landings"] += 1
        board = _stage_board(tail[0], hold, tail[1:], _LANDING_PHASE, 0)
        built = None
        for mask, rate in SHAPES:
            found = build_stage_route(
                board, mask_cells(mask), tilings[mask], filled=frozenset(),
                name="probe", locks=_STAGE_A_LOCKS,
                preview_depth=_STAGE_A_PREVIEW_DEPTH,
                pieces=Counter(hold + tail), final_uses_hold=True,
            )
            if found is None:
                continue
            landed = replay_route(board, found[0])
            if landed is None or route_board_mask(landed) != mask:
                continue
            built = (mask, rate)
            break
        if built:
            tally["covered"] += 1
            tally[f"{family}/covered"] += 1
            tally[f"shape/{built[0]}"] += 1
            expected += built[1]
        clear_legal_locks_cache()
        if index % 10 == 9:
            print(f"  {index + 1}/{count}: covered {tally['covered']}, "
                  f"expected PCs {expected:.1f}, "
                  f"{time.time() - started:.0f}s", flush=True)
    n = tally["landings"]
    print()
    print(f"landings {n}")
    print(f"  stage A covers            {tally['covered']}/{n} = "
          f"{tally['covered'] / n:.3f}")
    print(f"  x measured stage-B rate   {expected / n:.3f} of landings")
    print(f"  second PC, of games       "
          f"{expected / n * 0.690618858654573:.3f}")
    for family in ("block", "standard", "mirrored", "standardZ", "mirroredS",
                   "standardO", "mirroredO"):
        if tally[f"{family}/landings"]:
            print(f"    {family:11s} {tally[f'{family}/covered']}/"
                  f"{tally[f'{family}/landings']}")
    print(f"  shapes used: "
          f"{ {k.split('/')[1]: v for k, v in tally.items() if k.startswith('shape/')} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
