"""Is our 1.7% the SPLIT, or the residue? Measured against the 4+6 framing.

The published second-PC tables treat the second PC as one unit: four pieces
left over from the opener plus six from bag 3, keyed on which four are left.
Our chain forces a 3 + 3 split of those ten placements in which each three
fills one CONNECTED HALF of the PCO residue -- and the halves are disconnected,
so that rules out every build whose first three pieces straddle them.

This measures the same ten placements without that restriction: six pieces
building the whole residue in any order, then the four-lock completion. Same
residue, same pieces, same engine. The gap between this and the chain's
measured 6% is what the half-split costs; the gap between this and the
published 80-100% is what the fixed residue costs.

    py -3 scratch/probe_leftover_framing.py [landings] [seed]
"""
import collections
import itertools
import random
import sys
import time

from build_chain_routes import (
    _COMPLETION_PREVIEW_DEPTH,
    _HOLD_PREFERENCE,
    _stage_board,
    build_stage_route,
    cells_to_mask,
    multiset_tilings,
    parts,
    region_cells,
)
from ttr.agent.blitz.patterns import (
    MIRRORED_PCO_HOLD_I,
    STANDARD_PCO_HOLD_I,
    PcTransitionLibrary,
    _route_observation,
    load_pc_routes_json,
    route_board_mask,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"
SETUP_PATH = "data/blitz/pco_setup_routes.json"
COMPLETION_PATH = "data/blitz/pco_completion_routes.json"
FINISH_PATH = "data/blitz/pco_chain_finish_routes.json"
BUILD_LOCKS = 6


def opener_landing(rng, setups, completions):
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    while True:
        setup = rng.choice(setups)
        bag1 = setup.name.rsplit("-", 1)[-1]
        rest = "".join(rng.choice(orders) for _ in range(4))
        start = Board(list(bag1 + rest))
        residue = replay_route(start, setup)
        if residue is None:
            continue
        for completion in completions.routes_for_board(residue):
            landed = replay_route(residue, completion)
            if landed is not None and board_is_empty(landed):
                return bag1 + rest, landed
        clear_legal_locks_cache()


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20260829)
    setups = load_pc_routes_json(SETUP_PATH)
    completions = PcTransitionLibrary(load_pc_routes_json(COMPLETION_PATH))
    chain_keys = {
        (route.start_mask, route.start_observation.hold,
         route.start_observation.current,
         route.start_observation.preview[:_COMPLETION_PREVIEW_DEPTH])
        for route in load_pc_routes_json(FINISH_PATH)
        if route.name.startswith("chain-completion-")
    }
    shapes = {
        "standard": region_cells(STANDARD_PCO_HOLD_I),
        "mirrored": region_cells(MIRRORED_PCO_HOLD_I),
    }
    tilings = {name: multiset_tilings(cells, BUILD_LOCKS)
               for name, cells in shapes.items()}
    halves = {name: {cells_to_mask(half) for half in parts(cells)}
              for name, cells in shapes.items()}

    tally = collections.Counter()
    started = time.time()
    for index in range(count):
        queue, landing = opener_landing(rng, setups, completions)
        observation = _route_observation(landing)
        # The four the opener leaves: what is in hold, plus the tail of
        # bag 2 that it never reached.
        leftovers = observation.hold + observation.current + "".join(observation.preview[:2])
        has_t = "T" in leftovers
        bucket = "T" if has_t else "noT"
        tally[f"{bucket}/landings"] += 1
        built = None
        for name, cells in shapes.items():
            found = build_stage_route(
                landing, cells, tilings[name], filled=frozenset(),
                name=f"build-{name}", require_hold=_HOLD_PREFERENCE,
                locks=BUILD_LOCKS, preview_depth=None,
            )
            if found is None:
                continue
            route, held = found
            staged = replay_route(landing, route)
            if staged is None or route_board_mask(staged) != cells_to_mask(cells):
                continue
            built = (name, route, held, staged)
            break
        if built is None:
            continue
        tally[f"{bucket}/built"] += 1
        name, route, held, staged = built
        # Did the first three placements straddle the two halves? That is
        # exactly what the chain's split forbids and this does not.
        partial = replay_route(landing, type(route)(route.name, route.targets[:3]))
        mask = route_board_mask(partial) if partial is not None else None
        if mask is not None and mask not in halves[name]:
            tally[f"{bucket}/straddled"] += 1
        stage2 = _route_observation(staged)
        key = (route_board_mask(staged), held, stage2.current,
               stage2.preview[:_COMPLETION_PREVIEW_DEPTH])
        if key in chain_keys:
            tally[f"{bucket}/completed"] += 1
        if index % 10 == 9:
            clear_legal_locks_cache()
            print(f"  {index + 1}/{count} {dict(sorted(tally.items()))} "
                  f"{time.time() - started:.0f}s", flush=True)

    print()
    total = tally["T/landings"] + tally["noT/landings"]
    for bucket in ("T", "noT"):
        n = tally[f"{bucket}/landings"]
        if not n:
            continue
        print(f"leftovers {bucket}: {n} landings")
        print(f"  build the residue in six: {tally[f'{bucket}/built']}/{n} = "
              f"{tally[f'{bucket}/built'] / n:.3f}")
        print(f"    of which the first three straddled the halves: "
              f"{tally[f'{bucket}/straddled']}")
        print(f"  and a keyed completion:   {tally[f'{bucket}/completed']}/{n} = "
              f"{tally[f'{bucket}/completed'] / n:.3f}")
    built = tally["T/built"] + tally["noT/built"]
    done = tally["T/completed"] + tally["noT/completed"]
    print(f"\noverall: build {built}/{total} = {built / total:.3f}, "
          f"complete {done}/{total} = {done / total:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
