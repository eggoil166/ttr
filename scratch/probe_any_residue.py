"""The ceiling: does a second PC exist at all, with no residue forced?

Our 23.3% is measured with the PCO residue forced on every landing. The
published tables key the target shape on which four pieces are left over. This
asks the shape-free question -- is there ANY ten-placement perfect clear from
this landing -- so the gap between it and 23.3% is what forcing one residue
costs, and the gap between it and the published 80-100% is what our engine and
their assumptions disagree about.

Ten locks is the expensive solve (>120s was measured at a generous budget), so
this is a small sample and a LOWER bound twice over: a budget-limited miss is
not a proof of absence, and only the plans the solver returns are replayed.

    py -3 scratch/probe_any_residue.py [landings] [seed] [candidates] [states]
"""
import collections
import itertools
import random
import sys
import time

from ttr.agent.blitz.patterns import (
    PcTransitionLibrary,
    _route_observation,
    load_pc_routes_json,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route
from ttr.agent.blitz.rust_core import _replay_rust_locks, solve_rust_pc_boundary
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"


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
                return landed
        clear_legal_locks_cache()


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20260829)
    candidates = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    states = int(sys.argv[4]) if len(sys.argv) > 4 else 12_000
    setups = load_pc_routes_json("data/blitz/pco_setup_routes.json")
    completions = PcTransitionLibrary(
        load_pc_routes_json("data/blitz/pco_completion_routes.json")
    )
    tally = collections.Counter()
    started = time.time()
    for index in range(count):
        landing = opener_landing(rng, setups, completions)
        observation = _route_observation(landing)
        leftovers = (observation.hold + observation.current
                     + "".join(observation.preview[:2]))
        bucket = "T" if "T" in leftovers else "noT"
        tally[f"{bucket}/landings"] += 1
        result = solve_rust_pc_boundary(
            current=observation.current,
            hold=observation.hold,
            # Ten deep, not six. A ten-lock plan needs eleven pieces and a
            # six-deep preview shows eight, so the solver would infer the last
            # three from the bag structure -- and infer an ORDER that is not
            # the one on the board, whose plans then fail to replay. That reads
            # as "no PC exists" when what happened is "no PC exists for the bag
            # 3 the solver imagined". This asks the existence question, so it
            # gets the queue that is actually there.
            preview="".join(landing._queue[:10]),
            bag_index=observation.next_queue_bag_index,
            initial_mask=0, max_locks=10, max_lines=4,
            candidate_limit=candidates, max_states=states,
            signatures="any", include_soft_drop=True, use_cargo=False,
        )
        cleared = False
        for plan in result.plans:
            bridged = _replay_rust_locks(
                landing, plan.locks, allow_hold=True,
                handling=DEFAULT_HANDLING, include_soft_drop=True,
            )
            if bridged is not None and board_is_empty(bridged[0]):
                cleared = True
                break
        tally[f"{bucket}/plans"] += bool(result.plans)
        tally[f"{bucket}/cleared"] += cleared
        print(f"[{index + 1}/{count}] leftovers={leftovers} ({bucket}) "
              f"plans={len(result.plans)} cleared={cleared} "
              f"{time.time() - started:.0f}s", flush=True)
        clear_legal_locks_cache()
    print()
    for bucket in ("T", "noT"):
        n = tally[f"{bucket}/landings"]
        if n:
            print(f"leftovers {bucket}: {tally[f'{bucket}/cleared']}/{n} "
                  f"= {tally[f'{bucket}/cleared'] / n:.3f}")
    total = tally["T/landings"] + tally["noT/landings"]
    done = tally["T/cleared"] + tally["noT/cleared"]
    print(f"any-residue second PC: {done}/{total} = {done / total:.3f} "
          f"(a LOWER bound; budget cand={candidates} states={states})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
