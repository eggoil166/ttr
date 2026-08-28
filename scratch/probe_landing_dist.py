"""Landing distribution of the CURRENT four-combination opener library.

Replays the committed libraries the way the runtime commits them -- stage 1
takes the first keyed route that resolves (value order), stage 2 the first that
replays to empty -- and reports the (hold, phase) the second empty board lands
on, plus which combination supplied the route.

    py -3 scratch/probe_landing_dist.py [samples] [seed]
"""
import collections
import itertools
import json
import random
import sys

from ttr.agent.blitz.patterns import (
    PcTransitionLibrary,
    _route_observation,
    load_pc_routes_json,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route, resolve_target
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"
SETUP = "data/blitz/pco_setup_routes.json"
COMPLETION = "data/blitz/pco_completion_routes.json"


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20260828)
    setup_lib = PcTransitionLibrary(load_pc_routes_json(SETUP))
    completion_lib = PcTransitionLibrary(load_pc_routes_json(COMPLETION))
    orders = ["".join(p) for p in itertools.permutations(PIECES)]

    stage1_hits = 0
    pcs = 0
    combos = collections.Counter()
    landings = collections.Counter()
    holds = collections.Counter()
    detail = []
    for index in range(samples):
        if index % 50 == 49:
            clear_legal_locks_cache()
        bag1 = rng.choice(orders)
        rest = [rng.choice(orders) for _ in range(3)]
        board = Board(list(bag1) + list("".join(rest)))
        candidates = setup_lib.routes_for_observation(_route_observation(board))
        setup = None
        for candidate in candidates:
            if resolve_target(board, candidate.targets[0]) is not None:
                setup = candidate
                break
        if setup is None:
            continue
        stage1_hits += 1
        combos[setup.name.rsplit("-", 1)[0]] += 1
        residue = replay_route(board, setup)
        if residue is None:
            print(f"  !! setup {setup.name} did not replay")
            continue
        landed = None
        for completion in completion_lib.routes_for_observation(
            _route_observation(residue)
        ):
            result = replay_route(residue, completion)
            if result is not None and board_is_empty(result):
                landed = result
                break
        if landed is None:
            continue
        pcs += 1
        obs = _route_observation(landed)
        landings[(obs.hold, obs.next_queue_bag_index)] += 1
        holds[obs.hold] += 1
        detail.append({
            "bag1": bag1,
            "bag2": rest[0],
            "combo": setup.name.rsplit("-", 1)[0],
            "setup_locks": len(setup.targets),
            "completion_locks": len(completion.targets),
            "hold": obs.hold,
            "current": obs.current,
            "preview": "".join(obs.preview),
            "phase": obs.next_queue_bag_index,
            "dealt": landed.pieces_dealt,
        })
    print(f"samples={samples} stage1={stage1_hits} pcs={pcs} "
          f"stage1_rate={stage1_hits/samples:.4f} pc_rate={pcs/samples:.4f}")
    print("combination used:", dict(combos))
    print("landing (hold, phase):")
    for key, count in sorted(landings.items(), key=lambda kv: -kv[1]):
        print(f"  {key}: {count}")
    print("landing hold:", dict(holds.most_common()))
    print("landing phases:", dict(collections.Counter(p for _h, p in
          (k for k in landings.elements()))))
    with open("scratch/landing_dist.json", "w", newline="\n") as handle:
        json.dump(detail, handle, indent=1)
        handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
