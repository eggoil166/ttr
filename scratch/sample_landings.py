"""Landings of the CURRENT opener library, sampled without the route-count bias.

Everything downstream -- stage-A coverage, the cover curve, the projection --
is weighted by how often a REAL landing presents each leftover key, so the
sampler has to draw bags the way the game does.

The sampler both earlier probes used drew ``rng.choice(setup_routes)`` and read
the bag-1 ordering off the route's name. Bag-1 orderings carry between one and
seven setup routes each, so that draw weights an ordering by its route count --
a seven-route ordering seven times as often as a one-route one. This draws all
five bags uniformly and rejects the orderings the library does not answer,
which conditions on "the opener actually completed" and nothing else.

Writes scratch/landings_current.json: one row per landing, with the leftover
key stage A is keyed on.

    py -3 scratch/sample_landings.py [landings] [seed]
"""
import itertools
import json
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ttr.agent.blitz.patterns import (
    PcTransitionLibrary,
    _route_observation,
    load_pc_routes_json,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"
OUT = pathlib.Path("scratch/landings_current.json")


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20260903)
    setups = PcTransitionLibrary(load_pc_routes_json(
        "data/blitz/pco_setup_routes.json"))
    completions = PcTransitionLibrary(load_pc_routes_json(
        "data/blitz/pco_completion_routes.json"))
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    rows = []
    attempts = 0
    started = time.time()
    while len(rows) < count:
        attempts += 1
        start = Board(list("".join(rng.choice(orders) for _ in range(5))))
        candidates = setups.routes_for_board(start)
        if not candidates:
            continue
        residue = replay_route(start, candidates[0])
        if residue is None:
            continue
        landed = None
        for completion in completions.routes_for_board(residue):
            after = replay_route(residue, completion)
            if after is not None and board_is_empty(after):
                landed = after
                break
        clear_legal_locks_cache()
        if landed is None:
            continue
        observation = _route_observation(landed)
        rows.append({
            "family": candidates[0].name.split("-")[2],
            "hold": observation.hold,
            "current": observation.current,
            "preview": "".join(observation.preview),
            "phase": observation.next_queue_bag_index,
            "key": observation.hold + observation.current
                  + "".join(observation.preview[:2]),
        })
        if len(rows) % 25 == 0:
            OUT.write_bytes(json.dumps(rows).encode() + bytes([10]))
            print(f"  {len(rows)}/{count} from {attempts} bags, "
                  f"{time.time() - started:.0f}s", flush=True)
    OUT.write_bytes(json.dumps(rows).encode() + bytes([10]))
    print(f"\n{len(rows)} landings from {attempts} bags "
          f"(pc rate {len(rows) / attempts:.4f}; "
          f"opener_pc_rate is 0.690618858654573)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
