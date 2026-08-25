"""Where does the committed opener PC leave the queue? Population, not seeds.

Replays each (setup route, completion route) pair on a real Board built from
bag1+bag2+bag3 and reads the observation at the resulting empty board.
"""
import itertools
import random
import sys
from collections import Counter

from ttr.agent.blitz.patterns import (
    PcTransitionLibrary,
    _route_observation,
    load_pc_routes_json,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import Board

from build_opener_routes import COMPLETION_PATH, SETUP_PATH

SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 40

setup_routes = load_pc_routes_json(SETUP_PATH)
completion_lib = PcTransitionLibrary(load_pc_routes_json(COMPLETION_PATH))

rng = random.Random(20260825)
pieces = "IJLOSTZ"
bag_orders = ["".join(p) for p in itertools.permutations(pieces)]

landings = Counter()
ok = 0
tried = 0
for i in range(SAMPLE):
    route = rng.choice(setup_routes)
    bag1 = route.name.rsplit("-", 1)[-1]
    bag2 = rng.choice(bag_orders)
    bag3 = rng.choice(bag_orders)
    board = Board(list(bag1 + bag2 + bag3))
    tried += 1
    residue = replay_route(board, route)
    if residue is None:
        landings["setup-failed"] += 1
        continue
    obs = _route_observation(residue)
    cands = completion_lib.routes_for_observation(obs)
    done = None
    for cand in cands:
        result = replay_route(residue, cand)
        if result is not None and board_is_empty(result):
            done = result
            break
    if done is None:
        landings["no-completion"] += 1
        continue
    ok += 1
    final = _route_observation(done)
    landings[
        (
            "hold=" + str(final.hold),
            "phase=%d" % final.next_queue_bag_index,
            "dealt=%d" % done.pieces_dealt,
            "placed=%d" % len(done.lock_history),
        )
    ] += 1
    if i % 5 == 0:
        clear_legal_locks_cache()

print("tried", tried, "completed", ok)
for key, count in landings.most_common():
    print(count, key)
