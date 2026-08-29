"""Can the completion choose to leave a T in the buffer, at no cost?

The completion places four of its five available pieces and the one it does not
place IS the landing hold. Which one that is was never chosen -- it fell out of
taking the solver's FIRST bridging plan -- and the chain's rate depends on it by
24 points.

This asks, per bag-2 prefix, three things: is a T even among the five available
(the 4/7 ceiling), does the plan we currently take leave one, and does ANY
bridging plan leave one. The gap between the second and the third is what
preferring a T buys, and it costs nothing because the same solve returns them
all.

    py -3 scratch/probe_t_preference.py [prefixes] [seed]
"""
import collections
import itertools
import random
import sys
import time

from build_opener_routes import (
    _COMBINATIONS,
    _REGION_LINES,
    combination_pattern,
    completion_start_board,
    residue_board,
)
from ttr.agent.blitz.patterns import _route_observation
from ttr.agent.blitz.rust_core import _replay_rust_locks, solve_rust_pc_boundary
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"
_BAG1 = {
    "standard": "ISTZLOJ", "mirrored": "IZTSJOL",
    "standardZ": "IJLOSTZ", "mirroredS": "IJLOSZT",
    "standardO": "IJLSTZO", "mirroredO": "IJLSOZT",
}


def leftover(held, prefix, locks):
    available = collections.Counter(held + prefix)
    placed = collections.Counter(lock.piece for lock in locks)
    rest = list((available - placed).elements())
    return rest[0] if len(rest) == 1 else None


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20260829)
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    residues = {
        name: residue_board(_BAG1[name], pattern=combination_pattern(name), held=held)
        for name, held in _COMBINATIONS
    }
    tally = collections.Counter()
    holds_now = collections.Counter()
    holds_best = collections.Counter()
    started = time.time()
    for index in range(count):
        name, held = _COMBINATIONS[index % len(_COMBINATIONS)]
        residue = residues[name]
        bag2 = rng.choice(orders)
        prefix = bag2[:4]
        start = completion_start_board(residue, bag2, held=held)
        result = solve_rust_pc_boundary(
            current=prefix[0], hold=held, preview=prefix[1:],
            bag_index=_route_observation(start).next_queue_bag_index,
            initial_mask=_mask(residue),
            max_locks=4, max_lines=_REGION_LINES,
            candidate_limit=64, max_states=200_000,
            signatures="any", include_soft_drop=True, use_cargo=False,
        )
        tally["prefixes"] += 1
        available = held + prefix
        t_available = "T" in available
        tally["t_available"] += t_available
        first = None
        leaves_t = False
        for plan in result.plans:
            bridged = _replay_rust_locks(
                start, plan.locks, allow_hold=True,
                handling=DEFAULT_HANDLING, include_soft_drop=True,
            )
            if bridged is None:
                continue
            piece = leftover(held, prefix, bridged[1])
            if first is None:
                first = piece
            if piece == "T":
                leaves_t = True
                break
        if first is None:
            continue
        tally["solved"] += 1
        holds_now[first] += 1
        holds_best["T" if leaves_t else first] += 1
        tally["first_leaves_t"] += first == "T"
        tally["some_leaves_t"] += leaves_t
        tally["t_available_and_solved"] += t_available
        clear_legal_locks_cache()
        if index % 10 == 9:
            print(f"  {index + 1}/{count} {dict(sorted(tally.items()))} "
                  f"{time.time() - started:.0f}s", flush=True)

    solved = tally["solved"]
    print()
    print(f"solved prefixes: {solved}/{tally['prefixes']}")
    print(f"  T among the five available: {tally['t_available_and_solved']}/{solved} "
          f"= {tally['t_available_and_solved'] / solved:.3f}   (4/7 = 0.571)")
    print(f"  first plan leaves a T:      {tally['first_leaves_t']}/{solved} "
          f"= {tally['first_leaves_t'] / solved:.3f}   (library says 0.037)")
    print(f"  SOME plan leaves a T:       {tally['some_leaves_t']}/{solved} "
          f"= {tally['some_leaves_t'] / solved:.3f}   <- what preferring buys")
    print(f"  hold now:  {dict(holds_now.most_common())}")
    print(f"  hold best: {dict(holds_best.most_common())}")
    return 0


def _mask(residue: Board) -> int:
    from ttr.agent.blitz.patterns import route_board_mask
    return route_board_mask(residue)


if __name__ == "__main__":
    raise SystemExit(main())
