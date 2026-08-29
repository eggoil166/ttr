"""Which twelve-cell intermediates should the chain's first stage aim at?

The chain aims its first three placements at a CONNECTED HALF of the residue,
and the halves are disconnected, so every build whose first three pieces
straddle them is unreachable. Measurement says that is nearly all of them.

The fix is a different intermediate set, and the question is how small it can
be. For each landing this enumerates every twelve-cell mask three placements
can actually reach inside the residue, keeps the ones whose remaining twelve
cells the next three placements can fill, and then greedily covers the landings
with as few masks as possible.

    py -3 scratch/probe_mask_cover.py [landings] [seed]
"""
import collections
import functools
import itertools
import random
import sys
import time

from build_chain_routes import (
    _COMPLETION_PREVIEW_DEPTH,
    _HOLD_PREFERENCE,
    _STAGE_LOCKS,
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
from ttr.agent.blitz.route_exec import board_is_empty, replay_route, target_from_lock
from ttr.agent.blitz.rust_core import _bottom_region_mask
from ttr.agent.input_planner import cached_legal_locks, clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"
REGION = 4


# Memoised: the same twelve-cell complement is reached by many (mask, hold)
# states and by many landings, and enumerating its tilings is the probe's inner
# loop.
_tilings = functools.lru_cache(maxsize=None)(multiset_tilings)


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


def reachable_prefixes(board, residue_mask):
    """Twelve-cell masks three no-clear placements reach inside the residue.

    Deduplicated on ``(mask, hold)`` and not on the mask alone. Two ways of
    reaching the same twelve cells leave DIFFERENT pieces in the buffer, and
    the buffer is one of the four pieces the next stage has; collapsing them
    keeps an arbitrary one and the setup search then runs against a hand it was
    never dealt. Silent, and it reads as "no setup exists" -- which is exactly
    the hold-provenance trap the chaining investigation documented for
    ``lock_history``.
    """
    frontier = {(0, board.hold): board}
    for _ in range(_STAGE_LOCKS):
        following = {}
        for state in frontier.values():
            for lock in cached_legal_locks(
                state, allow_hold=True, include_soft_drop=True
            ):
                if lock.lines_cleared:
                    continue
                mask = _bottom_region_mask(lock.board, REGION)
                if mask is None or mask & ~residue_mask:
                    continue
                following.setdefault((mask, lock.board.hold), lock.board)
        frontier = following
    return {key[0]: value for key, value in following.items()}, following


def main():
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20260829)
    setups = load_pc_routes_json("data/blitz/pco_setup_routes.json")
    completions = PcTransitionLibrary(
        load_pc_routes_json("data/blitz/pco_completion_routes.json")
    )
    chain_keys = {
        (route.start_mask, route.start_observation.hold,
         route.start_observation.current,
         route.start_observation.preview[:_COMPLETION_PREVIEW_DEPTH])
        for route in load_pc_routes_json("data/blitz/pco_chain_finish_routes.json")
        if route.name.startswith("chain-completion-")
    }
    shapes = {
        "standard": region_cells(STANDARD_PCO_HOLD_I),
        "mirrored": region_cells(MIRRORED_PCO_HOLD_I),
    }
    half_masks = {
        cells_to_mask(half) for cells in shapes.values() for half in parts(cells)
    }
    works = collections.defaultdict(set)
    landings = 0
    any_build = 0
    started = time.time()
    for index in range(count):
        landing = opener_landing(rng, setups, completions)
        landings += 1
        hit = False
        for name, cells in shapes.items():
            residue_mask = cells_to_mask(cells)
            _by_mask, states = reachable_prefixes(landing, residue_mask)
            for (mask, _hold), bridged in states.items():
                rest = frozenset(
                    cell for cell in cells
                    if not mask >> (cell[0] * 10 + cell[1]) & 1
                )
                if len(rest) != 12:
                    continue
                tilings = _tilings(rest, _STAGE_LOCKS)
                if not tilings:
                    continue
                found = build_stage_route(
                    bridged, rest, tilings,
                    filled=cells - rest, name="setup",
                    require_hold=_HOLD_PREFERENCE, locks=_STAGE_LOCKS,
                )
                if found is None:
                    continue
                route, held = found
                staged = replay_route(bridged, route)
                stage2 = _route_observation(staged)
                key = (residue_mask, held, stage2.current,
                       stage2.preview[:_COMPLETION_PREVIEW_DEPTH])
                if key not in chain_keys:
                    continue
                works[mask].add(index)
                hit = True
        any_build += hit
        clear_legal_locks_cache()
        if index % 5 == 4:
            print(f"  {index + 1}/{count}: {any_build} landings chain, "
                  f"{len(works)} masks used, {time.time() - started:.0f}s",
                  flush=True)

    print()
    print(f"landings {landings}, chainable with SOME intermediate: {any_build} "
          f"= {any_build / landings:.3f}")
    covered_by_halves = set().union(
        *[works[m] for m in works if m in half_masks]
    ) if any(m in half_masks for m in works) else set()
    print(f"  reachable only via a connected half: {len(covered_by_halves)} "
          f"= {len(covered_by_halves) / landings:.3f}   <- what the chain builds")
    remaining = set().union(*works.values()) if works else set()
    chosen = []
    while remaining and len(chosen) < 24:
        best = max(works, key=lambda m: len(works[m] & remaining))
        gain = len(works[best] & remaining)
        if not gain:
            break
        chosen.append((best, gain, len(remaining) - gain))
        remaining -= works[best]
        print(f"  +mask {best}: covers {gain} more, {len(remaining)} left "
              f"({'a half' if best in half_masks else 'straddles'})")
    print(f"\n{len(chosen)} masks cover {landings - len(remaining)}/{landings} "
          f"= {(landings - len(remaining)) / landings:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
