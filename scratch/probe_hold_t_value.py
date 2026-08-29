"""What would a T-withholding opener combination be worth?

The generator's value order is measured stage-2 conversion: withhold I 85.357%,
the chiral pieces 68.690%, the O 46.190%. A T combination has never been
measured, and it is the piece the second PC most wants left over.

Two numbers decide it and both are cheap. The stage-2 rate is 840 bag-2
prefixes solved against the residue with a T in hold. The stage-1 rate is how
many bag-1 orderings can build the residue while withholding a T, sampled
rather than swept.

    py -3 scratch/probe_hold_t_value.py [prefixes] [orderings] [seed]
"""
import collections
import itertools
import random
import sys
import time

from build_opener_routes import (
    _BAG2_FILLER,
    _COMBINATIONS,
    _REGION_LINES,
    _combination_tilings,
    build_setup_route,
    combination_pattern,
    completion_start_board,
    residue_board,
)
from ttr.agent.blitz.patterns import _route_observation, route_board_mask
from ttr.agent.blitz.rust_core import _replay_rust_locks, solve_rust_pc_boundary
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import clear_legal_locks_cache

PIECES = "IJLOSTZ"
_STANDARD_BAG1 = "ISTZLOJ"


def _pattern_for(mask, fallback):
    """Any one-of-each-six tiling of ``mask``, as the Pattern the DFS narrows from.

    build_setup_route wants a Pattern to seed _combination_tilings, which then
    returns every tiling of the same SHAPE by the six pieces other than the
    withheld one -- so which seed tiling is handed in does not matter, only its
    cell union does.
    """
    from build_chain_routes import multiset_tilings

    # multiset_tilings works in REGION coordinates (row 0 at the top of the
    # four rows); a Pattern is in board coordinates, because build_setup_route
    # compares it against added_cells on a real board. Convert on the way out.
    cells = frozenset(
        (r, c) for r in range(4) for c in range(10) if mask >> (r * 10 + c) & 1
    )
    if frozenset().union(*fallback.values()) == frozenset(
        (r + 36, c) for r, c in cells
    ):
        return fallback
    for tiling in multiset_tilings(cells, 6):
        pieces = [piece for piece, _cells in tiling]
        if len(set(pieces)) == 6:
            return {
                piece: frozenset((r + 36, c) for r, c in shape)
                for piece, shape in tiling
            }
    raise SystemExit(f"mask {mask} has no one-of-each six-piece tiling")


def main():
    prefixes = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    orderings = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 20260830)
    pattern = combination_pattern("standard")
    residue = residue_board(_STANDARD_BAG1, pattern=pattern, held="I")
    mask = int(sys.argv[4]) if len(sys.argv) > 4 else route_board_mask(residue)
    print(f"residue mask {mask}"
          + ("" if len(sys.argv) > 4 else "   (the committed PCO residue)"))
    all_prefixes = ["".join(p) for p in itertools.permutations(PIECES, 4)]
    rng.shuffle(all_prefixes)

    started = time.time()
    solved = collections.Counter()
    for held in ("T", "I"):
        for index, prefix in enumerate(all_prefixes[:prefixes]):
            start = completion_start_board(
                residue, prefix + "".join(p for p in PIECES if p not in prefix),
                mask=mask, held=held,
            )
            result = solve_rust_pc_boundary(
                current=prefix[0], hold=held, preview=prefix[1:],
                bag_index=_route_observation(start).next_queue_bag_index,
                initial_mask=mask, max_locks=4, max_lines=_REGION_LINES,
                candidate_limit=64, max_states=200_000,
                signatures="any", include_soft_drop=True, use_cargo=False,
            )
            ok = False
            for plan in result.plans:
                if _replay_rust_locks(
                    start, plan.locks, allow_hold=True,
                    handling=DEFAULT_HANDLING, include_soft_drop=True,
                ) is not None:
                    ok = True
                    break
            solved[held] += ok
            if index % 50 == 49:
                clear_legal_locks_cache()
                print(f"  stage 2 held={held}: {index + 1}/{prefixes}, "
                      f"{solved[held]} solved, {time.time() - started:.0f}s",
                      flush=True)
    print()
    for held in ("T", "I"):
        print(f"stage 2 withholding {held}: {solved[held]}/{prefixes} = "
              f"{solved[held] / prefixes:.4f}"
              + ("   (library says 0.8536)" if held == "I" else ""))

    # Stage 1: can a bag-1 ordering build the residue shape while holding a T?
    bags = ["".join(p) for p in itertools.permutations(PIECES)]
    rng.shuffle(bags)
    stage1 = collections.Counter()
    started = time.time()
    shape = _pattern_for(mask, pattern)
    for index, bag in enumerate(bags[:orderings]):
        for held in ("T", "I"):
            tilings = _combination_tilings(shape, held)
            if not tilings:
                stage1[f"{held}/no-tiling"] += 1
                continue
            route = build_setup_route(
                bag, pattern=tilings[0], tilings=tilings, require_hold=held,
            )
            stage1[held] += route is not None
        if index % 25 == 24:
            clear_legal_locks_cache()
            print(f"  stage 1: {index + 1}/{orderings} {dict(stage1)} "
                  f"{time.time() - started:.0f}s", flush=True)
    print()
    for held in ("T", "I"):
        print(f"stage 1 withholding {held}: {stage1[held]}/{orderings} = "
              f"{stage1[held] / orderings:.4f}"
              + ("   (library says 0.3750)" if held == "I" else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
