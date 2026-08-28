"""REFUTED -- kept as the approach that does not work. See probe_cell_model.py.

Finish coverage: what fraction of bag-3 orderings clear a chosen residue?

Seven placements from ``{bridge-end hold H'} + bag 3``, searched as a cell
assignment over every legal tiling of the residue's complement rather than
solved -- the branching-factor-two DFS ``build_setup_route`` uses, generalised
to survive the line clears a finish necessarily causes.

It does not survive them. A lock placed after a clear does not occupy a
tetromino-shaped set of the original region, so the complement is not tiled by
tetrominoes and this search cannot reach most real finishes. Left in place
because the refutation is easier to read next to the thing it refutes.

    py -3 scratch/probe_finish.py <mask> [samples] [seed]
"""
import collections
import itertools
import random
import sys
import time

from chain_lib import REGION, MODEL_CELLS, build_region_route, mask_model_cells
from tiling_count import PIECES, list_tilings
from ttr.agent.blitz.route_exec import board_is_empty, replay_route
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.cli import _board_from_blitz_rust_boundary


def finish_tilings(residue_cells, held):
    """Every tiling of the complement by a multiset the finish can supply."""
    complement = MODEL_CELLS - residue_cells
    multisets = [PIECES]
    for missing in PIECES:
        if missing == held:
            continue
        multisets.append("".join(sorted(PIECES.replace(missing, "", 1) + held)))
    out = []
    for multiset in multisets:
        out.extend(list_tilings(complement, multiset))
    return tuple(out)


def main():
    mask = int(sys.argv[1])
    samples = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 4242)
    residue = mask_model_cells(mask)
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    started = time.time()
    per_hold = collections.Counter()
    tried = collections.Counter()
    tilings_for = {h: finish_tilings(residue, h) for h in PIECES}
    print(f"mask={mask} tilings per hold: "
          f"{ {h: len(t) for h, t in tilings_for.items()} }", flush=True)
    for index in range(samples):
        if index % 25 == 24:
            clear_legal_locks_cache()
        for held in PIECES:
            bag3 = rng.choice(orders)
            board = _board_from_blitz_rust_boundary(
                bag3[0], held, bag3[1:7] + "IJLOSTZ", 1,
                initial_mask=mask, mask_lines=REGION,
            )
            tried[held] += 1
            route = build_region_route(
                board, tilings_for[held], filled=residue,
                name=f"chain-finish-{held}-{bag3}", require_empty=True,
            )
            if route is None:
                continue
            landed = replay_route(board, route)
            if landed is None or not board_is_empty(landed):
                print(f"  !! {route.name} does not replay to empty")
                continue
            per_hold[held] += 1
        if index % 10 == 9:
            total = sum(tried.values())
            print(f"  {total} tried, {sum(per_hold.values())} solved, "
                  f"{time.time() - started:.0f}s", flush=True)
    total = sum(tried.values())
    print(f"\nmask={mask} finish coverage {sum(per_hold.values())}/{total} = "
          f"{sum(per_hold.values())/total:.4f}")
    for held in PIECES:
        print(f"  H'={held}: {per_hold[held]}/{tried[held]} "
              f"({per_hold[held]/max(tried[held],1):.3f})  "
              f"tilings={len(tilings_for[held])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
