"""Does the assembled 4+6 library actually chain, through the index?

Every projection on this branch that was measured through a generator call
rather than through ``PcTransitionLibrary`` has come back down when it was
finally looked up the way the runtime looks it up. So this asks the index:

  * the landing board goes to ``routes_for_board`` on the stage-A library, and
    the first candidate that replays is committed, exactly as
    ``_commit_library_route`` would;
  * the residue that leaves goes to ``routes_for_board`` on the stage-B
    library, and the chain counts only if that replays to an EMPTY board.

Partial libraries are expected while the sweeps run: a landing with no stage-A
route is a coverage gap, and one with a stage-A route but no stage-B route is a
shape that has not been swept yet. Both are reported separately, because they
mean different things and only the first is a property of the design.

    py -3 scratch/probe_chain_library.py <stage-a-glob> <stage-b-json> [n]
"""
from __future__ import annotations

import collections
import glob
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ttr.agent.blitz.patterns import (
    PcTransitionLibrary,
    load_pc_routes_json,
    route_board_mask,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.cli import _board_from_blitz_rust_boundary

_PIECES = "IJLOSTZ"


def landing_board(row, rng) -> object:
    """The landing, rebuilt from what the sampler recorded.

    The sampler records five preview slots -- bag2[5], bag2[6] and bag3[0..2]
    -- and bag 3 has four more pieces the landing cannot see. They have to be
    the four letters bag3[0..2] does not use, in some order, because bag 3 is a
    bag: padding with a fixed "IJLOSTZ" instead produces a boundary queue that
    is not a permutation of bag 3 at all, and the stage-B library, which is
    keyed on the whole ordering, then answers NOTHING. That is a probe bug that
    reads exactly like a broken library -- 0 of 8 chained before it was found.
    """
    head = row["preview"][2:5]
    rest = [p for p in _PIECES if p not in head]
    rng.shuffle(rest)
    queue = row["preview"] + "".join(rest) + "".join(
        rng.sample(_PIECES, len(_PIECES))
    )
    return _board_from_blitz_rust_boundary(
        row["current"], row["hold"], queue, row["phase"],
        initial_mask=0, mask_lines=4,
    )


def main() -> int:
    stage_a = []
    for path in glob.glob(sys.argv[1]):
        if path.endswith((".progress.json", ".stats.json")):
            continue
        stage_a.extend(load_pc_routes_json(pathlib.Path(path)))
    stage_b = load_pc_routes_json(pathlib.Path(sys.argv[2]))
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    print(f"stage A: {len(stage_a)} routes over "
          f"{len({r.start_mask for r in stage_a})} start masks; "
          f"stage B: {len(stage_b)} routes over "
          f"{len({r.start_mask for r in stage_b})} shapes")
    a_lib = PcTransitionLibrary(stage_a)
    b_lib = PcTransitionLibrary(stage_b)
    rows = json.loads(
        pathlib.Path("scratch/landings_current.json").read_bytes().decode()
    )[:count]
    tally = collections.Counter()
    shapes = collections.Counter()
    swept = {r.start_mask for r in stage_b}
    rng = random.Random(20260904)
    for index, row in enumerate(rows):
        tally["landings"] += 1
        board = landing_board(row, rng)
        residue = None
        for route in a_lib.routes_for_board(board):
            landed = replay_route(board, route)
            if landed is not None and route_board_mask(landed) == route.targets \
                    and False:
                pass
            if landed is not None:
                residue = landed
                break
        if residue is None:
            tally["no_stage_a"] += 1
            continue
        mask = route_board_mask(residue)
        tally["stage_a"] += 1
        shapes[mask] += 1
        cleared = False
        for route in b_lib.routes_for_board(residue):
            done = replay_route(residue, route)
            if done is not None and board_is_empty(done):
                cleared = True
                break
        if cleared:
            tally["chained"] += 1
        elif mask not in swept:
            tally["shape_not_swept"] += 1
        else:
            tally["stage_b_miss"] += 1
        if index % 20 == 19:
            clear_legal_locks_cache()
    n = tally["landings"]
    print(f"\nlandings                 {n}")
    print(f"  stage A committed      {tally['stage_a']}  "
          f"({tally['stage_a'] / n:.3f})")
    print(f"  no stage-A route       {tally['no_stage_a']}")
    print(f"  chained to a second PC {tally['chained']}  "
          f"({tally['chained'] / n:.3f})")
    print(f"  shape not swept yet    {tally['shape_not_swept']}")
    print(f"  stage-B miss on a swept shape {tally['stage_b_miss']}")
    print(f"  shapes built: {dict(shapes.most_common())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
