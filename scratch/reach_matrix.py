"""Exact stage-A reach, per shape, over the whole 1470-key space.

Stage A commits on an empty board, so what it can build depends only on the
leftover key -- the landing hold plus the three-piece bag-2 tail -- and there
are 1470 of those. So reach is a property of (shape, key) and can be computed
once, exactly, instead of being sampled through landings. A landing sample then
only supplies the WEIGHTS.

Every candidate is pre-filtered on the multiset condition from
``shape_universe``: stage A never clears, so its four placements are four real
tetrominoes tiling the shape, and a key whose four leftovers are not one of the
shape's tiling multisets cannot build it in any order. That is exact and free,
and it removes about four keys in five before any board work.

A key counts as reached only if the route also passes ``_validate_stage_a`` --
the same bar ``sweep_stage_a`` emits at, since a route that cannot honour its
declared preview depth is dropped rather than shipped.

    py -3 scratch/reach_matrix.py <masks-json> <out-json>
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from build_chain_routes import build_stage_route, multiset_tilings, _stage_board
from build_leftover_routes import (
    _LANDING_PHASE,
    _STAGE_A_LOCKS,
    _STAGE_A_PREVIEW_DEPTH,
    _validate_stage_a,
    mask_cells,
    tails,
)
from shape_universe import build_universe, multisets_of
from ttr.agent.blitz.route_exec import RouteValidationError
from ttr.agent.input_planner import clear_legal_locks_cache

_PIECES = "IJLOSTZ"
KEYS = [(hold, "".join(tail)) for hold in _PIECES for tail in tails()]


def reach(mask: int, tiling_multisets: set[str]) -> tuple[list[str], int, float]:
    """Keys this shape can be built from, plus how many were rejected on depth."""
    cells = mask_cells(mask)
    tilings = multiset_tilings(cells, _STAGE_A_LOCKS)
    if not tilings:
        return [], 0, 0.0
    found_keys: list[str] = []
    rejected = 0
    started = time.time()
    tested = 0
    for index, (hold, tail) in enumerate(KEYS):
        leftovers = hold + tail
        if "".join(sorted(leftovers)) not in tiling_multisets:
            continue
        tested += 1
        if tested % 10 == 0:
            clear_legal_locks_cache()
        board = _stage_board(tail[0], hold, tail[1:], _LANDING_PHASE, 0)
        found = build_stage_route(
            board, cells, tilings, filled=frozenset(),
            name=f"reach-{mask}-{leftovers}", locks=_STAGE_A_LOCKS,
            preview_depth=_STAGE_A_PREVIEW_DEPTH,
            pieces=Counter(leftovers), final_uses_hold=True,
        )
        if found is None:
            continue
        try:
            _validate_stage_a(found[0], board, mask)
        except RouteValidationError:
            rejected += 1
            continue
        found_keys.append(leftovers)
    clear_legal_locks_cache()
    return found_keys, rejected, time.time() - started


def main() -> int:
    masks = json.loads(pathlib.Path(sys.argv[1]).read_bytes().decode())
    out = pathlib.Path(sys.argv[2])
    universe = build_universe()
    rows = json.loads(out.read_bytes().decode()) if out.exists() else {}
    for mask in masks:
        if str(mask) in rows:
            continue
        multisets = set(multisets_of(universe.get(mask, 0)))
        keys, rejected, seconds = reach(mask, multisets)
        rows[str(mask)] = keys
        out.write_bytes(json.dumps(rows).encode() + bytes([10]))
        print(f"{mask}: {len(multisets)} multisets, {len(keys)}/1470 keys "
              f"({len(keys) / 1470:.4f}), {rejected} depth-rejected, "
              f"{seconds:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
