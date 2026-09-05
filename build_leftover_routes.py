"""Generate the per-leftover chain libraries: a second PC in 4 + 6.

The opener lands on an empty board at bag phase 5 with four pieces left of bag
2 -- what is in hold plus bag2[4:7]. The second perfect clear is those four plus
six of bag 3, which is the structure the published second-PC tables use, and it
splits at exactly one place:

    landing      dealt 12, phase 5   hold H, current bag2[4],
                                     preview bag2[5..6] + bag3[0..2]
      stage A  4 locks   the four leftovers -> a 16-cell residue
    boundary     dealt 16, phase 2   hold bag3[0], current bag3[1],
                                     preview bag3[2..6]      <- ALL of bag 3
      stage B  6 locks   six of bag 3 -> empty

**Neither stage commits on hidden information.** Stage A places only the four
leftovers, all visible at the landing; four placements later the hold plus
current plus a five-deep preview is every piece of bag 3, so stage B chooses
with nothing unseen. That is why the tables can key on the leftover multiset,
and it is what makes a library able to capture nearly all of the ceiling.

Stage A is a cell assignment -- it never clears a line, so its four placements
are four real tetrominoes tiling the target shape. Stage B is NOT: it clears as
it fills, and a lock placed after a clear occupies no tetromino-shaped set of
the original region, so it is solved and not assigned.

**Shapes are ranked by measured conversion, never by reachability or by tiling
count.** Conversion spans 0.440 to 1.000 across shapes a tiling screen rates
equally, and the most reachable shape in the candidate set is the worst
converter in it. Tiling count shortlists; measurement ranks.

    py -3 build_leftover_routes.py --shape <mask> [--orderings N]
    py -3 build_leftover_routes.py --stage-a-only
"""

from __future__ import annotations

import argparse
import itertools
from collections import Counter
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Sequence

from build_chain_routes import (
    build_stage_route,
    cells_to_mask,
    multiset_tilings,
    _stage_board,
)
from ttr.agent.blitz.patterns import (
    PC_REGION_LINES,
    PcRoute,
    _route_observation,
    load_pc_routes_json,
    route_board_mask,
    save_pc_routes_json,
)
from ttr.agent.blitz.route_exec import (
    RouteValidationError,
    board_is_empty,
    replay_route,
    target_from_lock,
)
from ttr.agent.blitz.rust_core import _replay_rust_locks, solve_rust_pc_boundary
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import BOARD_COLS, Board
from ttr.cli import _board_from_blitz_rust_boundary

_PIECES = "IJLOSTZ"
_LANDING_PHASE = 5
_BOUNDARY_PHASE = 2
_STAGE_A_LOCKS = 4
_STAGE_B_LOCKS = 6
# Stage A reads the current piece and THREE preview slots. Four placements
# advance the queue four times and the fourth piece comes out of hold, so the
# letters it PLACES are the four leftovers -- but the closing swap also reads
# bag3[0], in preview slot 2, because swapping for a piece of the same letter
# produces an identical placement that cached_legal_locks deduplicates away.
# A route filed at depth 2 is therefore served to seven boards and cannot
# resolve its last target on one of them, and the runtime finds that out three
# placements in: the commit-time check is on targets[0], so the route is
# committed, plays three pieces, and then bails into a shape the chain cannot
# use. Depth 3 keys it on 10,290 prefixes instead of 1,470 and every one of
# them resolves.
#
# Nothing else had to change for it. The DFS enumerates locks on the board it
# is given, so on a board whose bag3[0] collides it simply closes on a
# different leftover -- measured over three keys and all seven heads: 21 of 21
# build, replay, and leave bag3[0] in the buffer.
_STAGE_A_PREVIEW_DEPTH = 3
# Where bag3[0] sits in the landing's preview: hold, bag2[4], then
# preview = bag2[5], bag2[6], bag3[0], bag3[1], bag3[2].
_BAG3_HEAD_SLOT = 2
# The budget. Measured against candidate_limit=32/max_states=60000: 0.550
# against 0.567 conversion at 2.6x the speed, and a 29-second worst case
# against 434. The worst case matters more than the mean for a sweep that has
# to survive being interrupted.
_CANDIDATE_LIMIT = 12
_MAX_STATES = 12_000
# Cleared aggressively, and it costs almost nothing: the cache is keyed on the
# board, and the queue is part of the board, so consecutive keys share no
# entries and there is nothing to hit. What it does buy is not dying -- the
# cache is bounded at 2048 ENTRIES, not by size, and each entry holds every
# legal lock for a board with a grid apiece. At 100 keys between clears this
# sweep reached 1.98 GB in 45 CPU-minutes and was still climbing; over 1470
# keys that is a process killed somewhere past the middle, and the sweep writes
# only at the end.
_CACHE_CLEAR_INTERVAL = 10
# Written to disk this often. A stage-B shape is seven to fourteen hours and
# this project has been interrupted twelve times; a sweep that writes only at
# the end turns any of them into a total loss.
#
# 250 was too coarse to do that job. At ten to seventeen seconds an ordering it
# is an hour between writes, and four sweeps stopped after 70 to 160 orderings
# each had written NOTHING -- eight hundred solves lost because none of them
# had reached its first checkpoint. Fifty is twelve writes across a six-hundred
# ordering slice and the write is a few hundred kilobytes.
_CHECKPOINT_INTERVAL = 50

STAGE_A_PATH = Path("data/blitz/pco_leftover_stage_a_routes.json")
STAGE_B_PATH = Path("data/blitz/pco_leftover_stage_b_routes.json")
COVERAGE_PATH = Path("data/blitz/pco_leftover_coverage.json")


def mask_cells(mask: int) -> frozenset:
    return frozenset(
        (row, col)
        for row in range(PC_REGION_LINES)
        for col in range(BOARD_COLS)
        if mask >> (row * BOARD_COLS + col) & 1
    )


def tails() -> tuple[tuple[str, ...], ...]:
    """Every ordered three of the seven pieces: the tail of bag 2."""
    return tuple(itertools.permutations(_PIECES, 3))


def bag_orderings() -> tuple[str, ...]:
    return tuple("".join(order) for order in itertools.permutations(_PIECES))


def sweep_stage_a(
    shapes: Sequence[int], limit: int | None = None, checkpoint=None,
    start: int = 0,
) -> tuple:
    """One route per (landing hold, bag-2 tail) that can build a chosen shape.

    Shapes are tried in the order given, which is descending measured
    conversion, and the first that builds is emitted -- the runtime commits the
    first candidate that resolves, so the choice has to be made here. It cannot
    be made on the board: stage A commits at the landing, before bag 3's order
    is known.

    The four placements must be exactly the four leftovers. Nothing enforces
    that directly; it falls out of the target shape being sixteen cells and the
    walk placing four pieces into it with no clears, because the only pieces
    reachable in four placements are hold plus bag2[4:7] -- and whichever of
    them is not placed would leave the shape short.
    """
    routes: list[PcRoute] = []
    rejected = 0
    per_shape: dict[int, int] = {mask: 0 for mask in shapes}
    tilings = {mask: multiset_tilings(mask_cells(mask), _STAGE_A_LOCKS)
               for mask in shapes}
    for mask in shapes:
        if not tilings[mask]:
            raise RouteValidationError(
                f"shape {mask} admits no four-piece tiling"
            )
    # The exact necessary condition, and it is free from the tilings already in
    # hand. Stage A never clears, so its four placements ARE four tetrominoes
    # tiling the shape: a key whose four leftovers are not one of the shape's
    # tiling multisets cannot build it in any order, with any use of hold.
    # Without this the walk is asked to prove that seven times over per key and
    # the sweep costs 49 machine-hours over ten shapes instead of about twelve.
    admits = {
        mask: {"".join(sorted(piece for piece, _cells in tiling))
               for tiling in tilings[mask]}
        for mask in shapes
    }
    keys = [(hold, "".join(tail), head)
            for hold in _PIECES for tail in tails() for head in _PIECES]
    # A contiguous slice, so the 10,290 keys can be split across cores. The
    # slice is part of the run and not of the key, so two slices never produce
    # a route for the same key and a merge cannot double-count.
    # ``limit is not None``, not ``limit``: a resumed run that has already
    # finished its slice computes a limit of zero, and a falsy test turns that
    # into "sweep everything from here to the end of the key space".
    keys = keys[start:] if limit is None else keys[start:start + limit]
    started = time.time()
    for index, (hold, tail, head) in enumerate(keys):
        if index % _CACHE_CLEAR_INTERVAL == _CACHE_CLEAR_INTERVAL - 1:
            clear_legal_locks_cache()
            print(f"  stage A: {index + 1}/{len(keys)} keys, {len(routes)} "
                  f"routes, {time.time() - started:.0f}s", flush=True)
        if checkpoint and index % _CHECKPOINT_INTERVAL == _CHECKPOINT_INTERVAL - 1:
            checkpoint(tuple(routes), index + 1)
        board = _stage_board(tail[0], hold, tail[1:] + head, _LANDING_PHASE, 0)
        # Exactly the four leftovers, as a multiset. The queue advances on
        # every placement, so by the fourth the current piece is already
        # bag3[0]; without this the walk places it, the route depends on a
        # preview slot its declared depth says it never reads, and -- worse --
        # the boundary no longer holds bag3[0], which is what makes stage B
        # see all seven pieces of bag 3.
        leftovers = Counter(hold + tail)
        letters = "".join(sorted(hold + tail))
        for mask in shapes:
            if letters not in admits[mask]:
                continue
            found = build_stage_route(
                board, mask_cells(mask), tilings[mask], filled=frozenset(),
                name=f"leftover-a-{mask}-{hold}{tail}{head}",
                locks=_STAGE_A_LOCKS, preview_depth=_STAGE_A_PREVIEW_DEPTH,
                pieces=leftovers, final_uses_hold=True,
            )
            if found is None:
                continue
            route, _left = found
            try:
                _validate_stage_a(route, board, mask)
            except RouteValidationError:
                # Not a generator bug and not a coverage gap: a route whose
                # declared preview depth it cannot honour is simply not
                # emitted, and the next shape is tried.
                #
                # The cause is worth knowing. A target carrying used_hold=True
                # is unresolvable on any board where the buffer and the current
                # piece share a LETTER: the swap produces an identical
                # placement, cached_legal_locks deduplicates it, and zero locks
                # come back with used_hold set. So a route that ends on a swap
                # replays on the board it was built for and not on one whose
                # unread preview slot happens to collide.
                rejected += 1
                continue
            routes.append(route)
            per_shape[mask] += 1
            break
    coverage = {
        "key_start": start,
        "keys_tested": len(keys),
        "keys_solved": len(routes),
        "rate": len(routes) / len(keys) if keys else 0.0,
        "per_shape": {str(k): v for k, v in per_shape.items()},
        "routes_rejected_for_preview_depth": rejected,
        "seconds": round(time.time() - started, 1),
    }
    return tuple(routes), coverage


def _validate_stage_a(route: PcRoute, board: Board, mask: int) -> None:
    """Replay it, and check the preview depth it declares against real boards.

    The depth claim is structural -- four targets advance the queue four times,
    so the stage reads the current piece and two preview slots whatever it does
    with hold -- but the library takes it literally and returns the route for
    every board sharing the prefix, so it is checked against boards whose
    unread slots differ.
    """
    landed = replay_route(board, route)
    if landed is None or route_board_mask(landed) != mask:
        raise RouteValidationError(f"{route.name} does not leave shape {mask}")
    observation = route.start_observation
    # The boundary must hold bag3[0] and be at bag phase 2, because that is
    # what puts all seven pieces of bag 3 in view for stage B. Checked on the
    # board rather than argued from the piece multiset.
    if landed.hold != observation.preview[_BAG3_HEAD_SLOT]:
        raise RouteValidationError(
            f"{route.name} does not leave bag3[0] in the buffer"
        )
    if _route_observation(landed).next_queue_bag_index != _BOUNDARY_PHASE:
        raise RouteValidationError(f"{route.name} lands off bag phase 2")
    head = "".join(observation.preview[:_STAGE_A_PREVIEW_DEPTH])
    for tail in ("IJLOSTZ", "ZTSOLJI"):
        probe = _stage_board(
            observation.current, observation.hold, head + tail,
            _LANDING_PHASE, 0,
        )
        landed = replay_route(probe, route)
        if landed is None or route_board_mask(landed) != mask:
            raise RouteValidationError(
                f"{route.name} reads past preview slot "
                f"{_STAGE_A_PREVIEW_DEPTH}"
            )


def sweep_stage_b(
    mask: int, orderings: Sequence[str], checkpoint=None
) -> tuple:
    """Solve the six-lock finish for one shape, over bag-3 orderings.

    Keyed on the whole ordering and not on a prefix: the six placements consume
    six of the seven pieces of bag 3, so every one of them is in the key and
    nothing collapses the way the opener's 840 prefixes do.

    Solved rather than assigned. Stage B clears lines as it fills, and a lock
    placed after a clear does not occupy a tetromino-shaped set of the original
    region -- fourteen of twenty committed PCO completions contain such a lock
    -- so exact cover over the free cells cannot enumerate these.
    """
    routes: list[PcRoute] = []
    times: list[float] = []
    started = time.time()
    for index, bag3 in enumerate(orderings):
        if index % _CACHE_CLEAR_INTERVAL == _CACHE_CLEAR_INTERVAL - 1:
            clear_legal_locks_cache()
            median = statistics.median(times)
            print(f"  stage B {mask}: {index + 1}/{len(orderings)}, "
                  f"{len(routes)} solved, median {median:.1f}s, "
                  f"max {max(times):.1f}s, {time.time() - started:.0f}s",
                  flush=True)
        if checkpoint and index % _CHECKPOINT_INTERVAL == _CHECKPOINT_INTERVAL - 1:
            checkpoint(tuple(routes), index + 1)
        board = _board_from_blitz_rust_boundary(
            bag3[1], bag3[0], bag3[2:] + _PIECES, _BOUNDARY_PHASE,
            initial_mask=mask, mask_lines=PC_REGION_LINES,
        )
        clock = time.time()
        result = solve_rust_pc_boundary(
            current=bag3[1], hold=bag3[0], preview=bag3[2:],
            bag_index=_route_observation(board).next_queue_bag_index,
            initial_mask=mask, max_locks=_STAGE_B_LOCKS,
            max_lines=PC_REGION_LINES,
            candidate_limit=_CANDIDATE_LIMIT, max_states=_MAX_STATES,
            signatures="any", include_soft_drop=True, use_cargo=False,
        )
        times.append(time.time() - clock)
        for plan in result.plans:
            bridged = _replay_rust_locks(
                board, plan.locks, allow_hold=True,
                handling=DEFAULT_HANDLING, include_soft_drop=True,
            )
            if bridged is None:
                continue
            final, locks = bridged
            if not board_is_empty(final):
                continue
            route = PcRoute(
                name=f"leftover-b-{mask}-{bag3}",
                targets=tuple(target_from_lock(lock) for lock in locks),
                start_observation=_route_observation(board),
                start_mask=mask,
            )
            landed = replay_route(board, route)
            if landed is None or not board_is_empty(landed):
                raise RouteValidationError(f"{route.name} does not clear")
            routes.append(route)
            break
    coverage = {
        "shape": mask,
        "orderings_tested": len(orderings),
        "orderings_solved": len(routes),
        "rate": len(routes) / len(orderings) if orderings else 0.0,
        # Median and max, never a mean: this machine suspends between sessions
        # and one suspended solve moved a mean from 10.0s to 131.4s.
        "median_solve_s": round(statistics.median(times), 2) if times else 0.0,
        "max_solve_s": round(max(times), 1) if times else 0.0,
        "seconds": round(time.time() - started, 1),
    }
    return tuple(routes), coverage


def _load(path: Path) -> tuple[PcRoute, ...]:
    return load_pc_routes_json(path) if path.exists() else ()


def _route_files(paths: Sequence[str]) -> list[Path]:
    """The route files among ``paths``, dropping the sidecars beside them.

    A slice writes ``<name>.json`` next to ``<name>.progress.json`` and
    ``<name>.stats.json``, so the obvious ``--merge scratch/stageb/*.json``
    hands all three to the loader and dies on "unsupported PC route data
    schema". Filtering here rather than asking the caller to write a cleverer
    glob, because the obvious glob is the one that will be used.
    """
    return [Path(p) for p in paths
            if not Path(p).name.endswith((".progress.json", ".stats.json"))]


def _coverage() -> dict:
    if COVERAGE_PATH.exists():
        return json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))
    return {"schema": "ttr.blitz.pc_leftover_coverage.v1", "shapes": {}}


def _write_coverage(coverage: dict) -> None:
    payload = json.dumps(coverage, indent=2, sort_keys=True)
    COVERAGE_PATH.write_bytes(payload.encode() + bytes([10]))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=int, default=None,
                        help="sweep stage B for this residue mask, and merge "
                             "it with whatever is already committed")
    parser.add_argument("--shapes", default=None,
                        help="comma-separated masks for the stage-A sweep, "
                             "IN DESCENDING MEASURED CONVERSION -- the runtime "
                             "commits the first that resolves")
    parser.add_argument("--stage-a-only", action="store_true")
    parser.add_argument("--orderings", type=int, default=None,
                        help="truncate the stage-B key space, for a smoke run")
    parser.add_argument("--keys", type=int, default=None,
                        help="truncate the stage-A key space, for a smoke run")
    # One shape is fourteen hours and the machine has sixteen cores, so shapes
    # are swept concurrently. They cannot share an output file: each run reads
    # the routes of the OTHER shapes once at the start and rewrites the whole
    # file, so two concurrent runs would each drop the other's work. Sweeping
    # to a per-shape file and merging afterwards makes that impossible rather
    # than unlikely.
    parser.add_argument("--stage-b-path", default=None,
                        help="write the stage-B sweep here instead of the "
                             "committed library, for a concurrent run")
    parser.add_argument("--ordering-start", type=int, default=0,
                        help="first bag-3 ordering to sweep, for a split run")
    parser.add_argument("--key-start", type=int, default=0,
                        help="first stage-A key to sweep, for a split run")
    parser.add_argument("--stage-a-path", default=None,
                        help="write the stage-A sweep here instead of the "
                             "committed library, for a concurrent run")
    parser.add_argument("--merge-a", nargs="*", default=None,
                        help="merge these stage-A route files into the "
                             "committed library and exit")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted stage-B sweep from its "
                             "checkpointed position")
    parser.add_argument("--merge", nargs="*", default=None,
                        help="merge these stage-B route files into the "
                             "committed library and exit")
    args = parser.parse_args(argv)
    coverage = _coverage()

    if args.merge_a is not None:
        merged: dict[str, PcRoute] = {
            route.name: route for route in _load(STAGE_A_PATH)
        }
        for path in _route_files(args.merge_a):
            for route in load_pc_routes_json(path):
                merged[route.name] = route
        routes = tuple(merged.values())
        save_pc_routes_json(routes, STAGE_A_PATH)
        coverage.setdefault("stage_a", {})["keys_solved"] = len(routes)
        _write_coverage(coverage)
        # Not start_mask: every stage-A route starts on an EMPTY board, so
        # they all carry mask 0 and counting those says "1 shape" for any
        # library. The shape a route BUILDS is in its name.
        shapes = {route.name.split("-")[2] for route in routes}
        print(f"merged {len(routes)} stage-A routes building "
              f"{len(shapes)} shapes over {len(routes) / 10290:.3f} "
              f"of the key space")
        return 0

    if args.merge is not None:
        merged: dict[tuple, PcRoute] = {}
        for route in _load(STAGE_B_PATH):
            merged[(route.start_mask, route.name)] = route
        for path in _route_files(args.merge):
            for route in load_pc_routes_json(path):
                merged[(route.start_mask, route.name)] = route
        routes = tuple(merged.values())
        save_pc_routes_json(routes, STAGE_B_PATH)
        # Slice stats have to be ADDED UP, not assigned. Writing each sidecar
        # into coverage["shapes"][shape] leaves whichever file the glob yielded
        # last, so a shape swept in eight slices was recorded as "625/630" --
        # one eighth of itself, indistinguishable from a shape that had barely
        # been started.
        totals: dict[str, dict] = {}
        for path in _route_files(args.merge):
            stats_path = path.with_suffix(".stats.json")
            if not stats_path.exists():
                continue
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            row = totals.setdefault(str(stats["shape"]), {
                "shape": stats["shape"], "orderings_tested": 0,
                "orderings_solved": 0, "slices": 0,
                "median_solve_s": [], "max_solve_s": 0.0, "seconds": 0.0,
            })
            row["orderings_tested"] += stats["orderings_tested"]
            row["orderings_solved"] += stats["orderings_solved"]
            row["slices"] += 1
            row["median_solve_s"].append(stats["median_solve_s"])
            row["max_solve_s"] = max(row["max_solve_s"], stats["max_solve_s"])
            row["seconds"] += stats["seconds"]
        for shape, row in totals.items():
            medians = sorted(row.pop("median_solve_s"))
            # The slice medians, not a median of them: they are what the sweep
            # actually saw, and the spread across slices is the useful part.
            row["median_solve_s_min"] = medians[0]
            row["median_solve_s_max"] = medians[-1]
            row["rate"] = (row["orderings_solved"] / row["orderings_tested"]
                           if row["orderings_tested"] else 0.0)
            row["seconds"] = round(row["seconds"], 1)
            coverage.setdefault("shapes", {})[shape] = row
        coverage["stage_b_routes"] = len(routes)
        _write_coverage(coverage)
        print(f"merged {len(routes)} stage-B routes over "
              f"{len({r.start_mask for r in routes})} shapes")
        return 0

    if args.shapes or args.stage_a_only:
        shapes = (
            [int(v) for v in args.shapes.split(",")] if args.shapes
            else [int(k) for k in coverage.get("stage_a", {}).get("shapes", [])]
        )
        if not shapes:
            raise SystemExit("--shapes is required for the stage-A sweep")
        stage_a_path = (Path(args.stage_a_path) if args.stage_a_path
                        else STAGE_A_PATH)
        # The same position file stage B keeps, for the same reason: three
        # hours of keys, and a key with no route leaves nothing behind to
        # infer a position from.
        progress_a = stage_a_path.with_suffix(".progress.json")
        start = args.key_start
        keys = args.keys
        kept_a: tuple[PcRoute, ...] = ()
        if args.resume and progress_a.exists():
            state = json.loads(progress_a.read_text(encoding="utf-8"))
            kept_a = _load(stage_a_path)
            if keys is not None:
                keys -= state["done"] - args.key_start
            start = state["done"]
            print(f"resuming stage A at key {start} with {len(kept_a)} routes")
            if keys is not None and keys <= 0:
                print("slice already complete")
                return 0

        def checkpoint_a(routes, done):
            save_pc_routes_json(kept_a + routes, stage_a_path)
            progress_a.write_bytes(
                json.dumps({"done": start + done}).encode() + bytes([10])
            )
            print(f"    checkpoint: {len(kept_a) + len(routes)} routes at key "
                  f"{start + done}", flush=True)

        routes, stats = sweep_stage_a(shapes, keys, checkpoint_a, start)
        routes = kept_a + routes
        save_pc_routes_json(routes, stage_a_path)
        progress_a.write_bytes(
            json.dumps({"done": start + (keys if keys else 10290 - start)}
                       ).encode() + bytes([10])
        )
        stats["keys_solved"] = len(routes)
        stats["shapes"] = shapes
        if stage_a_path == STAGE_A_PATH:
            coverage["stage_a"] = stats
            _write_coverage(coverage)
        else:
            stage_a_path.with_suffix(".stats.json").write_bytes(
                json.dumps(stats, indent=2, sort_keys=True).encode()
                + bytes([10])
            )
        print(json.dumps(stats, indent=2, sort_keys=True))
        return 0

    if args.shape is None:
        raise SystemExit("give --shape for a stage-B sweep, or --shapes for A")

    # Sliced the way stage A is, and for the same reason: one shape is 5040
    # solves at seven to seventeen seconds, which is nine to twenty-four hours
    # in one process and under two across a dozen. A slice is part of the run
    # and not of the key, so two slices never answer the same ordering.
    orderings = bag_orderings()[args.ordering_start:]
    if args.orderings:
        orderings = orderings[:args.orderings]
    # Merged, not overwritten: one shape at a time is the point, so a run that
    # is interrupted leaves the shapes already swept intact on disk. Read once,
    # before the sweep, so a checkpoint does not re-read its own output.
    stage_b_path = Path(args.stage_b_path) if args.stage_b_path else STAGE_B_PATH
    kept = tuple(r for r in _load(stage_b_path) if r.start_mask != args.shape)
    # Resume where an interrupted run stopped. A shape is ten to fourteen
    # hours and this project has been interrupted thirteen times; the
    # checkpoint already saved the ROUTES, but without the position a resumed
    # run re-solves every ordering it had already answered, which is the whole
    # cost again. Orderings are swept in a fixed order, so a count is enough --
    # and it has to be a count rather than the solved route names, because an
    # ordering with no solution leaves no trace and would be retried forever.
    progress = stage_b_path.with_suffix(".progress.json")
    done = 0
    if args.resume and progress.exists():
        done = int(json.loads(progress.read_text(encoding="utf-8"))["done"])
        solved = tuple(r for r in _load(stage_b_path)
                       if r.start_mask == args.shape)
        print(f"resuming {args.shape} at ordering {done} "
              f"with {len(solved)} routes already solved")
        kept = kept + solved
        orderings = orderings[done:]

    def checkpoint_b(routes, at):
        save_pc_routes_json(kept + routes, stage_b_path)
        progress.write_bytes(
            json.dumps({"shape": args.shape, "done": done + at}).encode()
            + bytes([10])
        )
        print(f"    checkpoint: {len(routes)} routes at ordering {done + at}",
              flush=True)

    routes, stats = sweep_stage_b(args.shape, orderings, checkpoint_b)
    save_pc_routes_json(kept + routes, stage_b_path)
    progress.write_bytes(
        json.dumps({"shape": args.shape, "done": done + len(orderings)}).encode()
        + bytes([10])
    )
    stats["ordering_start"] = args.ordering_start + done
    stats["orderings_tested"] += done
    stats["orderings_solved"] = len(kept) - len(
        [r for r in kept if r.start_mask != args.shape]
    ) + len(routes)
    stats["rate"] = (stats["orderings_solved"] / stats["orderings_tested"]
                     if stats["orderings_tested"] else 0.0)
    if stage_b_path == STAGE_B_PATH:
        coverage.setdefault("shapes", {})[str(args.shape)] = stats
        coverage["stage_b_routes"] = len(kept) + len(routes)
        _write_coverage(coverage)
    else:
        # A concurrent run must not touch the shared coverage file either: it
        # reads once and rewrites whole, so two of them lose an entry between
        # them. --merge folds these sidecars back in.
        stage_b_path.with_suffix(".stats.json").write_bytes(
            json.dumps(stats, indent=2, sort_keys=True).encode() + bytes([10])
        )
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
