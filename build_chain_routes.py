"""Generate the chain libraries: a SECOND perfect clear, from bag phase 5.

The opener lands on an empty board at bag phase 5 with a piece in hold, on
every completion it makes (219 of 219 measured). From there a four-line PC is
ten placements, and the pieces for them are not all visible at once -- so the
chain is staged, the same way the opener is, and for the same reason.

It rebuilds **the opener's own residue**. Nothing else was worth building: the
PCO residue's four-lock completion is already solved for 85.4% of piece
orderings withholding the I, the committed routes for it clear at bag phase 4
exactly as they do at phase 1 (the targets are absolute landings; only the
solver's belief about unseen pieces ever depended on the phase, and here there
are none), and they never read past the third preview slot. So the chain's
third stage is a *re-keying* of the opener's completion library and no solver
runs for it at all.

The residue is two disconnected parts -- a staircase and a 4x3 rectangle, with
three empty columns between them, so no tetromino can span both -- which is
what makes the 3 + 3 split natural: one stage fills one part.

    landing            phase 5, empty, hold H, current bag2[4]
      bridge   3 locks   {H, bag2[4:7]}          -> half of the residue
    boundary 1         phase 1, current bag3[0], a full fresh bag visible
      setup    3 locks   {H', bag3[0:3]}         -> the whole residue
    boundary 2         phase 4, current bag3[3]
      completion 4 locks {H'', bag3[3:7]}        -> empty

Each stage reads only pieces that are visible when it commits, and declares how
much of the preview it reads, so the libraries are keyed on 1470-odd prefixes
rather than on 308,700 five-deep previews.

    py -3 build_chain_routes.py [--bag-limit N] [--smoke]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from build_opener_routes import (
    COMPLETION_PATH,
    added_cells,
    pattern_cells,
    piece_placements,
)
from ttr.agent.blitz.patterns import (
    MIRRORED_PCO_HOLD_I,
    PC_REGION_LINES,
    STANDARD_PCO_HOLD_I,
    PcRoute,
    PcRouteObservation,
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
from ttr.agent.input_planner import cached_legal_locks, clear_legal_locks_cache
from ttr.board import BOARD_COLS, BOARD_ROWS, Board
from ttr.cli import _board_from_blitz_rust_boundary


_PIECES = "IJLOSTZ"
_REGION_TOP = BOARD_ROWS - PC_REGION_LINES
# The landing the opener leaves. The two boundaries follow from it and from the
# stage lengths, because a placement advances the bag phase by one: three locks
# to the first boundary, six to the second.
#
# A phase is a PARAMETER and not a constant because the chain lands where it
# can be run again. Ten placements advance the phase by 3, so a chain from
# phase 5 lands on phase 1, one from phase 1 lands on 4, and the orbit
# 5 -> 1 -> 4 -> 0 -> 3 -> 6 -> 2 -> 5 closes after seven -- which is the
# "seven four-line PCs return to their own phase" law, made useful. Sweeping
# every phase in that orbit is an unbounded chain and costs one more run each.
_LANDING_PHASE = 5
# Three locks each for the bridge and the setup, four for the completion: ten
# placements, forty cells, four lines.
_STAGE_LOCKS = 3

# A bridge reads the current piece and two preview slots; a setup the same; a
# completion the current piece and three. Declared on the route so the library
# keys on the prefix instead of on all five slots.
_STAGE_PREVIEW_DEPTH = 2
_COMPLETION_PREVIEW_DEPTH = 3
# The holds the opener's completion library is keyed to, in descending stage-2
# value order. A setup chooses which of its four pieces to leave behind, so it
# can aim at these -- and aiming at the T is worth 88.6%, the I 85.4%, the
# chiral pieces 68.7%, the O 46.2%.
#
# FIVE of the seven now, not three: the O combinations brought their own
# completion library and the 4x6 block brought a hold-T one, which is also the
# best-converting of them. Counted from the artefact rather than taken from the
# combination list, because the two can drift and only the artefact decides
# what a chain setup can hand off to.
_COMPLETION_HOLDS = ("T", "I", "Z", "S", "O")
# What a setup aims to leave behind, best first. The four above are the letters
# the opener withheld and so the ones its completion library is keyed to; the
# rest follow rather than being refused, because a completion that never swaps
# is a completion for ANY hold and 479 of the 3364 distinct ones qualify. A
# hard filter here threw those away: it turned "prefer an I" into "refuse a J",
# and the J had partial cover all along.
_HOLD_PREFERENCE = _COMPLETION_HOLDS + tuple(
    piece for piece in _PIECES if piece not in _COMPLETION_HOLDS
)
# cached_legal_locks retains a LegalLock list -- and a whole Board per lock
# -- for every state it is asked about, and a soft-drop sweep asks about
# tens of thousands. Left alone it passes 2 GB inside one sweep. The cache
# buys nothing across keys anyway: the queue is part of its key.
_CACHE_CLEAR_INTERVAL = 50

BRIDGE_PATH = Path("data/blitz/pco_chain_bridge_routes.json")
FINISH_PATH = Path("data/blitz/pco_chain_finish_routes.json")
COVERAGE_PATH = Path("data/blitz/pco_chain_coverage.json")
_SMOKE_SUFFIX = ".smoke.json"


def boundary_phases(landing: int) -> tuple[int, int]:
    """The bag phases the two handoffs fall on, for a chain from ``landing``."""
    return (landing + _STAGE_LOCKS) % 7, (landing + 2 * _STAGE_LOCKS) % 7


def region_cells(pattern) -> frozenset:
    """``pattern``'s cells in region coordinates, row 0 at the top."""
    return frozenset((row - _REGION_TOP, col) for row, col in pattern_cells(pattern))


def cells_to_mask(cells: Iterable[tuple[int, int]]) -> int:
    return sum(1 << (row * BOARD_COLS + col) for row, col in cells)


def parts(cells: frozenset) -> tuple[frozenset, ...]:
    """``cells`` split into connected components, largest first by position.

    The PCO residue is a staircase and a 4x3 rectangle with three empty columns
    between them. Nothing spans the gap, so the components are exactly the
    halves a three-lock stage can fill, and finding them this way rather than
    hardcoding two masks means the split follows the shape if the shape ever
    changes.
    """
    remaining = set(cells)
    found = []
    while remaining:
        seed = min(remaining)
        stack = [seed]
        group = set()
        while stack:
            cell = stack.pop()
            if cell not in remaining:
                continue
            remaining.discard(cell)
            group.add(cell)
            row, col = cell
            stack.extend(
                (row + drow, col + dcol)
                for drow, dcol in ((1, 0), (-1, 0), (0, 1), (0, -1))
            )
        found.append(frozenset(group))
    return tuple(sorted(found, key=sorted))


def multiset_tilings(
    cells: frozenset, count: int
) -> tuple[tuple[tuple[str, frozenset], ...], ...]:
    """Every tiling of ``cells`` by ``count`` tetrominoes, repeats allowed.

    Repeats matter here and did not for the opener. The opener's six pieces are
    a bag minus one, so one of each, and ``build_opener_routes.enumerate_tilings``
    returns a ``Pattern`` -- a dict keyed by piece -- which cannot express a
    letter used twice. The chain's six come from the tail of one bag and the
    head of the next, with a hold buffer on each side, so a letter can appear
    twice and a tiling has to be a LIST of ``(piece, cells)``.

    Exact cover driven from the lowest uncovered cell, as ``enumerate_tilings``
    does: whichever piece covers it must do so, so the branching is over the
    placements containing that one cell and the walk cannot repeat a tiling.
    """
    if len(cells) != 4 * count:
        return ()
    placements = {piece: piece_placements(piece, cells) for piece in _PIECES}
    results: list[tuple[tuple[str, frozenset], ...]] = []
    chosen: list[tuple[str, frozenset]] = []

    def walk(uncovered: frozenset, depth: int) -> None:
        if not uncovered:
            if depth == count:
                results.append(tuple(chosen))
            return
        if depth == count:
            return
        target = min(uncovered)
        for piece in _PIECES:
            for placement in placements[piece]:
                if target not in placement or not placement <= uncovered:
                    continue
                chosen.append((piece, placement))
                walk(uncovered - placement, depth + 1)
                chosen.pop()

    walk(cells, 0)
    return tuple(results)


def build_stage_route(
    board: Board,
    target: frozenset,
    tilings: Sequence[Sequence[tuple[str, frozenset]]],
    *,
    filled: frozenset,
    name: str,
    require_hold: Sequence[str] | None = None,
    locks: int = _STAGE_LOCKS,
    preview_depth: int | None = _STAGE_PREVIEW_DEPTH,
    pieces: Counter | None = None,
    final_uses_hold: bool = False,
) -> tuple[PcRoute, str] | None:
    """Fill ``target`` in three placements; return the route and the piece left.

    Branching factor two, as in ``build_opener_routes.build_setup_route``: only
    the current piece and the held one are placeable, and a landing is accepted
    only when some live tiling puts that piece on exactly those cells. No target
    clears a line, so region coordinates are board rows minus the region top and
    nothing has to be translated -- which is exactly why the chain is split here
    and not further along. A stage that cleared would not be a cell assignment
    at all.

    ``require_hold`` is a *preference order* over the piece left behind, tried
    outermost so the DFS backtracks for it rather than accepting whatever it
    happens to find. The piece left behind is the next stage's hold, and the
    completion library is keyed to three of the seven letters, so leaving the
    wrong one strands the route as surely as a stranded residue did.
    """
    observation = _route_observation(board)
    ranks = {piece: index for index, piece in enumerate(require_hold or ())}
    # ``pieces`` restricts the walk to a multiset of letters. Without it a
    # four-lock stage will happily place the FIFTH piece it can reach -- the
    # queue advances on every placement, so at step four the current piece is
    # already preview[2] -- and the route then depends on a preview slot its
    # declared depth says it never reads. The validator catches that after the
    # fact; this stops it happening.
    budget = Counter(pieces) if pieces is not None else None
    best_rank = len(ranks) if ranks else 0

    def walk(state: Board, covered: frozenset, live):  # noqa: C901
        """Return ``(rank, targets, hold)`` for the best leaf under this node.

        One traversal, not one per wanted hold. The preference is over the
        piece left behind -- the next stage's hold, and the completion library
        is keyed to three of the seven letters, so leaving the wrong one
        strands the route as surely as a stranded residue did -- and searching
        three times for it cost three times the sweep. Rank 0 is returned the
        moment it is found, so the common case still stops at the first hit.
        """
        if covered == target:
            rank = ranks.get(state.hold, best_rank) if ranks else 0
            return (rank, (), state.hold) if rank < best_rank or not ranks else None
        ranked = []
        for order, lock in enumerate(
            cached_legal_locks(state, allow_hold=True, include_soft_drop=True)
        ):
            if lock.lines_cleared:
                continue
            if budget is not None and budget[lock.piece] <= 0:
                continue
            cells = frozenset(
                (row - _REGION_TOP, col)
                for row, col in added_cells(state.grid, lock.new_grid)
            )
            # The queue advances on every placement, so the piece that becomes
            # current for the LAST one is already past the pieces this stage is
            # allowed to use. Requiring that placement to come from the buffer
            # is what leaves that piece untouched -- and a letter budget cannot
            # express it, because the incoming piece may share a letter with one
            # the stage does own.
            if (
                final_uses_hold
                and not lock.used_hold
                and covered | cells == target
            ):
                continue
            if not cells <= target or cells & covered:
                continue
            narrowed = tuple(
                tiling for tiling in live
                if any(piece == lock.piece and shape == cells for piece, shape in tiling)
            )
            if not narrowed:
                continue
            ranked.append((live.index(narrowed[0]), order, lock, cells, narrowed))
        ranked.sort(key=lambda item: item[:2])
        best = None
        for _rank, _order, lock, cells, narrowed in ranked:
            if budget is not None:
                budget[lock.piece] -= 1
            found = walk(lock.board, covered | cells, narrowed)
            if budget is not None:
                budget[lock.piece] += 1
            if found is None:
                continue
            rank, targets, left = found
            candidate = (rank, (target_from_lock(lock),) + targets, left)
            if best is None or rank < best[0]:
                best = candidate
            if rank == 0:
                return best
        return best

    found = walk(board, filled & target, tuple(tilings))
    if found is None:
        return None
    _rank, targets, left = found
    if len(targets) != locks:
        raise RouteValidationError(
            f"{name}: {len(targets)} locks, expected {locks}"
        )
    return (
        PcRoute(
            name=name,
            targets=targets,
            start_observation=observation,
            start_mask=route_board_mask(board),
            preview_depth=preview_depth,
        ),
        left,
    )


def _stage_board(current, hold, preview, phase, mask):
    """A boundary board: the region as ``mask``, and a queue that outlives it."""
    return _board_from_blitz_rust_boundary(
        current, hold, preview + _PIECES + _PIECES, phase,
        initial_mask=mask, mask_lines=PC_REGION_LINES,
    )


def _validate_stage(
    route: PcRoute, board: Board, expect_mask: int, *, deep: bool = True
) -> None:
    """Replay the route, and spot-check that its declared preview depth is honest.

    The replay is per route and not negotiable: a route that does not leave the
    residue it claims is a generator bug.

    The depth claim is structural rather than empirical -- three targets advance
    the queue three times, so the stage can only ever read the current piece and
    two preview slots, whatever it does with hold -- and
    ``ChainPreviewDepthTest`` pins that argument. ``deep`` re-checks it against
    real boards whose unread slots differ, which is worth doing on a sample and
    not worth doing three thousand times.
    """
    landed = replay_route(board, route)
    if landed is None or route_board_mask(landed) != expect_mask:
        raise RouteValidationError(f"{route.name} does not leave its residue")
    if not deep:
        return
    observation = route.start_observation
    head = "".join(observation.preview[:_STAGE_PREVIEW_DEPTH])
    for tail in ("ZTSOLJI", "OOOOOOO"):
        probe = _stage_board(
            observation.current, observation.hold, head + tail,
            observation.next_queue_bag_index, route.start_mask,
        )
        landed = replay_route(probe, route)
        if landed is None or route_board_mask(landed) != expect_mask:
            raise RouteValidationError(
                f"{route.name} reads past preview slot {_STAGE_PREVIEW_DEPTH}"
            )


def _tails(limit: int | None) -> tuple[tuple[str, ...], ...]:
    """Every ordered three of the seven pieces: a bag tail, or a bag head."""
    out = tuple(itertools.permutations(_PIECES, 3))
    return out[:limit] if limit else out


def sweep_bridges(
    shape: str, residue: frozenset, limit: int | None, landing: int
) -> tuple:
    """One bridge per (landing hold, bag-2 tail) that can reach a half.

    The landing is an empty board, so the bridge starts from mask 0 and the
    only thing that varies is which four pieces it has. Both halves are tried,
    better-conditioned one first: filling the rectangle leaves an overhang-free
    boundary, and the staircase leaves the residue's single pocket, which the
    stage-2 gate admits by default but only just.
    """
    halves = parts(residue)
    tilings = {half: multiset_tilings(half, _STAGE_LOCKS) for half in halves}
    # Both halves are tried and both are emitted when both work. Which one
    # the runtime commits is decided later, by measured conversion, in
    # value_order_bridges -- the same discipline the opener's combination
    # order keeps, and for the same reason: the choice is made at the empty
    # board before bag 3 is visible, so it cannot be made on the board.
    ordered = sorted(halves, key=lambda half: -len(tilings[half]))
    routes = []
    reached: Counter = Counter()
    clear_legal_locks_cache()
    started = time.time()
    keys = [(hold, tail) for hold in _PIECES for tail in _tails(limit)]
    for index, (hold, tail) in enumerate(keys):
        if index % _CACHE_CLEAR_INTERVAL == _CACHE_CLEAR_INTERVAL - 1:
            clear_legal_locks_cache()
            print(f"  bridge {shape}: {index + 1}/{len(keys)} keys, "
                  f"{len(routes)} routes, {time.time() - started:.0f}s", flush=True)
        board = _stage_board(tail[0], hold, "".join(tail[1:]), landing, 0)
        for half in ordered:
            found = build_stage_route(
                board, half, tilings[half], filled=frozenset(),
                name=f"chain-bridge-{shape}{landing}-{hold}{''.join(tail)}-"
                     f"{cells_to_mask(half)}",
            )
            if found is None:
                continue
            route, left = found
            # The piece left behind goes in the name: it is what the setup
            # stage will be holding, and value_order_bridges needs to read it
            # back without replaying the route.
            route = PcRoute(
                f"{route.name}-{left}", route.targets,
                route.start_observation, route.start_mask, route.preview_depth,
            )
            _validate_stage(route, board, cells_to_mask(half),
                            deep=index % 10 == 0)
            routes.append(route)
            reached[(cells_to_mask(half), left)] += 1
    coverage = {
        "keys_tested": len(keys),
        "keys_solved": len({route.name.split("-")[3] for route in routes}),
        "routes": len(routes),
        "halves": {str(cells_to_mask(half)): len(tilings[half]) for half in halves},
        "seconds": round(time.time() - started, 1),
    }
    return tuple(routes), reached, coverage


def sweep_setups(
    shape: str, residue: frozenset, reached: Counter, limit: int | None,
    boundary: int,
) -> tuple:
    """One setup per (half the bridge left, hold it left, bag-3 head).

    Keyed on the board as well as the queue: two halves of the same residue
    share a bag-3 head and differ only in cells, which is exactly what
    ``start_mask`` is for.
    """
    halves = {cells_to_mask(half): half for half in parts(residue)}
    routes = []
    clear_legal_locks_cache()
    started = time.time()
    holds = {mask: sorted({left for m, left in reached if m == mask})
             for mask in halves}
    keys = [
        (mask, hold, head)
        for mask in halves
        for hold in holds[mask]
        for head in _tails(limit)
    ]
    solved = Counter()
    for index, (mask, hold, head) in enumerate(keys):
        if index % _CACHE_CLEAR_INTERVAL == _CACHE_CLEAR_INTERVAL - 1:
            clear_legal_locks_cache()
            print(f"  setup {shape}: {index + 1}/{len(keys)} keys, "
                  f"{len(routes)} routes, {time.time() - started:.0f}s", flush=True)
        rest = residue - halves[mask]
        board = _stage_board(head[0], hold, "".join(head[1:]), boundary, mask)
        found = build_stage_route(
            board, rest, multiset_tilings(rest, _STAGE_LOCKS),
            filled=halves[mask],
            name=f"chain-setup-{shape}{boundary}-{mask}-{hold}{''.join(head)}",
            require_hold=_HOLD_PREFERENCE,
        )
        if found is None:
            continue
        route, left = found
        _validate_stage(route, board, cells_to_mask(residue),
                        deep=index % 10 == 0)
        routes.append(route)
        solved[left] += 1
    coverage = {
        "keys_tested": len(keys),
        "routes": len(routes),
        "rate": len(routes) / len(keys) if keys else 0.0,
        "left_in_hold": dict(solved),
        "seconds": round(time.time() - started, 1),
    }
    return tuple(routes), coverage


def _emit_completion(route, observation, head, held, probes, boundary):
    """One chain completion route, replay-validated at bag phase 4."""
    chain = PcRoute(
        name=f"chain-completion-{boundary}-{route.start_mask}-{held}"
             f"-{observation.current}{''.join(head)}",
        targets=route.targets,
        start_observation=PcRouteObservation(
            current=observation.current,
            hold=held,
            preview=observation.preview,
            next_queue_bag_index=boundary,
        ),
        start_mask=route.start_mask,
        preview_depth=_COMPLETION_PREVIEW_DEPTH,
    )
    for tail in probes:
        probe = _stage_board(observation.current, held, "".join(head) + tail,
                             boundary, route.start_mask)
        landed = replay_route(probe, chain)
        if landed is None or not board_is_empty(landed):
            return None
    return chain


def derive_completions(boundary: int) -> tuple:
    """The opener's completion library, re-keyed at the chain's boundary.

    No solver runs. A completion route's targets are absolute landings, so what
    it needs is the residue, the held piece and the next four pieces -- not the
    bag phase, which only ever entered through the solver's belief about unseen
    pieces, and at four locks from five seen ones there are none. Verified
    rather than assumed: every emitted route is replayed on a phase-4 board and
    has to reach empty, on a board whose unread preview slots are not the ones
    it was solved against, which checks the declared depth in the same pass.

    Two extensions of the source library, both free:

    * The opener withholds four of the seven letters across its combinations
      (I, Z, S, O), so a chain setup aiming at any of those hands off to a
      keyed completion.
    * A completion that never swaps is a completion for ANY hold -- it places
      four queue pieces and never looks at the buffer. That is the only
      coverage the chain gets for J, L and T, and it is 479 of the 3364
      distinct completions. Emitted for every hold and replay-checked at each,
      rather than assumed from the ``used_hold`` flags.
    """
    source = load_pc_routes_json(COMPLETION_PATH)
    routes: list[PcRoute] = []
    seen = set()
    rejected = 0
    holds_covered: Counter = Counter()
    clear_legal_locks_cache()
    started = time.time()
    for index, route in enumerate(source):
        if index % (_CACHE_CLEAR_INTERVAL * 5) == 0 and index:
            clear_legal_locks_cache()
            print(f"  completion: {index}/{len(source)}, {len(routes)} routes, "
                  f"{time.time() - started:.0f}s", flush=True)
        observation = route.start_observation
        head = observation.preview[:_COMPLETION_PREVIEW_DEPTH]
        key = (route.start_mask, observation.hold, observation.current, head)
        if key in seen:
            continue
        seen.add(key)
        hold_free = not any(target.used_hold for target in route.targets)
        # One probe per route is both the replay validation and the depth
        # check: the probe board's unread slots are not the ones the route was
        # solved against. A second, differently ordered probe every twentieth
        # route guards against the first tail being lucky without paying for it
        # three thousand times.
        probes = ("ZTSOLJI",) if index % 20 else ("ZTSOLJI", "OOOOOOO")
        for held in (_PIECES if hold_free else (observation.hold,)):
            chain = _emit_completion(
                route, observation, head, held, probes, boundary
            )
            if chain is None:
                # Only reachable for a re-keyed hold: the route's own hold is
                # the board it was generated against and must clear.
                if held == observation.hold:
                    raise RouteValidationError(
                        f"{route.name} does not clear at bag phase {boundary}"
                    )
                rejected += 1
                continue
            routes.append(chain)
            holds_covered[held] += 1
    coverage = {
        "source_routes": len(source),
        "distinct_keys": len(seen),
        "routes": len(routes),
        "hold_free_rekeys_refused": rejected,
        "routes_by_hold": dict(sorted(holds_covered.items())),
        "seconds": round(time.time() - started, 1),
    }
    return tuple(routes), coverage


def bridge_family(route: PcRoute) -> tuple[int, str]:
    """``(half mask, piece left in hold)`` from a bridge route's name."""
    parts_ = route.name.split("-")
    return int(parts_[4]), parts_[5]


def setup_family(route: PcRoute) -> tuple[int, str]:
    """``(half mask the bridge left, piece it left in hold)`` from a setup name."""
    parts_ = route.name.split("-")
    return int(parts_[3]), parts_[4][0]


def setup_leftover(route: PcRoute) -> str | None:
    """The piece a setup route leaves in hold, from its key and its targets.

    Read back rather than replayed: the four pieces it had are in its name and
    the three it placed are in its targets, so the difference is arithmetic.
    Counted as a multiset, because the chain's pieces come from two bags and a
    letter can appear twice.
    """
    fields = route.name.split("-")
    available = Counter(fields[4][:4])
    placed = Counter(target.piece for target in route.targets)
    left = list((available - placed).elements())
    return left[0] if len(left) == 1 else None


def value_order_bridges(
    bridges: Sequence[PcRoute], finishes: Sequence[PcRoute]
) -> tuple[tuple[PcRoute, ...], dict]:
    """Sort each bridge key's candidates by the CONVERSION behind them.

    Every bridge under one key leaves a different half and a different piece in
    hold, and the runtime commits the first that resolves. The choice is made
    at the landing, before bag 3 is visible, so it cannot be made on the board
    -- it has to be made here, from measurement.

    The measurement is the two stages behind it, multiplied. Counting setups
    alone is not enough and the difference is large: what a setup leaves in
    hold decides the completion, and the completion library answers 80.5% of
    bag-3 tails for a held ``I`` against 7.9% for a held ``T``. A family with
    many setups that all leave a ``T`` converts worse than one with half as
    many that leave an ``I``, and counting cannot see it.

    So each setup is weighted by the fraction of the twenty-four bag-3 tails
    its own leftover has a keyed completion for, and the weights are summed per
    ``(half, piece left in hold)``. Getting the order wrong costs conversion on
    every contested key and NOTHING IN THE FUNNEL SAYS SO: both bridges commit,
    both run three targets, and only the handoff differs. Exactly the failure
    mode ``ValueOrderedLibraryTest`` guards against for the opener.
    """
    completion_keys = {
        (route.start_mask, route.start_observation.hold,
         route.start_observation.current,
         route.start_observation.preview[:_COMPLETION_PREVIEW_DEPTH])
        for route in finishes
        if route.name.startswith("chain-completion-")
    }
    whole = {}
    for pattern in (STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I):
        residue = region_cells(pattern)
        for half in parts(residue):
            whole[cells_to_mask(half)] = cells_to_mask(residue)

    value: Counter = Counter()
    for route in finishes:
        if not route.name.startswith("chain-setup-"):
            continue
        held = setup_leftover(route)
        if held is None:
            continue
        fields = route.name.split("-")
        mask = int(fields[3])
        head = fields[4][1:4]
        tails = [piece for piece in _PIECES if piece not in head]
        answered = sum(
            (whole[mask], held, order[0], order[1:_COMPLETION_PREVIEW_DEPTH + 1])
            in completion_keys
            for order in itertools.permutations(tails)
        )
        value[(mask, held)] += answered
    ordered = sorted(
        bridges, key=lambda route: (-value[bridge_family(route)], route.name)
    )
    report = {
        f"{mask}:{left}": count
        for (mask, left), count in sorted(value.items(), key=lambda kv: -kv[1])
    }
    return tuple(ordered), report


def _paths(smoke: bool) -> tuple[Path, Path, Path]:
    if not smoke:
        return BRIDGE_PATH, FINISH_PATH, COVERAGE_PATH
    return tuple(
        path.with_suffix(_SMOKE_SUFFIX) for path in (BRIDGE_PATH, FINISH_PATH, COVERAGE_PATH)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag-limit", type=int, default=None,
                        help="truncate the ordered-three key space, for a smoke run")
    parser.add_argument("--landing-phases", default=str(_LANDING_PHASE),
                        help="comma-separated bag phases to build a chain from; "
                             "5,1,4,0,3,6,2 is the whole four-line orbit")
    parser.add_argument("--smoke", action="store_true",
                        help="write to .smoke.json instead of the committed paths")
    args = parser.parse_args(argv)
    smoke = args.smoke or args.bag_limit is not None
    bridge_path, finish_path, coverage_path = _paths(smoke)
    landings = [int(value) for value in args.landing_phases.split(",")]

    started = time.time()
    bridges: list[PcRoute] = []
    finishes: list[PcRoute] = []
    coverage: dict = {"schema": "ttr.blitz.pc_chain_coverage.v1",
                      "bag_limit": args.bag_limit,
                      "landing_phases": landings,
                      "stages": {}}
    for landing in landings:
        boundary_one, boundary_two = boundary_phases(landing)
        print(f"landing phase {landing} -> boundaries {boundary_one}, "
              f"{boundary_two}", flush=True)
        # Completions first, and not for tidiness: it is the cheapest stage and
        # the only one that can fail for a reason the sweeps cannot -- a
        # re-keyed route that does not clear at the second boundary means the
        # phase-independence argument is wrong, and finding that out after
        # three hours of sweeping would be three hours wasted.
        completions, completion_coverage = derive_completions(boundary_two)
        finishes.extend(completions)
        for shape, pattern in (("standard", STANDARD_PCO_HOLD_I),
                               ("mirrored", MIRRORED_PCO_HOLD_I)):
            residue = region_cells(pattern)
            print(f"{shape}: residue mask {cells_to_mask(residue)}", flush=True)
            shape_bridges, reached, bridge_coverage = sweep_bridges(
                shape, residue, args.bag_limit, landing
            )
            shape_setups, setup_coverage = sweep_setups(
                shape, residue, reached, args.bag_limit, boundary_one
            )
            bridges.extend(shape_bridges)
            # Setups before completions: a setup is consulted at the first
            # boundary and a completion at the second, so they never contend,
            # but keeping the file in stage order makes it readable.
            finishes.extend(shape_setups)
            coverage["stages"][f"{shape}@{landing}"] = {
                "residue_mask": cells_to_mask(residue),
                "boundaries": [boundary_one, boundary_two],
                "bridge": bridge_coverage,
                "setup": setup_coverage,
            }
        coverage["stages"][f"completion@{landing}"] = completion_coverage
    bridges = list(bridges)
    # Value order is applied ONCE, across every shape and phase, because a
    # lookup does not know about shapes: the empty board at bag phase 5 returns
    # every bridge under its key, whichever residue they build towards, and
    # _commit_library_route takes the first that resolves. Ordering each shape
    # separately and concatenating leaves the file non-increasing within a
    # shape and arbitrary across them, which is the same bug as not ordering at
    # all for any key two shapes both cover.
    bridges, bridge_order = value_order_bridges(bridges, finishes)
    coverage["value_order"] = bridge_order
    coverage["bridge_routes"] = len(bridges)
    coverage["finish_routes"] = len(finishes)
    coverage["seconds"] = round(time.time() - started, 1)

    # Stage 1 gets the bridges; stage 2 gets the setups and the completions.
    # Both are consulted through the same lookup the opener uses and neither
    # collides with it: a bridge keys at the landing phase with a hold and an
    # opener setup at phase 1 with none; a chain setup keys against a residue
    # mask no opener route carries; a chain completion keys at a bag phase
    # nothing else uses.
    save_pc_routes_json(tuple(bridges), bridge_path)
    save_pc_routes_json(tuple(finishes), finish_path)
    payload = json.dumps(coverage, indent=2, sort_keys=True)
    coverage_path.write_bytes(payload.encode() + bytes([10]))
    print(json.dumps(coverage, indent=2, sort_keys=True))
    if smoke:
        print(f"TRUNCATED RUN -- wrote {bridge_path}, {finish_path}, "
              f"{coverage_path}. The committed libraries are untouched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
