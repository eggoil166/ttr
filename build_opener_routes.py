"""Generate the committed opener route libraries.

Run once; the JSON output is committed to git and loaded at play time. This
script is never invoked during play.

    py -3 build_opener_routes.py                   # the real sweep, ~2.5 hours
    py -3 build_opener_routes.py --bag1-limit 300  # smoke run, ~7 minutes

NOT ``--bag1-limit 60``, which this file used to advertise: none of the first 60
permutations of ``IJLOSTZ`` realises either assignment, so the run dies four
seconds in on ``no bag ordering realises the standard pattern`` -- a real
failure message for a healthy generator. The orderings are enumerated in
``itertools.permutations`` order, which front-loads bags beginning ``IJ``, and
the first covered one is well past 60. 300 covers 30 orderings per pattern and
exercises every stage.

The sweep is long and memory-hungry (``cached_legal_locks`` retains whole
boards), so run it backgrounded -- and detached, not merely in the shell's
background, since a harness that kills its own child processes will kill this
one an hour in. The lock cache is dropped every few hundred orderings.

``--bag1-limit`` truncates BOTH stages, and writes to ``*.smoke.json`` beside
the committed files rather than over them. Both halves matter. Truncating only
stage 1 would leave the documented smoke run sweeping all 5040 bag-2 orderings
twice -- over an hour, not minutes -- and writing to the canonical paths would
replace a committed 17.9 MB library with a truncation, quietly, at exactly the
moment someone reaches for a quick check after a long run died.

Two libraries come out of this, both committed:

* ``pco_setup_routes.json`` -- six locks that build a PCO residue, keyed by the
  observation at the empty board. Generated for both the standard and the
  mirrored residue; an ordering realising both gets two entries under one key
  and the runtime commits whichever resolves first.

  Stage 1 searches for the residue *shape* -- the twenty-four cells -- and not
  for one assignment of letters to them. ``pattern_tilings`` enumerates every
  way six named pieces can tile that shape and the DFS will take any of them.
  The PCO residue turns out to be nearly rigid: **two** tilings each, the
  second differing from the first only in how J/L/O fill the three-wide
  rectangle. That is still worth roughly a doubling of stage-1 coverage,
  because the two arrangements need the three pieces in different orders and a
  bag deals them in one order.
* ``pco_completion_routes.json`` -- four locks that perfect-clear a residue,
  keyed by the observation at the residue. The two patterns' residues are
  reached with the same hold and the same queue, so their routes collide on
  every key; the runtime tells them apart by replaying to empty
  (``_commit_library_route(..., require_all_clear=True)``).

Both libraries are built for the hold-enabled configuration, and under
``RecoveryConfig.allow_hold=False`` neither can complete. Counted on the
committed artefacts, every one of the 3780 setup routes uses hold on at
least one target -- that is enforced by ``require_hold`` at the DFS base case,
because a setup route that never picks the I up leaves a residue no completion
is keyed to. What ``allow_hold=False`` actually does:

* Every setup route dies at its first hold-using target. 1786 carry it at
  index 0, so they never emit and never charge ``route_commit``; the remaining
  1994 place one to five pieces and then charge ``route_bail``.
* Stage 2 is dead outright, the 678 hold-free completions included: every
  completion route is keyed ``(hold='I', next_queue_bag_index=1)``, and a run
  that never holds cannot present that observation.

So the failure mode to expect under ``allow_hold=False`` is not silence. It is
partial stage-1 execution that can never complete, plus bails. It was worse
before the ``require_hold`` fix: 41 setup routes used no hold at all, ran end
to end, and stranded their own residue even with hold ENABLED. See
``NoStrandedSetupRouteTest``.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

from ttr.agent.blitz.opener_routes import (
    OPENER_COMPLETION_ROUTE_PATH,
    OPENER_ROUTE_COVERAGE_PATH,
    OPENER_SETUP_ROUTE_PATH,
)
from ttr.agent.blitz.patterns import (
    MIRRORED_PCO_HOLD_I,
    STANDARD_PCO_HOLD_I,
    Cells,
    Pattern,
    PcRoute,
    PcTarget,
    _route_observation,
    save_pc_routes_json,
)
from ttr.agent.blitz.route_exec import (
    RouteValidationError,
    replay_route,
    target_from_lock,
    validate_routes,
)
from ttr.agent.blitz.rust_core import (
    _bottom_region_mask,
    _replay_rust_locks,
    solve_rust_pc_boundary,
)
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import cached_legal_locks, clear_legal_locks_cache
from ttr.board import BOARD_COLS, BOARD_ROWS, CELLS, Board
from ttr.cli import _board_from_blitz_rust_boundary

# Bag 2, appended so the setup board has pieces to spawn past bag 1. Only the
# first five queue entries are player-visible and a bag-1 ordering supplies six
# of them, so this constant never reaches a setup route's start observation.
# Every call that cares about bag 2 -- everything downstream of the residue --
# passes its own ordering instead.
_BAG2_FILLER = "IJLOSTZ"

_PIECES = "IJLOSTZ"
# The piece both PCO cell assignments withhold, and therefore the piece a
# stage-1 residue must be holding for any completion route to key to it: every
# one of the 8604 completions carries ``(hold='I', next_queue_bag_index=1)``.
_HELD_PIECE = "I"
# Every bag is a permutation of the seven pieces, so both stages enumerate the
# same 5040 orderings -- bag 1 as the input to the setup search, bag 2 as the
# key space of the completion library.
_BAG_ORDERINGS: tuple[str, ...] = tuple(
    "".join(order) for order in itertools.permutations(_PIECES)
)

# The residue is four rows deep and the completion clears all four.
_REGION_LINES = 4
# Sixteen free cells is four tetrominoes exactly, so the completion is always
# four locks: never fewer (cells would be left) and never more (there is
# nowhere to put a fifth).
_COMPLETION_LOCKS = 4
# Four locks consume at most four queue pieces -- the hold buffer is already
# full of the I, so a swap never spawns and the queue advances only on a lock.
# Everything past the fourth piece of bag 2 is therefore irrelevant to the
# solve, which is what collapses 5040 orderings into 840 solves.
_COMPLETION_PREFIX = 4

# Mirroring the board across its vertical axis swaps the chiral pieces. Used to
# predict the mirrored pattern's bag-1 coverage from the standard pattern's, as
# an independent check on the second sweep.
_PIECE_MIRROR = {"I": "I", "O": "O", "T": "T", "S": "Z", "Z": "S", "J": "L", "L": "J"}

# cached_legal_locks retains a LegalLock list -- and a whole Board per lock --
# for every state it is asked about, and the soft-drop sweep asks about tens of
# thousands. Left alone it passes 2GB and the run dies. The cache buys nothing
# across orderings anyway: the queue is part of its key.
_CACHE_CLEAR_INTERVAL = 200

# Re-exported from the package rather than restated here: the play path has to
# find these files without importing a build script, so the package owns them
# and this generator borrows. Two literals would be two places to edit and only
# the sweep would notice the drift -- three hours later, at the write.
SETUP_PATH = OPENER_SETUP_ROUTE_PATH
COMPLETION_PATH = OPENER_COMPLETION_ROUTE_PATH
COVERAGE_PATH = OPENER_ROUTE_COVERAGE_PATH
# A truncated run is not the library. It goes here instead, so the committed
# files survive it and the two can be diffed rather than confused.
_SMOKE_SUFFIX = ".smoke.json"


def added_cells(
    before: list[list[str]],
    after: list[list[str]],
) -> frozenset[tuple[int, int]]:
    """Cells occupied in ``after`` but not in ``before``."""
    return frozenset(
        (row, col)
        for row in range(BOARD_ROWS)
        for col in range(BOARD_COLS)
        if after[row][col] and not before[row][col]
    )


def pattern_cells(pattern: Pattern) -> Cells:
    """The residue shape ``pattern`` fills -- its cells, with the letters gone.

    A ``Pattern`` is a piece->cells assignment, but the thing stage 2 solves
    against is only the union: ``residue_mask`` reads occupied cells and does
    not care which letter filled one. So two patterns with the same union are
    interchangeable as far as the completion library is concerned, which is
    what makes retiling free of a stage-2 regeneration.
    """
    return frozenset().union(*pattern.values())


def piece_placements(piece: str, cells: Cells) -> tuple[Cells, ...]:
    """Every distinct cell set ``piece`` can occupy wholly inside ``cells``.

    Enumerated from ``ttr.board.CELLS`` -- the same offset table the board
    itself locks pieces with -- over all four rotations and every anchor that
    keeps the piece inside the region. Rotations that coincide (``O`` has four,
    ``I``/``S``/``Z`` two) collapse, because the result is a set of cell sets
    and nothing downstream can tell two identical landings apart.

    This is a *shape* enumeration and says nothing about reachability: a
    placement listed here may be impossible to actually drop into. Deciding
    that is ``build_setup_route``'s DFS, which only ever proposes real legal
    locks and uses these sets as a filter.
    """
    if not cells:
        return ()
    rows = [row for row, _ in cells]
    cols = [col for _, col in cells]
    found: set[Cells] = set()
    for offsets in CELLS[piece].values():
        for anchor_row in range(min(rows) - 3, max(rows) + 4):
            for anchor_col in range(min(cols) - 3, max(cols) + 4):
                placement = frozenset(
                    (anchor_row + drow, anchor_col + dcol) for drow, dcol in offsets
                )
                if placement <= cells:
                    found.add(placement)
    return tuple(sorted(found, key=sorted))


def _tiling_sort_key(tiling: Pattern) -> list[tuple[str, list[tuple[int, int]]]]:
    return sorted((piece, sorted(cells)) for piece, cells in tiling.items())


def enumerate_tilings(cells: Cells, pieces: Iterable[str]) -> tuple[Pattern, ...]:
    """Every way to tile ``cells`` with exactly one of each piece in ``pieces``.

    Exact cover, driven from the lowest uncovered cell: whichever piece covers
    it must do so, so the branching is over the placements containing that one
    cell rather than over all placements, and the walk cannot produce the same
    tiling twice. The region is 24 cells and this returns in milliseconds --
    it is called once per pattern and cached.

    Returned in a deterministic order (sorted by the assignment itself) so a
    regenerated library does not reshuffle merely because a set iterated
    differently.
    """
    pieces = tuple(pieces)
    # A fast path, not a guard: the walk below returns nothing for a region
    # whose size is not four cells per piece. It is here because
    # ``build_setup_route`` calls this on every pattern it is handed and a
    # wrong-sized one should cost a comparison, not a placement enumeration.
    if len(cells) != 4 * len(pieces):
        return ()
    placements = {piece: piece_placements(piece, cells) for piece in pieces}
    results: list[Pattern] = []
    assignment: dict[str, Cells] = {}

    def walk(uncovered: Cells, unplaced: frozenset[str]) -> None:
        if not uncovered:
            if not unplaced:
                results.append(dict(assignment))
            return
        if not unplaced:
            return
        target = min(uncovered)
        for piece in sorted(unplaced):
            for placement in placements[piece]:
                if target not in placement or not placement <= uncovered:
                    continue
                assignment[piece] = placement
                walk(uncovered - placement, unplaced - {piece})
                del assignment[piece]

    walk(cells, frozenset(pieces))
    results.sort(key=_tiling_sort_key)
    return tuple(results)


@functools.lru_cache(maxsize=None)
def _tilings_for(items: tuple[tuple[str, Cells], ...]) -> tuple[Pattern, ...]:
    pattern = dict(items)
    tilings = enumerate_tilings(pattern_cells(pattern), pattern)
    # The pattern it was asked about goes first, so an ordering that realised
    # the rigid assignment still realises it and the route emitted for that
    # ordering is the one the previous library carried. Retiling then only ever
    # ADDS orderings; it cannot silently rewrite the ones already covered.
    ordered = [tiling for tiling in tilings if tiling == pattern]
    ordered += [tiling for tiling in tilings if tiling != pattern]
    return tuple(ordered)


def pattern_tilings(pattern: Pattern) -> tuple[Pattern, ...]:
    """``pattern`` first, then every other tiling of the same residue shape.

    The point of the whole exercise: a bag-1 ordering that cannot reach *this*
    assignment of letters to cells may still be able to reach the same 24 cells
    with the letters arranged differently, and stage 2 cannot tell the
    difference because it solves against the mask.

    ``pattern`` itself is always in the result -- it is a tiling of its own
    union by construction -- and always first.
    """
    key = tuple(sorted((piece, cells) for piece, cells in pattern.items()))
    return _tilings_for(key)


def build_setup_route(
    bag_order: str,
    *,
    pattern: Pattern = STANDARD_PCO_HOLD_I,
    name: str = "pco-setup",
    require_hold: str | None = _HELD_PIECE,
    tilings: Sequence[Pattern] | None = None,
) -> PcRoute | None:
    """Realise ``pattern``'s residue *shape* from a bag-1 ordering.

    Not ``pattern`` itself: any tiling of the same 24 cells by the same six
    pieces will do, because stage 2 solves against the residue mask and the
    mask cannot see which letter filled a cell. ``tilings`` defaults to
    ``pattern_tilings(pattern)`` -- the rigid assignment first, then its
    siblings -- and passing ``(pattern,)`` restores the old rigid search.

    At each step only two pieces are placeable -- the current one and the held
    one -- so this is a DFS with branching factor two, not a search over
    placements. Returns None when the ordering cannot realise the shape.

    ``require_hold`` is the piece the residue must be holding, and it is a
    *search constraint*, not a post-filter: a solution that leaves the wrong
    piece in hold is rejected at the base case and the DFS keeps looking. It
    defaults to the piece both PCO assignments withhold, because a residue that
    is not holding it keys as ``(current='I', hold=None,
    next_queue_bag_index=0)`` -- an observation no completion route carries, so
    the route runs its six locks and then converts at stage 2 with probability
    zero. Pass None for a pattern that has no held piece (the DFS then accepts
    the first realisation it finds, whatever hold it leaves), which is the only
    reason this is a parameter rather than a constant: ``_TUCK_PATTERN`` in the
    tests places the I itself and holds a J.
    """
    candidates = pattern_tilings(pattern) if tilings is None else tuple(tilings)
    if not candidates:
        return None
    # Board.__init__ spawns the first piece itself; do not advance the queue.
    board = Board(list(bag_order) + list(_BAG2_FILLER))
    # Key the route with the same function the executor uses at runtime, so a
    # library lookup cannot miss on a subtly different observation.
    observation = _route_observation(board)

    def walk(
        state: Board,
        remaining: frozenset[str],
        live: tuple[Pattern, ...],
    ) -> tuple[PcTarget, ...] | None:
        if not remaining:
            # Every pattern cell is filled -- but a realisation that consumed
            # the queue's first six pieces in arrival order never picked the
            # held piece up, and the residue it leaves is keyed to nothing in
            # the completion library. Refusing it here rather than after the
            # DFS returns is what makes the fix free: ``walk`` backtracks and
            # finds the hold-using realisation instead, which every one of
            # these orderings turns out to have.
            if require_hold is not None and _route_observation(state).hold != require_hold:
                return None
            return ()
        # Soft drops are enumerated because ``patterns._target_locks`` -- the
        # resolver this route is replayed through -- enumerates them too.
        # Searching the smaller hard-drop-only universe would drop routes the
        # runtime could in fact execute.
        # Locks that fit the FIRST live tiling are tried before locks that
        # only fit a later one, and within a tiling the enumeration order is
        # untouched. That ordering is what makes retiling purely additive: the
        # first tiling is the caller's own assignment, so an ordering the rigid
        # search solved is walked down an all-canonical path and the DFS
        # returns the route the rigid generator returned. Preferring per lock
        # instead of per tiling -- which is what an unsorted loop does --
        # rewrote 238 of the 2128 committed routes with equivalent
        # realisations, because a tiling-two landing happened to be enumerated
        # ahead of the canonical one. Equivalent is not the same as unchanged,
        # and a library diff that says "1652 added" is reviewable where one
        # that also says "238 rewritten" is not.
        ranked: list[tuple[int, int, object, tuple[Pattern, ...]]] = []
        for order, lock in enumerate(
            cached_legal_locks(state, allow_hold=True, include_soft_drop=True)
        ):
            if lock.piece not in remaining:
                continue
            if lock.lines_cleared:
                continue
            # Accept the landing if ANY tiling still in play puts this
            # piece on exactly these cells, then narrow to those tilings.
            #
            # The narrowing is *pruning*, not correctness. Six locks that each
            # match some tiling are six disjoint four-cell subsets of a
            # twenty-four-cell shape -- disjoint because a piece cannot lock
            # onto occupied cells and no target clears a line -- so they are an
            # exact cover, which is to say a tiling, whether or not the search
            # tracked which one. What narrowing buys is cutting the branch
            # early instead of discovering at depth six that no single tiling
            # contains all of it. Removing it leaves every test passing and the
            # sweep slower; do not read it as a safety check.
            cells = added_cells(state.grid, lock.new_grid)
            narrowed = tuple(
                tiling for tiling in live if tiling[lock.piece] == cells
            )
            if not narrowed:
                continue
            ranked.append((live.index(narrowed[0]), order, lock, narrowed))
        # Stable on the enumeration order within a tiling, so the rigid
        # generator's choice among equally canonical landings is preserved too.
        ranked.sort(key=lambda item: item[:2])
        for _rank, _order, lock, narrowed in ranked:
            tail = walk(lock.board, remaining - {lock.piece}, narrowed)
            if tail is not None:
                return (target_from_lock(lock),) + tail
        return None

    targets = walk(board, frozenset(candidates[0]), candidates)
    if targets is None:
        return None
    route = PcRoute(
        name=f"{name}-{bag_order}",
        targets=targets,
        start_observation=observation,
    )
    # A route with no start observation is filed under PcTransitionLibrary's
    # ``_unkeyed`` bucket and returned for every lookup, so it would be
    # committed against bags it was never built for. Checked on the emitted
    # route rather than on the call that produced it -- checking the call would
    # be a tautology, and checking it after the DFS would skip every miss.
    # Raised, not asserted: ``python -O`` strips assert, and this invariant has
    # to hold in every run that writes a library, not only in debug ones.
    if route.start_observation is None:
        raise RouteValidationError(f"unkeyed setup route for {bag_order!r}")
    return route


def residue_board(
    bag_order: str,
    *,
    pattern: Pattern = STANDARD_PCO_HOLD_I,
    bag2: str = _BAG2_FILLER,
) -> Board:
    """The board left after the stage-1 setup route for ``bag_order`` executes.

    Raises rather than returning None for an ordering the pattern cannot
    realise: a caller that read a miss as a residue would solve completions
    against an empty board and emit routes keyed to one.
    """
    route = build_setup_route(bag_order, pattern=pattern)
    if route is None:
        raise RouteValidationError(f"{bag_order} cannot realise the pattern")
    board = Board(list(bag_order) + list(bag2))
    result = replay_route(board, route)
    if result is None:
        raise RouteValidationError(f"setup route {route.name!r} does not replay")
    return result


def residue_mask(board: Board) -> int:
    """Bitmask of the residue's occupied cells, in the Rust solver's layout.

    ``_bottom_region_mask`` is the same function the live boundary solve uses,
    so the offline mask cannot drift from the online one. It returns None when
    anything sits above the region -- for a residue that means the setup route
    did not do what the pattern says, which is a generator bug.
    """
    mask = _bottom_region_mask(board, _REGION_LINES)
    if mask is None:
        raise RouteValidationError("residue is not confined to the bottom four rows")
    return mask


def completion_start_board(
    residue: Board,
    bag2: str,
    *,
    mask: int | None = None,
) -> Board:
    """``residue``'s grid, with ``bag2`` in the queue and the I still held.

    Replaying the six-lock setup once per bag-2 ordering would cost hours for
    nothing: the ordering cannot change the grid, only what is queued behind
    it. This rebuilds the same board directly from the mask, and
    ``CompletionStartBoardTest`` pins the two constructions together.

    ``mask`` lets a caller that already has the residue's mask pass it in.
    Recomputing it here costs a scan of the whole board -- ``_bottom_region_mask``
    checks every row above the region as well -- and this runs 5040 times per
    pattern against a residue that never changes.
    """
    return _board_from_blitz_rust_boundary(
        bag2[0],
        "I",
        bag2[1:6],
        _route_observation(residue).next_queue_bag_index,
        initial_mask=residue_mask(residue) if mask is None else mask,
        mask_lines=_REGION_LINES,
    )


def _completion_targets(
    start: Board,
    mask: int,
    prefix: str,
) -> tuple[tuple[PcTarget, ...] | None, bool]:
    """Solve one bag-2 prefix against the residue; return ``(targets, bridged)``.

    ``bridged`` is False only when the Rust solver found a plan that no legal
    lock on the Python board matches. That is the coordinate-bridge failure the
    whole design is afraid of, so it is counted and reported rather than folded
    into the coverage gap it would otherwise look like.
    """
    result = solve_rust_pc_boundary(
        current=prefix[0],
        hold="I",
        preview=prefix[1:],
        bag_index=_route_observation(start).next_queue_bag_index,
        initial_mask=mask,
        max_locks=_COMPLETION_LOCKS,
        max_lines=_REGION_LINES,
        candidate_limit=64,
        max_states=200_000,
        signatures="any",
        # The runtime resolves targets through ``patterns._target_locks``,
        # which enumerates soft drops. Solving in the hard-drop-only universe
        # would throw away half the completions: 365/840 prefixes solve there
        # against 717/840 here.
        include_soft_drop=True,
    )
    if not result.plans:
        return None, True
    for plan in result.plans:
        bridged = _replay_rust_locks(
            start,
            plan.locks,
            allow_hold=True,
            handling=DEFAULT_HANDLING,
            include_soft_drop=True,
        )
        if bridged is not None:
            _final, locks = bridged
            return tuple(target_from_lock(lock) for lock in locks), True
    return None, False


def _validated(route: PcRoute, start: Board) -> PcRoute:
    """``route``, having proved by replay that it empties ``start``.

    Route by route rather than in one pass at the end: a single pass would
    have to hold every start board and would refill the lock cache with no
    chance to drop it, and this runs 5040 times per pattern. ``validate_routes``
    raises rather than filters, which is the point -- a route that does not
    clear means the Rust plan and the Python board disagree about coordinates
    or orientation, and that is a generator bug, not a coverage miss.
    """
    return validate_routes(lambda _route: start, (route,))[0]


def build_completion_routes(
    residue: Board,
    orderings: Sequence[str],
    *,
    name: str = "pco-completion",
) -> tuple[tuple[PcRoute, ...], dict]:
    """Solve the PC completion for each bag-2 ordering against one residue.

    Keyed on the whole ordering, not on the four pieces the solve needs: the
    runtime looks this library up with ``_route_observation``, whose preview is
    five pieces deep, and a route keyed on fewer is filed under a key no board
    ever produces. The solve is still per prefix -- the six orderings sharing
    one share its locks -- so this is 840 solves and 5040 entries.
    """
    mask = residue_mask(residue)
    by_prefix: dict[str, tuple[PcTarget, ...] | None] = {}
    routes: list[PcRoute] = []
    bridge_failures = 0
    started = time.time()
    for index, bag2 in enumerate(orderings):
        if index % _CACHE_CLEAR_INTERVAL == _CACHE_CLEAR_INTERVAL - 1:
            clear_legal_locks_cache()
            print(
                f"  {name}: {index + 1}/{len(orderings)} keyed, "
                f"{len(routes)} solved, {time.time() - started:.0f}s",
                flush=True,
            )
        start = completion_start_board(residue, bag2, mask=mask)
        prefix = bag2[:_COMPLETION_PREFIX]
        if prefix not in by_prefix:
            targets, bridged = _completion_targets(start, mask, prefix)
            by_prefix[prefix] = targets
            bridge_failures += int(not bridged)
        targets = by_prefix[prefix]
        if targets is None:
            continue
        route = PcRoute(
            name=f"{name}-{bag2}",
            targets=targets,
            start_observation=_route_observation(start),
        )
        if route.start_observation is None:
            raise RouteValidationError(f"unkeyed completion route for {bag2!r}")
        routes.append(_validated(route, start))
    solved_prefixes = sum(1 for targets in by_prefix.values() if targets is not None)
    coverage = {
        "orderings_tested": len(orderings),
        "orderings_solved": len(routes),
        "orderings_rate": len(routes) / len(orderings) if orderings else 0.0,
        "prefixes_tested": len(by_prefix),
        "prefixes_solved": solved_prefixes,
        "prefixes_rate": solved_prefixes / len(by_prefix) if by_prefix else 0.0,
        "bridge_failures": bridge_failures,
    }
    return tuple(routes), coverage


def _sweep_setup_routes(
    pattern: Pattern,
    pattern_name: str,
    orderings: Sequence[str],
) -> tuple[tuple[PcRoute, ...], tuple[str, ...], tuple[str, ...], Board, dict]:
    """Build every setup route ``pattern`` admits over ``orderings``.

    Also proves the residue is unique: every covered ordering is replayed and
    its mask compared, so "one residue per pattern" is a measured fact here
    rather than an assumption the completion search rests on. That matters more
    since stage 1 started accepting any tiling of the shape -- the whole reason
    the completion library survives retiling untouched is that a mask cannot
    see which letter filled a cell, and this is where that is checked.

    Returns the routes, every covered ordering, the *keyable* subset of those
    orderings, the residue the completion search is solved against, and stats.
    Covered and keyable differ: a route whose DFS solution consumed the queue's
    first six pieces in arrival order never picks the I up, so it lands on the
    same cells but observes ``(current='I', hold=None, next_queue_bag_index=0)``
    while every completion route is keyed ``(hold='I', ..._bag_index=1)``. Such
    a route is emitted -- it is a real six-lock realisation of the pattern -- but
    it converts at stage 2 with probability zero, so it must not count towards
    the opener rate and must never be the ordering the residue is taken from.
    """
    tilings = pattern_tilings(pattern)
    routes: list[PcRoute] = []
    covered: list[str] = []
    keyable: list[str] = []
    residue: Board | None = None
    masks: set[int] = set()
    started = time.time()
    for index, bag_order in enumerate(orderings):
        route = build_setup_route(
            bag_order,
            pattern=pattern,
            name=f"pco-setup-{pattern_name}",
            tilings=tilings,
        )
        if route is not None:
            board = replay_route(Board(list(bag_order) + list(_BAG2_FILLER)), route)
            if board is None:
                raise RouteValidationError(f"setup route {route.name!r} does not replay")
            masks.add(residue_mask(board))
            observation = _route_observation(board)
            if observation.hold == "I" and observation.next_queue_bag_index == 1:
                keyable.append(bag_order)
                # The residue keys the ENTIRE stage-2 library -- 4302 routes per
                # pattern, all carrying whatever observation this one board
                # presents. Taken from a stranded route instead, every
                # completion would be keyed (hold=None, bag_index=0) and the
                # whole stage-2 library would be unreachable from any
                # hold-using setup route: a silently empty opener, generated
                # over two and a half hours. Filtered rather than asserted-on
                # after the fact, and raised below if nothing qualifies --
                # ``python -O`` strips assert, and this has to hold in every run
                # that writes a library, not only in debug ones.
                if residue is None:
                    residue = board
            routes.append(route)
            covered.append(bag_order)
        if index % _CACHE_CLEAR_INTERVAL == _CACHE_CLEAR_INTERVAL - 1:
            clear_legal_locks_cache()
            print(
                f"  {pattern_name}: {index + 1}/{len(orderings)} swept, "
                f"{len(covered)} covered, {time.time() - started:.0f}s",
                flush=True,
            )
    if not covered:
        raise RouteValidationError(f"no bag ordering realises the {pattern_name} pattern")
    if residue is None:
        raise RouteValidationError(
            f"every {pattern_name} setup route strands its own residue: no covered "
            "ordering observes (hold='I', next_queue_bag_index=1)"
        )
    if len(masks) != 1:
        # Cannot fire while every tiling ``build_setup_route`` accepts covers
        # the same cells -- which is what ``pattern_tilings`` returns and what
        # ``TilingEnumerationTest.test_every_tiling_fills_exactly_the_same_cells``
        # pins. Retiling changes which letter sits in a cell and never which
        # cells are filled, so the residue is still one board per pattern.
        # Kept because the completion search is built on that fact -- 840
        # solves per pattern instead of 840 per covered ordering -- and because
        # the number this reports is the evidence for it, not an assumption
        # about it.
        raise RouteValidationError(
            f"{pattern_name} pattern produced {len(masks)} distinct residues"
        )
    stats = {
        "orderings_tested": len(orderings),
        "orderings_solved": len(covered),
        "rate": len(covered) / len(orderings) if orderings else 0.0,
        # Covered but not keyable: emitted, executable, and worth zero at stage
        # 2. The difference is the whole gap between the rate this file used to
        # report and the rate the library delivers.
        "orderings_keyable": len(keyable),
        "orderings_stranded": len(covered) - len(keyable),
        "distinct_residues": len(masks),
        "residue_mask": masks.pop(),
        # How many arrangements of the six pieces the DFS was allowed to aim
        # at. 1 is the pre-retiling generator; the PCO residues admit 2.
        "tilings": len(tilings),
        "seconds": round(time.time() - started, 1),
    }
    return tuple(routes), tuple(covered), tuple(keyable), residue, stats


def _mirror_ordering(bag_order: str) -> str:
    return "".join(_PIECE_MIRROR[piece] for piece in bag_order)


def _sweep_orderings(bag1_limit: int | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The bag-1 and bag-2 ordering sets one run sweeps.

    Both truncate together. Stage 2's cost is the size of the bag-2 key space,
    not of the bag-1 sweep, so a limit applied to stage 1 alone still solves and
    validates all 5040 bag-2 orderings against both residues -- around an hour,
    for something documented as a two-minute smoke run.
    """
    if bag1_limit is None:
        return _BAG_ORDERINGS, _BAG_ORDERINGS
    return _BAG_ORDERINGS[:bag1_limit], _BAG_ORDERINGS[:bag1_limit]


def _output_paths(bag1_limit: int | None) -> tuple[Path, Path, Path]:
    """Where this run may write. A truncated run never gets the canonical paths.

    Refusing rather than trusting the ``truncated`` flag in the coverage JSON:
    that flag lands in a third file, so a truncated setup library sitting at the
    committed path is indistinguishable from the real one by inspection, and the
    run that produces it is the one someone reaches for after a long sweep dies.
    """
    paths = (SETUP_PATH, COMPLETION_PATH, COVERAGE_PATH)
    if bag1_limit is None:
        return paths
    return tuple(path.with_name(path.stem + _SMOKE_SUFFIX) for path in paths)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bag1-limit",
        type=int,
        default=None,
        help=(
            "truncate BOTH sweeps for a smoke run. ANY value of this flag sends "
            "output to *.smoke.json and leaves the committed libraries alone -- "
            "including --bag1-limit 5040, which truncates nothing. Passing the "
            "flag at all is what redirects the output, not whether it shrinks "
            "the sweep."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    bag1_orderings, bag2_orderings = _sweep_orderings(args.bag1_limit)

    setup_routes: list[PcRoute] = []
    completion_routes: list[PcRoute] = []
    stage1: dict[str, dict] = {}
    stage2: dict[str, dict] = {}
    covered_by: dict[str, tuple[str, ...]] = {}
    keyable_by: dict[str, tuple[str, ...]] = {}
    started = time.time()

    for pattern_name, pattern in (
        ("standard", STANDARD_PCO_HOLD_I),
        ("mirrored", MIRRORED_PCO_HOLD_I),
    ):
        print(f"stage 1 [{pattern_name}]: {len(bag1_orderings)} bag-1 orderings", flush=True)
        routes, covered, keyable, residue, stats = _sweep_setup_routes(
            pattern, pattern_name, bag1_orderings
        )
        setup_routes.extend(routes)
        covered_by[pattern_name] = covered
        keyable_by[pattern_name] = keyable
        stage1[pattern_name] = stats
        print(f"stage 1 [{pattern_name}]: {stats}", flush=True)

        print(f"stage 2 [{pattern_name}]: {len(bag2_orderings)} bag-2 orderings", flush=True)
        pattern_completions, completion_stats = build_completion_routes(
            residue, bag2_orderings, name=f"pco-completion-{pattern_name}"
        )
        completion_routes.extend(pattern_completions)
        stage2[pattern_name] = completion_stats
        print(f"stage 2 [{pattern_name}]: {completion_stats}", flush=True)
        clear_legal_locks_cache()

    standard = frozenset(covered_by["standard"])
    mirrored = frozenset(covered_by["mirrored"])
    standard_keyable = frozenset(keyable_by["standard"])
    mirrored_keyable = frozenset(keyable_by["mirrored"])
    combined = standard | mirrored
    # What the runtime can actually convert. Setup routes are emitted standard
    # first, so an ordering both patterns cover commits the STANDARD route --
    # which is why this is `mirrored_keyable - standard` and not
    # `mirrored_keyable - standard_keyable`: a stranded standard route is
    # committed ahead of a keyable mirrored one and the ordering still converts
    # at zero.
    converts = standard_keyable | (mirrored_keyable - standard)
    stage1["combined"] = {
        "orderings_tested": len(bag1_orderings),
        "orderings_solved": len(combined),
        "rate": len(combined) / len(bag1_orderings) if bag1_orderings else 0.0,
        "orderings_keyable": len(converts),
        "keyable_rate": len(converts) / len(bag1_orderings) if bag1_orderings else 0.0,
        "standard_only": len(standard - mirrored),
        "mirrored_only": len(mirrored - standard),
        "both": len(standard & mirrored),
        # The mirrored assignment is the standard one reflected, so an ordering
        # it covers must be the piece-swapped image of one the standard covers.
        # An independent check on the second sweep: the two are computed by
        # completely different means and must agree.
        "mirrored_is_piece_swap_of_standard": mirrored
        == frozenset(_mirror_ordering(order) for order in standard),
    }

    # What the runtime actually achieves. Setup routes are emitted standard
    # first, so an ordering both patterns cover commits the standard one; only
    # the mirrored-only orderings ever reach the mirrored completion rate.
    # Choosing the setup route happens before bag 2 is visible, so covering an
    # ordering twice buys nothing at stage 2 -- it is a redundancy, not a hedge.
    #
    # Keyable, not merely covered. A stranded setup route commits, places all
    # six pieces and then converts at zero because no completion is keyed to the
    # observation it leaves, so counting it at stage 2's rate overstates the
    # opener. That is exactly what the 0.32787981859410426 written into the
    # committed coverage file was: 1936 covered orderings at 4302/5040, where
    # the library delivers 1895 keyable ones at 4302/5040 = 0.3209360827664399.
    denominator = len(bag1_orderings) or 1
    product = (
        len(standard_keyable) * stage2["standard"]["orderings_rate"]
        + len(mirrored_keyable - standard) * stage2["mirrored"]["orderings_rate"]
    ) / denominator
    coverage = {
        "schema": "ttr.blitz.pco_route_coverage.v1",
        "bag1_limit": args.bag1_limit,
        "truncated": args.bag1_limit is not None,
        "include_soft_drop": True,
        # Stage 1 aims at the residue shape, not at one letter assignment.
        # A value of 1 here would mean the rigid generator produced this file.
        "tilings": {
            "standard": len(pattern_tilings(STANDARD_PCO_HOLD_I)),
            "mirrored": len(pattern_tilings(MIRRORED_PCO_HOLD_I)),
        },
        "stage1": stage1,
        "stage2": stage2,
        "opener_pc_rate": product,
        "setup_routes": len(setup_routes),
        # Setup routes that never pick the I up, so the residue they leave is
        # keyed to nothing in the completion library. They are counted in
        # setup_routes and excluded from opener_pc_rate; a nonzero value here is
        # what makes those two disagree.
        "stage1_stranded_routes": len(setup_routes)
        - sum(len(orders) for orders in keyable_by.values()),
        "completion_routes": len(completion_routes),
        "seconds": round(time.time() - started, 1),
    }

    setup_path, completion_path, coverage_path = _output_paths(args.bag1_limit)
    setup_path.parent.mkdir(parents=True, exist_ok=True)
    save_pc_routes_json(tuple(setup_routes), setup_path)
    save_pc_routes_json(tuple(completion_routes), completion_path)
    coverage_path.write_text(
        json.dumps(coverage, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(coverage, indent=2))
    if args.bag1_limit is not None:
        print(
            f"TRUNCATED RUN -- wrote {setup_path}, {completion_path}, "
            f"{coverage_path}. The committed libraries are untouched.",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
