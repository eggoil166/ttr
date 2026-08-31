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
  observation at the empty board. Generated for each (shape, withheld piece)
  combination in ``_COMBINATIONS``; an ordering several of them realise gets
  several entries under one key and **the runtime commits whichever resolves
  first, which is whichever was emitted first**. That is why ``_COMBINATIONS``
  is in descending stage-2 value order and why reordering it is a behaviour
  change, not a cosmetic one -- see the comment on it.

  Stage 1 searches for the residue *shape* -- the twenty-four cells -- and not
  for one assignment of letters to them. ``pattern_tilings`` enumerates every
  way six named pieces can tile that shape and the DFS will take any of them.
  The PCO residue turns out to be nearly rigid: **two** tilings each, the
  second differing from the first only in how J/L/O fill the three-wide
  rectangle. That is still worth roughly a doubling of stage-1 coverage,
  because the two arrangements need the three pieces in different orders and a
  bag deals them in one order.
* ``pco_completion_routes.json`` -- four locks that perfect-clear a residue,
  keyed by the observation at the residue. Two combinations on the same
  withheld piece are reached with the same hold and the same queue, so their
  routes collide on every key; the runtime tells them apart by replaying to
  empty (``_commit_library_route(..., require_all_clear=True)``). Combinations
  on DIFFERENT withheld pieces mostly key apart, because the observation
  carries the hold -- but not always, since ``transition_key`` sorts
  ``(current, hold)`` and a hold-I residue whose current is the Z keys with a
  hold-Z residue whose current is the I. The all-clear filter covers that too.

Both libraries are built for the hold-enabled configuration, and under
``RecoveryConfig.allow_hold=False`` neither can complete. Counted on the
committed artefacts, every one of the 7560 setup routes uses hold on at
least one target -- that is enforced by ``require_hold`` at the DFS base case,
because a setup route that never picks its withheld piece up leaves a residue
no completion is keyed to. What ``allow_hold=False`` actually does:

* Every setup route dies at its first hold-using target. 3516 carry it at
  index 0, so they never emit and never charge ``route_commit``; the remaining
  4044 place one to five pieces and then charge ``route_bail``.
* Stage 2 is dead outright, the 1788 hold-free completions included: every
  completion route is keyed ``(hold=<its combination's withheld piece>,
  next_queue_bag_index=1)``, and a run that never holds cannot present any of
  those observations.

So the failure mode to expect under ``allow_hold=False`` is not silence. It is
partial stage-1 execution that can never complete, plus bails. It was worse
before the ``require_hold`` fix: 41 setup routes used no hold at all, ran end
to end, and stranded their own residue even with hold ENABLED. See
``NoStrandedSetupRouteTest``.
"""

from __future__ import annotations

import argparse
from collections import Counter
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
    _mirror,
    _route_observation,
    load_pc_routes_json,
    route_board_mask,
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
# The piece both PCO cell assignments withhold by default, and the piece the
# original two-combination library keyed every completion to.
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

# The (shape, withheld piece) combinations one run sweeps, IN DESCENDING
# STAGE-2 VALUE ORDER. That order is not cosmetic and it is not a sort applied
# to the output: it is the order the routes are appended to the library, which
# is the order ``PcTransitionLibrary`` indexes them in, which is the order
# ``recovery._commit_library_route`` walks its candidates in -- and it commits
# the FIRST one that resolves.
#
# Every combination shares one stage-1 key. The empty board observes
# ``(current=bag1[0], hold=None, preview=bag1[1:6], bag_index=1)`` whatever the
# route intends to withhold, so a bag covered by three combinations offers
# three candidates under one key and the runtime takes whichever is earliest.
# The choice is made before bag 2 is visible, so it cannot be made on the
# board; it has to be made here, at generation time, by emitting the
# combination with the best stage-2 rate first.
#
# Measured stage-2 rates over the whole 840-prefix key space, which is where
# the order comes from:
#
#     withhold T    744/840 = 88.571%   (the 4x6 block; a BALANCED residue)
#     withhold I    717/840 = 85.357%
#     withhold Z/S  577/840 = 68.690%
#     withhold O    388/840 = 46.190%
#
# Get this order wrong and the runtime commits a 46.2% route where an 88.6%
# one was available, and NOTHING IN THE FUNNEL SAYS SO -- both routes commit,
# both run six locks, both leave a residue some completion is keyed to, and
# only the stage-2 conversion differs. ``ValueOrderedLibraryTest`` pins it
# against the runtime, including a positive control that feeds the identical
# routes in reverse and watches the runtime take the cheaper one.
#
# The spread widened when the O pair was added: the gap between the best and
# worst combination a contested bag can offer went from 16.7 points (85.357
# against 68.690) to 39.2 (85.357 against 46.190).
_COMBINATIONS: tuple[tuple[str, str], ...] = (
    ("block", "T"),
    # ("blockMirror", "T") is NOT here, and its absence is measured rather than
    # assumed. The 4x6 block is a rectangle, so its mirror is the same shape
    # translated, and the set of bag-1 orderings that can build it came out
    # IDENTICAL -- 1160 orderings, closed under the piece swap. The mirror
    # therefore never wins a stage-1 key (the block is ahead of it and covers
    # exactly the same bags) and contributed 1160 setup plus 4464 completion
    # routes that the runtime could never commit. The PCO mirrors are not like
    # this: standard and mirrored are attributed 1646 and 258 separately.
    ("standard", "I"),
    ("mirrored", "I"),
    ("standardZ", "Z"),
    ("mirroredS", "S"),
    ("standardO", "O"),
    ("mirroredO", "O"),
)

# Mirroring the board across its vertical axis swaps the chiral pieces. Used to
# predict the mirrored pattern's bag-1 coverage from the standard pattern's, as
# an independent check on the second sweep.
_PIECE_MIRROR = {"I": "I", "O": "O", "T": "T", "S": "Z", "Z": "S", "J": "L", "L": "J"}

# A 4x6 solid block against the left wall, and its reflection. Unlike the PCO
# residue this shape is checkerboard BALANCED, and that one fact inverts which
# pieces it can withhold.
#
# A setup route never clears a line, so its six placements are six real
# tetrominoes tiling the residue's 24 cells, and only the T is
# checkerboard-unbalanced. An unbalanced residue therefore needs an ODD number
# of Ts among the six -- one bag supplies one, so the T is always placed and can
# never be withheld, which is why _COMBINATIONS never had a T entry. A BALANCED
# residue needs an EVEN number, so it can withhold the T and cannot withhold
# anything else: dropping a non-T piece leaves a six-set with exactly one T.
#
# Measured, which is why it is here: stage 2 holding a T on this shape converts
# at 89.0% (178/200 sampled prefixes) against 85.36% for the PCO residue holding
# an I -- the best conversion measured on this branch -- while stage 1
# withholding a T reaches 22.4% of bag-1 orderings against the PCO
# combinations' 37.5% each. It is added, never substituted: replacing PCO with
# it would take the opener from 62% to about 34%.

# cached_legal_locks retains a LegalLock list -- and a whole Board per lock --
# for every state it is asked about, and the soft-drop sweep asks about tens of
# thousands. Left alone it passes 2GB and the run dies. The cache buys nothing
# across orderings anyway: the queue is part of its key.
# The piece a completion prefers to leave in the buffer when it has a choice.
# See _completion_targets: the landing hold decides the second PC's conversion
# by 24 points and was previously whatever the solver returned first.
_PREFERRED_LANDING_HOLD = "T"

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


def _combination_tilings(pattern: Pattern, held: str) -> tuple[Pattern, ...]:
    """Tilings of ``pattern``'s shape by the six pieces other than ``held``.

    ``pattern`` itself is returned first when it is one of them, so the
    hold-``I`` combinations keep the exact search order -- and therefore the
    exact routes -- the previously committed library carries.
    """
    tilings = enumerate_tilings(
        pattern_cells(pattern), [piece for piece in _PIECES if piece != held]
    )
    if pattern in tilings:
        return (pattern,) + tuple(t for t in tilings if t != pattern)
    return tilings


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
        # Empty, always: a setup route starts the game. Recorded rather than
        # left None so the route selects on the board as well as the queue --
        # None means "any board", which is right for a legacy route and wrong
        # for one this generator produced.
        start_mask=route_board_mask(board),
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
    held: str = _HELD_PIECE,
) -> Board:
    """The board left after the stage-1 setup route for ``bag_order`` executes.

    Raises rather than returning None for an ordering the pattern cannot
    realise: a caller that read a miss as a residue would solve completions
    against an empty board and emit routes keyed to one.
    """
    tilings = _combination_tilings(pattern, held)
    route = build_setup_route(
        bag_order, pattern=tilings[0] if tilings else pattern,
        tilings=tilings, require_hold=held,
    )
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
    held: str = _HELD_PIECE,
) -> Board:
    """``residue``'s grid, with ``bag2`` in the queue and ``held`` still held.

    ``held`` is the piece the stage-1 combination withheld. It is the only
    thing that differs between the residues of two combinations on the same
    shape: the mask is identical, because every tiling of a shape fills the
    same cells. It is also the whole reason a non-``I`` combination needs its
    own completion library -- the held piece is one of the four the completion
    gets to place, and only one of the six tile sets of the sixteen free cells
    works without an ``I``.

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
        held,
        bag2[1:6],
        _route_observation(residue).next_queue_bag_index,
        initial_mask=residue_mask(residue) if mask is None else mask,
        mask_lines=_REGION_LINES,
    )


def completion_leftover(held: str, prefix: str, locks) -> str | None:
    """The piece the completion does NOT place, which is the landing hold.

    Five pieces are available -- the withheld one and the four of the bag-2
    prefix -- and four are placed, so the fifth is what sits in the buffer when
    the board goes empty. Counted as a multiset, because the withheld letter
    can also appear in the prefix.
    """
    rest = list(
        (Counter(held + prefix) - Counter(lock.piece for lock in locks)).elements()
    )
    return rest[0] if len(rest) == 1 else None


def _completion_targets(
    start: Board,
    mask: int,
    prefix: str,
    held: str = _HELD_PIECE,
    prefer_hold: str | None = _PREFERRED_LANDING_HOLD,
) -> tuple[tuple[PcTarget, ...] | None, bool]:
    """Solve one bag-2 prefix against the residue; return ``(targets, bridged)``.

    ``bridged`` is False only when the Rust solver found a plan that no legal
    lock on the Python board matches. That is the coordinate-bridge failure the
    whole design is afraid of, so it is counted and reported rather than folded
    into the coverage gap it would otherwise look like.

    ``prefer_hold`` picks between plans that all clear. Which piece the
    completion leaves behind is the board's hold when the opener lands, and the
    second PC converts 39% against 15% on whether that piece -- plus the tail of
    bag 2 -- includes a ``T``. It was never chosen: it fell out of taking the
    solver's FIRST bridging plan, an arbitrary tiebreak on a 24-point lever.

    **Coverage cannot move.** The preference only reorders plans that already
    bridge, and falls back to the first when none leaves the wanted piece, so
    the set of solved prefixes -- and therefore ``opener_pc_rate`` -- is
    identical either way. ``PreferredLandingHoldTest`` pins that.

    It buys less than it looks like it should. A ``T`` is among the five
    available on 67.6% of prefixes, but a plan that LEAVES one exists on only
    7.4% (measured over 272 solved prefixes) against 1.8% for the first plan:
    the sixteen free cells of the PCO residue essentially always need the ``T``
    placed. That is a fact about this residue, not about the preference.
    """
    result = solve_rust_pc_boundary(
        current=prefix[0],
        hold=held,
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
    fallback = None
    for plan in result.plans:
        bridged = _replay_rust_locks(
            start,
            plan.locks,
            allow_hold=True,
            handling=DEFAULT_HANDLING,
            include_soft_drop=True,
        )
        if bridged is None:
            continue
        _final, locks = bridged
        targets = tuple(target_from_lock(lock) for lock in locks)
        if prefer_hold is None:
            return targets, True
        if completion_leftover(held, prefix, locks) == prefer_hold:
            return targets, True
        if fallback is None:
            fallback = targets
    if fallback is not None:
        return fallback, True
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
    held: str = _HELD_PIECE,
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
        start = completion_start_board(residue, bag2, mask=mask, held=held)
        prefix = bag2[:_COMPLETION_PREFIX]
        if prefix not in by_prefix:
            targets, bridged = _completion_targets(start, mask, prefix, held)
            by_prefix[prefix] = targets
            bridge_failures += int(not bridged)
        targets = by_prefix[prefix]
        if targets is None:
            continue
        route = PcRoute(
            name=f"{name}-{bag2}",
            targets=targets,
            start_observation=_route_observation(start),
            # The residue's own cells. This is what separates the two mirrors,
            # which share every field of the observation and differ only here.
            start_mask=mask,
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
        "held": held,
    }
    return tuple(routes), coverage


def _sweep_setup_routes(
    pattern: Pattern,
    pattern_name: str,
    orderings: Sequence[str],
    held: str = _HELD_PIECE,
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
    tilings = _combination_tilings(pattern, held)
    routes: list[PcRoute] = []
    covered: list[str] = []
    keyable: list[str] = []
    residue: Board | None = None
    masks: set[int] = set()
    started = time.time()
    for index, bag_order in enumerate(orderings):
        route = build_setup_route(
            bag_order,
            pattern=tilings[0],
            name=f"pco-setup-{pattern_name}",
            tilings=tilings,
            require_hold=held,
        )
        if route is not None:
            board = replay_route(Board(list(bag_order) + list(_BAG2_FILLER)), route)
            if board is None:
                raise RouteValidationError(f"setup route {route.name!r} does not replay")
            masks.add(residue_mask(board))
            observation = _route_observation(board)
            if observation.hold == held and observation.next_queue_bag_index == 1:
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
            f"ordering observes (hold={held!r}, next_queue_bag_index=1)"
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
        "held": held,
        "seconds": round(time.time() - started, 1),
    }
    return tuple(routes), tuple(covered), tuple(keyable), residue, stats


_BLOCK_NAMES = ("block", "blockMirror")


@functools.lru_cache(maxsize=None)
def _block_pattern(name: str) -> Pattern:
    """The 4x6 block shape, and its reflection, as a piece assignment.

    Built here rather than written out: ``enumerate_tilings`` finds the two
    one-of-each tilings the shape admits and the mirror is derived from the
    first with the chiral letters swapped, the same construction
    ``MIRRORED_PCO_HOLD_I`` uses. Two shapes that are stated separately can
    drift; two that are derived cannot.
    """
    standard = enumerate_tilings(
        frozenset(
            (row, col)
            for row in range(BOARD_ROWS - _REGION_LINES, BOARD_ROWS)
            for col in range(6)
        ),
        "IJLOSZ",
    )[0]
    if name == "block":
        return standard
    return {
        piece: _mirror(standard[_PIECE_MIRROR[piece]]) for piece in standard
    }


def combination_pattern(name: str) -> Pattern:
    """The residue shape a combination name refers to.

    PCO names are ``<shape><withheld piece>`` with the ``I`` suffix left off,
    so the two hold-``I`` combinations keep the names ``standard`` and
    ``mirrored`` the committed library already uses -- route names embed this,
    and ``_route_pattern_and_bag`` splits on it.
    """
    if name in _BLOCK_NAMES:
        return _block_pattern(name)
    return MIRRORED_PCO_HOLD_I if name.startswith("mirrored") else STANDARD_PCO_HOLD_I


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
        "--only",
        default=None,
        help="comma-separated combinations to sweep; the rest are carried "
             "unchanged from the committed libraries",
    )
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


def _combination_of(route: PcRoute) -> str:
    """``pco-<stage>-<combination>-<bag order>`` -> the combination."""
    return route.name.split("-")[2]


def _carried_combinations(only: str | None, bag1_limit: int | None) -> dict:
    """Combinations taken from the committed libraries instead of re-swept.

    Adding a combination re-runs every other one for nothing: a setup sweep is
    deterministic given its pattern and tilings, so the six PCO families come
    out byte for byte identical, and that is five of the eight hours. Carrying
    them makes "the existing families are untouched" a fact about the file
    rather than a comparison after the event -- they are the same objects.

    Refused with ``--bag1-limit``: a truncated run's coverage sets are not the
    committed library's, so attribution would mix two populations.
    """
    if not only:
        return {}
    if bag1_limit is not None:
        raise SystemExit("--only cannot be combined with --bag1-limit")
    # "none" re-emits from the committed parts without sweeping anything --
    # which is how a combination is REMOVED: drop it from _COMBINATIONS and
    # re-emit, and the coverage metadata is recomputed by this function rather
    # than edited by hand.
    swept = (
        set() if only.strip() == "none"
        else {name.strip() for name in only.split(",") if name.strip()}
    )
    known = {name for name, _held in _COMBINATIONS}
    unknown = swept - known
    if unknown:
        raise SystemExit(f"unknown combinations: {sorted(unknown)}")
    setups = load_pc_routes_json(SETUP_PATH)
    completions = load_pc_routes_json(COMPLETION_PATH)
    coverage = json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))
    # A combination that is neither named nor present in the committed coverage
    # cannot be carried and would be swept silently -- which is how a
    # "--only block" run ends up sweeping blockMirror as well, at double the
    # cost, discovered an hour in. Name it up front instead.
    uncarryable = sorted(
        name for name, _held in _COMBINATIONS
        if name not in swept and name not in coverage["stage1"]
    )
    if uncarryable:
        raise SystemExit(
            f"{uncarryable} are new and cannot be carried; add them to --only "
            f"or sweep everything"
        )
    carried = {}
    for name, _held in _COMBINATIONS:
        if name in swept or name not in coverage["stage1"]:
            continue
        routes = tuple(r for r in setups if _combination_of(r) == name)
        if not routes:
            continue
        carried[name] = (
            routes,
            tuple(r for r in completions if _combination_of(r) == name),
            dict(coverage["stage1"][name]),
            dict(coverage["stage2"][name]),
            tuple(r.name.rsplit("-", 1)[-1] for r in routes),
        )
    return carried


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
    carried = _carried_combinations(args.only, args.bag1_limit)

    for pattern_name, held in _COMBINATIONS:
        if pattern_name in carried:
            routes, completions, one, two, covered = carried[pattern_name]
            setup_routes.extend(routes)
            completion_routes.extend(completions)
            stage1[pattern_name] = one
            stage2[pattern_name] = two
            covered_by[pattern_name] = covered
            keyable_by[pattern_name] = covered
            print(f"carried [{pattern_name}]: {len(routes)} setup + "
                  f"{len(completions)} completion routes, unchanged", flush=True)
            continue
        pattern = combination_pattern(pattern_name)
        print(
            f"stage 1 [{pattern_name}]: {len(bag1_orderings)} bag-1 orderings, "
            f"withholding {held}",
            flush=True,
        )
        routes, covered, keyable, residue, stats = _sweep_setup_routes(
            pattern, pattern_name, bag1_orderings, held
        )
        setup_routes.extend(routes)
        covered_by[pattern_name] = covered
        keyable_by[pattern_name] = keyable
        stage1[pattern_name] = stats
        print(f"stage 1 [{pattern_name}]: {stats}", flush=True)

        print(f"stage 2 [{pattern_name}]: {len(bag2_orderings)} bag-2 orderings", flush=True)
        pattern_completions, completion_stats = build_completion_routes(
            residue,
            bag2_orderings,
            name=f"pco-completion-{pattern_name}",
            held=held,
        )
        completion_routes.extend(pattern_completions)
        stage2[pattern_name] = completion_stats
        print(f"stage 2 [{pattern_name}]: {completion_stats}", flush=True)
        clear_legal_locks_cache()

    # Attribute every ordering to the combination the RUNTIME would commit for
    # it: the first, in _COMBINATIONS order, that covers it at all. Covered and
    # not keyable still consumes the ordering -- a stranded route is committed
    # ahead of a keyable one from a later combination and converts at zero --
    # which is why this walks `covered` and tests membership of `keyable`
    # rather than walking `keyable` directly.
    attributed: dict[str, list[str]] = {name: [] for name, _held in _COMBINATIONS}
    stranded_attributed: list[str] = []
    claimed: set[str] = set()
    for name, _held in _COMBINATIONS:
        for order in covered_by[name]:
            if order in claimed:
                continue
            claimed.add(order)
            if order in frozenset(keyable_by[name]):
                attributed[name].append(order)
            else:
                stranded_attributed.append(order)
    for name, _held in _COMBINATIONS:
        stage1[name]["orderings_attributed"] = len(attributed[name])

    standard = frozenset(covered_by["standard"])
    mirrored = frozenset(covered_by["mirrored"])
    combined = frozenset(claimed)
    converts = frozenset().union(*(frozenset(o) for o in attributed.values()))
    stage1["combined"] = {
        "orderings_tested": len(bag1_orderings),
        "orderings_solved": len(combined),
        "rate": len(combined) / len(bag1_orderings) if bag1_orderings else 0.0,
        "orderings_keyable": len(converts),
        "keyable_rate": len(converts) / len(bag1_orderings) if bag1_orderings else 0.0,
        # The two hold-I combinations, kept as their own line because every
        # earlier measurement of this opener is a statement about exactly them.
        "hold_i_solved": len(standard | mirrored),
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

    # What the runtime actually achieves: each ordering at the stage-2 rate of
    # the combination that will be committed FOR IT, which is the attribution
    # above and not the best combination that covers it. The two agree only
    # because _COMBINATIONS is in descending stage-2 value order; reorder that
    # tuple and this number falls without anything else changing, which is the
    # arithmetic statement of why the order is load-bearing.
    #
    # Keyable, not merely covered. A stranded setup route commits, places all
    # six pieces and then converts at zero because no completion is keyed to the
    # observation it leaves, so counting it at stage 2's rate overstates the
    # opener.
    denominator = len(bag1_orderings) or 1
    product = (
        sum(
            len(attributed[name]) * stage2[name]["orderings_rate"]
            for name, _held in _COMBINATIONS
        )
        / denominator
    )
    coverage = {
        "schema": "ttr.blitz.pco_route_coverage.v1",
        "bag1_limit": args.bag1_limit,
        "truncated": args.bag1_limit is not None,
        "include_soft_drop": True,
        # Stage 1 aims at the residue shape, not at one letter assignment.
        # A value of 1 here would mean the rigid generator produced this file.
        "tilings": {
            name: len(_combination_tilings(combination_pattern(name), held))
            for name, held in _COMBINATIONS
        },
        # The emission order, recorded so a library can be checked against the
        # order it claims without re-deriving it from route names.
        "combinations": [list(pair) for pair in _COMBINATIONS],
        "stage1": stage1,
        "stage2": stage2,
        "opener_pc_rate": product,
        "setup_routes": len(setup_routes),
        # Setup routes that never pick their withheld piece up, so the residue
        # they leave is keyed to nothing in the completion library.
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
