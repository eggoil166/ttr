"""Generate the committed opener route libraries.

Run once; the JSON output is committed to git and loaded at play time. This
script is never invoked during play.

    py -3 build_opener_routes.py
"""

from __future__ import annotations

from ttr.agent.blitz.patterns import (
    STANDARD_PCO_HOLD_I,
    Pattern,
    PcRoute,
    PcTarget,
    _route_observation,
)
from ttr.agent.blitz.route_exec import target_from_lock
from ttr.agent.input_planner import cached_legal_locks
from ttr.board import BOARD_COLS, BOARD_ROWS, Board

# Bag 2, appended so the setup board has pieces to spawn past bag 1. Only the
# first five queue entries are player-visible and a bag-1 ordering supplies six
# of them, so this constant never reaches the route's start observation.
BAG = "IJLOSTZ"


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


def build_setup_route(
    bag_order: str,
    *,
    pattern: Pattern = STANDARD_PCO_HOLD_I,
) -> PcRoute | None:
    """Realise ``pattern`` from a bag-1 ordering, holding the piece it omits.

    At each step only two pieces are placeable -- the current one and the held
    one -- so this is a DFS with branching factor two, not a search over
    placements. Returns None when the ordering cannot realise the pattern.
    """
    # Board.__init__ spawns the first piece itself; do not advance the queue.
    board = Board(list(bag_order) + list(BAG))
    # Key the route with the same function the executor uses at runtime, so a
    # library lookup cannot miss on a subtly different observation.
    observation = _route_observation(board)

    def walk(state: Board, remaining: frozenset[str]) -> tuple[PcTarget, ...] | None:
        if not remaining:
            return ()
        # Soft drops are enumerated because ``patterns._target_locks`` -- the
        # resolver this route is replayed through -- enumerates them too.
        # Searching the smaller hard-drop-only universe would drop routes the
        # runtime could in fact execute.
        for lock in cached_legal_locks(state, allow_hold=True, include_soft_drop=True):
            if lock.piece not in remaining:
                continue
            if lock.lines_cleared:
                continue
            if added_cells(state.grid, lock.new_grid) != pattern[lock.piece]:
                continue
            tail = walk(lock.board, remaining - {lock.piece})
            if tail is not None:
                return (target_from_lock(lock),) + tail
        return None

    targets = walk(board, frozenset(pattern))
    if targets is None:
        return None
    # A route with no start observation is filed under PcTransitionLibrary's
    # ``_unkeyed`` bucket and returned for every lookup, so it would be
    # committed against bags it was never built for. That is a generator bug,
    # not a runtime condition, and belongs here rather than at play time.
    assert observation is not None, f"unkeyed setup route for {bag_order!r}"
    return PcRoute(
        name=f"pco-setup-{bag_order}",
        targets=targets,
        start_observation=observation,
    )
