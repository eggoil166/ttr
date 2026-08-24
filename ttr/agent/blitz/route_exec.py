"""Execute a pre-computed PC route against a live board.

A route target names a concrete landing, not an input sequence: input
sequences are board-dependent and go stale as the board fills, whereas
``(piece, rot, row, col, cleared, spin kind, used_hold)`` is a property of the
placement itself. Resolving a target is therefore a lookup over the
already-enumerated legal locks, never a search.

The matching itself is not reimplemented here. ``patterns._target_locks``
already resolves a :class:`PcTarget` against a board -- with soft drops
enumerated, the line-clear count compared, the expected spin kind enforced,
and candidates ordered cheapest-first -- and this module is the public facade
over it, since those helpers are underscore-private to ``patterns``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from ttr.board import BOARD_COLS, BOARD_ROWS, Board

from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock
from .patterns import PcRoute, PcTarget, _target_locks


def target_from_lock(lock: LegalLock) -> PcTarget:
    """Describe a lock as a board-independent route target.

    The spin kind is recorded rather than left as ``None``: ``_matches_target``
    reads ``None`` as "don't care", so omitting it would let replay pick a
    landing whose spin classification -- and therefore whose score -- differs
    from the one generation saw.
    """
    return PcTarget(
        piece=lock.piece,
        rot=lock.final_rot,
        row=lock.final_row,
        col=lock.final_col,
        cleared=lock.lines_cleared,
        expected_spin_kind=lock.board.lock_metadata[-1].spin_kind,
        used_hold=lock.used_hold,
    )


def resolve_target(
    board: Board,
    target: PcTarget,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> LegalLock | None:
    """Return the cheapest legal lock on ``board`` that realises ``target``, else None.

    Placement, line clears, and spin kind are matched by
    ``patterns._target_locks``. It predates ``PcTarget.used_hold`` and does not
    compare that field, so the provenance filter is applied here, over the
    cheapest-first candidates it returns.
    """
    for lock in _target_locks(
        board, target, allow_hold=allow_hold, handling=handling
    ):
        if lock.used_hold == target.used_hold:
            return lock
    return None


def replay_route(
    board: Board,
    route: PcRoute,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> Board | None:
    """Execute every target in order; return the final board, else None."""
    current = board
    for target in route.targets:
        lock = resolve_target(
            current, target, allow_hold=allow_hold, handling=handling
        )
        if lock is None:
            return None
        current = lock.board
    return current


class RouteValidationError(Exception):
    """A route in a generated library does not actually perfect-clear."""


def board_is_empty(board: Board) -> bool:
    """True when no cell on the board is occupied."""
    return not any(
        board.grid[row][col]
        for row in range(BOARD_ROWS)
        for col in range(BOARD_COLS)
    )


def route_reaches_empty(
    board: Board,
    route: PcRoute,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> bool:
    """True when replaying every target leaves a genuinely empty board."""
    result = replay_route(board, route, allow_hold=allow_hold, handling=handling)
    return result is not None and board_is_empty(result)


def validate_routes(
    board_for: Callable[[PcRoute], Board],
    routes: Iterable[PcRoute],
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> tuple[PcRoute, ...]:
    """Return the routes, having proved each one empties its starting board.

    ``board_for`` builds the board a route claims to start from. A route that
    does not empty that board indicates a generator or coordinate bug and is
    raised rather than skipped: silently dropping it would hide the bug.
    """
    checked: list[PcRoute] = []
    for route in routes:
        if not route_reaches_empty(
            board_for(route), route, allow_hold=allow_hold, handling=handling
        ):
            raise RouteValidationError(
                f"route {route.name!r} does not perfect-clear its start board"
            )
        checked.append(route)
    return tuple(checked)
