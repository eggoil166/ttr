"""Execute a pre-computed PC route against a live board.

A route target names a concrete landing, not an input sequence: input
sequences are board-dependent and go stale as the board fills, whereas
``(piece, rot, row, col, used_hold)`` is a property of the placement itself.
Resolving a target is therefore a lookup over the already-enumerated legal
locks, never a search.
"""

from __future__ import annotations

from ttr.board import Board

from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock, cached_legal_locks
from .patterns import PcRoute, PcTarget


def target_from_lock(lock: LegalLock) -> PcTarget:
    """Describe a lock as a board-independent route target."""
    return PcTarget(
        piece=lock.piece,
        rot=lock.final_rot,
        row=lock.final_row,
        col=lock.final_col,
        cleared=lock.lines_cleared,
        used_hold=lock.used_hold,
    )


def resolve_target(
    board: Board,
    target: PcTarget,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> LegalLock | None:
    """Return the legal lock on ``board`` that realises ``target``, else None."""
    for lock in cached_legal_locks(board, allow_hold=allow_hold, handling=handling):
        if (
            lock.piece == target.piece
            and lock.final_rot == target.rot
            and lock.final_row == target.row
            and lock.final_col == target.col
            and lock.used_hold == target.used_hold
        ):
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
