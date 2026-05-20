from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ttr import board as board_mod
from ttr.board import BOARD_COLS, BOARD_ROWS, Board, PieceState

from .cost import DEFAULT_HANDLING, HandlingProfile, clone_board, frame_cost, keypress_cost
from .placer import Grid, grid_from_board_grid

_HARD_DROP_INPUTS: tuple[tuple[str, str], ...] = (
    ("moveLeft", "L"),
    ("moveRight", "R"),
    ("rotateCW", "CW"),
    ("rotateCCW", "CCW"),
    ("rotate180", "180"),
)

_SOFT_DROP_INPUT: tuple[str, str] = ("softDrop", "D")


@dataclass(frozen=True)
class LegalLock:
    piece: str
    final_rot: int
    final_row: int
    final_col: int
    input_sequence: tuple[str, ...]
    frames: int
    kappa: int
    lines_cleared: int
    used_hold: bool
    new_grid: Grid
    new_hold: str | None
    new_queue: tuple[str, ...]
    board: Board

    @property
    def final_state(self) -> tuple[str, int, int, int]:
        return (self.piece, self.final_rot, self.final_row, self.final_col)


def _clone_with_state(board: Board, state: PieceState) -> Board:
    clone = clone_board(board)
    clone.current = PieceState(state.piece, state.rot, state.row, state.col)
    clone._overlap_exempt = set()
    return clone


def _valid_on_grid(board: Board, ps: PieceState) -> bool:
    for row, col in ps.cells():
        if col < 0 or col >= BOARD_COLS:
            return False
        if row >= BOARD_ROWS:
            return False
        if row >= 0 and board.grid[row][col]:
            return False
    return True


def _state_key(ps: PieceState) -> tuple[str, int, int, int]:
    return (ps.piece, ps.rot, ps.row, ps.col)


def _apply_nonlocking(base: Board, state: PieceState, key: str) -> PieceState | None:
    if key == "moveLeft":
        candidate = PieceState(state.piece, state.rot, state.row, state.col - 1)
        return candidate if _valid_on_grid(base, candidate) else None
    elif key == "moveRight":
        candidate = PieceState(state.piece, state.rot, state.row, state.col + 1)
        return candidate if _valid_on_grid(base, candidate) else None
    elif key == "softDrop":
        candidate = PieceState(state.piece, state.rot, state.row + 1, state.col)
        return candidate if _valid_on_grid(base, candidate) else None
    elif key == "rotateCW":
        delta = 1
    elif key == "rotateCCW":
        delta = -1
    elif key == "rotate180":
        delta = 2
    else:
        raise ValueError(f"unsupported nonlocking input {key!r}")

    new_rot = (state.rot + delta) % 4
    for dr, dc in board_mod._get_kicks(state.piece, state.rot, new_rot):
        candidate = PieceState(state.piece, new_rot, state.row + dr, state.col + dc)
        if _valid_on_grid(base, candidate):
            return candidate
    return None


def _lock_from_state(
    base: Board,
    state: PieceState,
    prefix: tuple[str, ...],
    used_hold: bool,
    handling: HandlingProfile,
) -> LegalLock | None:
    clone = _clone_with_state(base, state)
    locked = clone.current
    assert locked is not None
    lines = clone.hard_drop()
    if lines < 0:
        return None
    inputs = prefix + ("hardDrop",)
    return LegalLock(
        piece=locked.piece,
        final_rot=locked.rot,
        final_row=clone.lock_history[-1][2],
        final_col=locked.col,
        input_sequence=inputs,
        frames=frame_cost(inputs, handling),
        kappa=keypress_cost(inputs),
        lines_cleared=lines,
        used_hold=used_hold,
        new_grid=grid_from_board_grid(clone.grid),
        new_hold=clone.hold,
        new_queue=tuple(clone._queue),
        board=clone,
    )


def _reachable_locks_for_active(
    board: Board,
    prefix: tuple[str, ...],
    used_hold: bool,
    handling: HandlingProfile,
    include_soft_drop: bool,
) -> list[LegalLock]:
    if board.current is None:
        return []

    start = board.current
    queue: deque[tuple[PieceState, tuple[str, ...]]] = deque([(start, prefix)])
    seen: set[tuple[str, int, int, int]] = {_state_key(start)}
    locks: dict[tuple[str, int, int, int, tuple[str, ...]], LegalLock] = {}

    while queue:
        state, inputs = queue.popleft()
        lock = _lock_from_state(board, state, inputs, used_hold, handling)
        if lock is not None:
            lock_key = (
                lock.piece,
                lock.final_rot,
                lock.final_row,
                lock.final_col,
                lock.new_queue,
            )
            previous = locks.get(lock_key)
            if previous is None or lock.kappa < previous.kappa:
                locks[lock_key] = lock

        move_inputs = _HARD_DROP_INPUTS + ((_SOFT_DROP_INPUT,) if include_soft_drop else ())
        for key, _label in move_inputs:
            next_state = _apply_nonlocking(board, state, key)
            if next_state is None:
                continue
            # Limit BFS to sane active-piece coordinates. Valid states may have
            # negative rows during spawn/kicks, but not outside the board width.
            if next_state.col < -4 or next_state.col > BOARD_COLS + 4:
                continue
            if next_state.row < -4 or next_state.row >= BOARD_ROWS:
                continue
            skey = _state_key(next_state)
            if skey in seen:
                continue
            seen.add(skey)
            queue.append((next_state, inputs + (key,)))

    return sorted(locks.values(), key=lambda lock: (lock.kappa, lock.frames, lock.final_state))


def legal_locks(
    board: Board,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    include_soft_drop: bool = False,
) -> list[LegalLock]:
    """Generate shortest legal input paths to every distinct lock result."""
    results = _reachable_locks_for_active(board, (), False, handling, include_soft_drop)

    if allow_hold and board.current is not None and not board.hold_used:
        hold_board = clone_board(board)
        if hold_board.do_hold() and hold_board.current is not None:
            results.extend(
                _reachable_locks_for_active(
                    hold_board, ("hold",), True, handling, include_soft_drop
                )
            )

    best: dict[tuple[tuple[str, ...], str | None, str, int, int, int], LegalLock] = {}
    for lock in results:
        key = (
            lock.new_queue,
            lock.new_hold,
            lock.piece,
            lock.final_rot,
            lock.final_row,
            lock.final_col,
        )
        previous = best.get(key)
        if previous is None or (lock.kappa, lock.frames) < (previous.kappa, previous.frames):
            best[key] = lock
    return sorted(best.values(), key=lambda lock: (lock.kappa, lock.frames, lock.final_state))


def board_cache_key(board: Board, allow_hold: bool, include_soft_drop: bool) -> tuple:
    current = None
    if board.current is not None:
        current = (
            board.current.piece,
            board.current.rot,
            board.current.row,
            board.current.col,
        )
    return (
        tuple(tuple(row) for row in board.grid),
        tuple(board._queue),
        board.hold,
        board.hold_used,
        current,
        board.lines_cleared,
        board.pieces_placed,
        allow_hold,
        include_soft_drop,
    )


_LEGAL_LOCKS_CACHE: dict[tuple, list[LegalLock]] = {}


def cached_legal_locks(
    board: Board,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    include_soft_drop: bool = False,
) -> list[LegalLock]:
    if handling != DEFAULT_HANDLING:
        return legal_locks(
            board,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=include_soft_drop,
        )
    key = board_cache_key(board, allow_hold, include_soft_drop)
    locks = _LEGAL_LOCKS_CACHE.get(key)
    if locks is None:
        locks = legal_locks(
            board,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=include_soft_drop,
        )
        if len(_LEGAL_LOCKS_CACHE) > 50_000:
            _LEGAL_LOCKS_CACHE.clear()
        _LEGAL_LOCKS_CACHE[key] = locks
    return locks
