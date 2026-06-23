from __future__ import annotations

import heapq
from collections import OrderedDict
from itertools import count
from dataclasses import dataclass

from ttr import board as board_mod
from ttr.board import BOARD_COLS, BOARD_ROWS, Board, PieceState

from .cost import (
    DEFAULT_HANDLING,
    HandlingProfile,
    clone_board,
    frame_cost,
    keypress_cost,
    replay_inputs,
)
from .placer import Grid, grid_from_board_grid

_ROTATION_INPUTS: tuple[str, ...] = (
    "rotateCW",
    "rotateCCW",
    "rotate180",
)
_HARD_DROP_INPUTS: tuple[str, ...] = ("moveLeft", "moveRight") + _ROTATION_INPUTS

_SOFT_DROP_INPUT = "softDrop"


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


def _input_context(inputs: tuple[str, ...]) -> tuple[str | None, int]:
    if not inputs or inputs[-1] not in ("moveLeft", "moveRight"):
        return (None, 0)
    run_key = inputs[-1]
    run = 1
    while run < len(inputs) and inputs[-run - 1] == run_key:
        run += 1
    return (run_key, min(run, 2))


def _search_key(ps: PieceState, inputs: tuple[str, ...]) -> tuple:
    last_action = (
        inputs[-1]
        if ps.piece == "T" and inputs and inputs[-1] in _ROTATION_INPUTS
        else None
    )
    return (_state_key(ps), _input_context(inputs), last_action)


def _input_cost(
    inputs: tuple[str, ...],
    handling: HandlingProfile,
) -> tuple[int, int, int, tuple[str, ...]]:
    return (keypress_cost(inputs), frame_cost(inputs, handling), len(inputs), inputs)


def _lock_cost(lock: LegalLock) -> tuple[int, int, int, tuple[str, ...]]:
    return (lock.kappa, lock.frames, len(lock.input_sequence), lock.input_sequence)


def _apply_nonlocking(base: Board, state: PieceState, key: str) -> PieceState | None:
    if key == "moveLeft":
        candidate = PieceState(state.piece, state.rot, state.row, state.col - 1)
        return candidate if _valid_on_grid(base, candidate) else None
    elif key == "moveRight":
        candidate = PieceState(state.piece, state.rot, state.row, state.col + 1)
        return candidate if _valid_on_grid(base, candidate) else None
    elif key == "softDrop":
        candidate = state
        while True:
            next_candidate = PieceState(
                candidate.piece,
                candidate.rot,
                candidate.row + 1,
                candidate.col,
            )
            if not _valid_on_grid(base, next_candidate):
                break
            candidate = next_candidate
        return candidate if candidate != state else None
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
    input_board: Board | None = None,
) -> LegalLock | None:
    inputs = prefix + ("hardDrop",)
    if state.piece == "T" and prefix and prefix[-1] in _ROTATION_INPUTS:
        source = base if input_board is None else input_board
        clone = replay_inputs(source, inputs, handling=handling)
        if len(clone.lock_metadata) != len(source.lock_metadata) + 1:
            return None
    else:
        clone = _clone_with_state(base, state)
        if clone.hard_drop() < 0:
            return None
    metadata = clone.lock_metadata[-1]
    return LegalLock(
        piece=metadata.piece,
        final_rot=metadata.rot,
        final_row=metadata.row,
        final_col=metadata.col,
        input_sequence=inputs,
        frames=frame_cost(inputs, handling),
        kappa=keypress_cost(inputs),
        lines_cleared=metadata.lines_cleared,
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
    input_board: Board | None = None,
) -> list[LegalLock]:
    if board.current is None:
        return []

    start = board.current
    next_counter = count()
    queue: list[
        tuple[tuple[int, int, int, tuple[str, ...]], int, PieceState, tuple[str, ...]]
    ] = [(_input_cost(prefix, handling), next(next_counter), start, prefix)]
    best_seen: dict[tuple, tuple[int, int, int, tuple[str, ...]]] = {
        _search_key(start, prefix): _input_cost(prefix, handling)
    }
    lock_input_board = board if input_board is None else input_board
    locks: dict[tuple[str, int, int, int, object, tuple[str, ...]], LegalLock] = {}

    while queue:
        cost, _counter, state, inputs = heapq.heappop(queue)
        if cost != best_seen.get(_search_key(state, inputs)):
            continue

        lock = _lock_from_state(
            board,
            state,
            inputs,
            used_hold,
            handling,
            input_board=lock_input_board,
        )
        if lock is not None:
            spin_kind = lock.board.lock_metadata[-1].spin_kind
            lock_key = (
                lock.piece,
                lock.final_rot,
                lock.final_row,
                lock.final_col,
                spin_kind,
                lock.new_queue,
            )
            previous = locks.get(lock_key)
            if previous is None or _lock_cost(lock) < _lock_cost(previous):
                locks[lock_key] = lock

        move_inputs = _HARD_DROP_INPUTS + ((_SOFT_DROP_INPUT,) if include_soft_drop else ())
        for key in move_inputs:
            next_state = _apply_nonlocking(board, state, key)
            if next_state is None:
                continue
            # Limit BFS to sane active-piece coordinates. Valid states may have
            # negative rows during spawn/kicks, but not outside the board width.
            if next_state.col < -4 or next_state.col > BOARD_COLS + 4:
                continue
            if next_state.row < -4 or next_state.row >= BOARD_ROWS:
                continue
            next_inputs = inputs + (key,)
            skey = _search_key(next_state, next_inputs)
            next_cost = _input_cost(next_inputs, handling)
            previous_cost = best_seen.get(skey)
            if previous_cost is not None and previous_cost <= next_cost:
                continue
            best_seen[skey] = next_cost
            heapq.heappush(
                queue,
                (next_cost, next(next_counter), next_state, next_inputs),
            )

    return sorted(locks.values(), key=lambda lock: (*_lock_cost(lock), lock.final_state))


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
                    hold_board,
                    ("hold",),
                    True,
                    handling,
                    include_soft_drop,
                    input_board=board,
                )
            )

    best: dict[tuple[tuple[str, ...], str | None, str, int, int, int, object], LegalLock] = {}
    for lock in results:
        key = (
            lock.new_queue,
            lock.new_hold,
            lock.piece,
            lock.final_rot,
            lock.final_row,
            lock.final_col,
            lock.board.lock_metadata[-1].spin_kind,
        )
        previous = best.get(key)
        if previous is None or _lock_cost(lock) < _lock_cost(previous):
            best[key] = lock
    return sorted(best.values(), key=lambda lock: (*_lock_cost(lock), lock.final_state))


def board_cache_key(
    board: Board,
    allow_hold: bool,
    include_soft_drop: bool,
    handling: HandlingProfile,
) -> tuple:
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
        board.pieces_dealt,
        board.lines_cleared,
        board.pieces_placed,
        allow_hold,
        include_soft_drop,
        handling,
    )


_LEGAL_LOCKS_CACHE_MAX_ENTRIES = 2_048
_LEGAL_LOCKS_CACHE: OrderedDict[tuple, list[LegalLock]] = OrderedDict()


def clear_legal_locks_cache() -> None:
    """Release cached lock searches retained across offline solver probes."""
    _LEGAL_LOCKS_CACHE.clear()


def cached_legal_locks(
    board: Board,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    include_soft_drop: bool = False,
) -> list[LegalLock]:
    key = board_cache_key(board, allow_hold, include_soft_drop, handling)
    locks = _LEGAL_LOCKS_CACHE.get(key)
    if locks is None:
        locks = legal_locks(
            board,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=include_soft_drop,
        )
        _LEGAL_LOCKS_CACHE[key] = locks
        if len(_LEGAL_LOCKS_CACHE) > _LEGAL_LOCKS_CACHE_MAX_ENTRIES:
            _LEGAL_LOCKS_CACHE.popitem(last=False)
    else:
        _LEGAL_LOCKS_CACHE.move_to_end(key)
    return locks
