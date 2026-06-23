from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Iterable

from ttr.board import Board, PieceState


@dataclass(frozen=True)
class HandlingProfile:
    """Frame-cost parameters for generated input sequences.

    This is intentionally conservative for the first agent package pass:
    keypress cost is exact for the generated discrete input sequence, while
    frame cost is a deterministic approximation until DAS/ARR-held-key planning
    is added to the input graph.
    """

    arr: float = 0
    das: float = 10
    dcd: int = 0
    sdf: int = 41
    keypress_frames: int = 1


DEFAULT_HANDLING = HandlingProfile()
WESTL_HANDLING = HandlingProfile(arr=0, das=4.6, dcd=0, sdf=41, keypress_frames=1)


def keypress_cost(inputs: Iterable[str]) -> int:
    items = tuple(inputs)
    total = 0
    index = 0
    while index < len(items):
        key = items[index]
        if key in ("moveLeft", "moveRight"):
            run = 1
            while index + run < len(items) and items[index + run] == key:
                run += 1
            total += 1
            index += run
        else:
            total += 1
            index += 1
    return total


def frame_cost(inputs: Iterable[str], handling: HandlingProfile = DEFAULT_HANDLING) -> int:
    items = tuple(inputs)
    total = 0
    index = 0
    while index < len(items):
        key = items[index]
        if key in ("moveLeft", "moveRight"):
            run = 1
            while index + run < len(items) and items[index + run] == key:
                run += 1
            if run == 1:
                total += handling.keypress_frames
            elif handling.arr == 0:
                total += max(1, ceil(handling.das))
            else:
                total += max(1, ceil(handling.das + handling.arr * (run - 1)))
            index += run
        else:
            total += handling.keypress_frames
            index += 1
    return total


def clone_board(board: Board) -> Board:
    clone = Board.__new__(Board)
    clone.grid = [row[:] for row in board.grid]
    clone._queue = list(board._queue)
    clone.hold = board.hold
    clone.hold_used = board.hold_used
    clone.pieces_dealt = board.pieces_dealt
    clone.pieces_placed = board.pieces_placed
    clone.lines_cleared = board.lines_cleared
    clone.drop_score_points = board.drop_score_points
    clone.lock_history = list(board.lock_history)
    clone.lock_metadata = list(board.lock_metadata)
    clone.current = (
        None
        if board.current is None
        else PieceState(
            board.current.piece,
            board.current.rot,
            board.current.row,
            board.current.col,
        )
    )
    clone._overlap_exempt = set(board._overlap_exempt)
    clone._last_successful_action = board._last_successful_action
    clone._current_soft_drop_cells = board._current_soft_drop_cells
    clone._current_hard_drop_cells = board._current_hard_drop_cells
    clone._last_rotation_delta = board._last_rotation_delta
    clone._last_rotation_kick_index = board._last_rotation_kick_index
    clone._last_rotation_kick = board._last_rotation_kick
    return clone


def replay_inputs(
    board: Board,
    inputs: Iterable[str],
    *,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> Board:
    """Return a cloned board after applying input names in order."""
    clone = clone_board(board)
    for key in inputs:
        if key == "softDrop" and handling.sdf == 41:
            clone.sonic_drop()
        else:
            clone.apply_key(key)
    return clone


def board_grid_signature(board: Board) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(row) for row in board.grid)
