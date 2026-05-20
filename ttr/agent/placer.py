from __future__ import annotations

from ttr.board import BOARD_COLS, BOARD_ROWS, CELLS

Grid = list[list[bool]]


def grid_from_board_grid(board_grid: list[list[str]]) -> Grid:
    return [[bool(board_grid[r][c]) for c in range(BOARD_COLS)] for r in range(BOARD_ROWS)]


def empty_grid() -> Grid:
    return [[False] * BOARD_COLS for _ in range(BOARD_ROWS)]


def grid_signature(grid: Grid) -> tuple[tuple[bool, ...], ...]:
    return tuple(tuple(row) for row in grid)


def c_bounds(piece: str, rot: int) -> tuple[int, int]:
    """Shape-only horizontal bounds for a piece rotation.

    This is useful for tests and lower-bound reasoning. It is not a legal
    placement generator because SRS+/180 kicks and tucks are path-dependent.
    """
    offsets = [dc for _, dc in CELLS[piece][rot]]
    return -min(offsets), BOARD_COLS - 1 - max(offsets)


def cells_for(piece: str, rot: int, row: int, col: int) -> tuple[tuple[int, int], ...]:
    return tuple((row + dr, col + dc) for dr, dc in CELLS[piece][rot])
