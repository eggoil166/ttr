from __future__ import annotations

from dataclasses import dataclass

from ttr.board import BOARD_COLS, BOARD_ROWS

from .placer import Grid


def col_height(grid: Grid, col: int) -> int:
    for row in range(BOARD_ROWS):
        if grid[row][col]:
            return BOARD_ROWS - row
    return 0


def max_height(grid: Grid) -> int:
    return max(col_height(grid, col) for col in range(BOARD_COLS))


def aggregate_height(grid: Grid) -> int:
    return sum(col_height(grid, col) for col in range(BOARD_COLS))


def quad_ready_rows(grid: Grid, well_col: int) -> int:
    return sum(
        1
        for row in range(BOARD_ROWS)
        if not grid[row][well_col]
        and all(grid[row][col] for col in range(BOARD_COLS) if col != well_col)
    )


def well_dirty_count(grid: Grid, well_col: int) -> int:
    return sum(1 for row in range(BOARD_ROWS) if grid[row][well_col])


def hole_count(grid: Grid) -> int:
    holes = 0
    for col in range(BOARD_COLS):
        seen_filled = False
        for row in range(BOARD_ROWS):
            if grid[row][col]:
                seen_filled = True
            elif seen_filled:
                holes += 1
    return holes


def surface_bumpiness(grid: Grid, well_col: int) -> int:
    heights = [col_height(grid, col) for col in range(BOARD_COLS) if col != well_col]
    return sum(abs(a - b) for a, b in zip(heights, heights[1:]))


@dataclass(frozen=True)
class HeuristicWeights:
    ready: float = 8.0
    dirty_well: float = 12.0
    holes: float = 10.0
    bumpiness: float = 1.0
    height: float = 0.5
    progress_height: float = 4.0
    cells: float = 0.0
    well_depth: float = 0.0
    row_progress: float = 0.0


DEFAULT_WEIGHTS = HeuristicWeights()
OPTIMIZED_40L_WEIGHTS = HeuristicWeights(
    ready=30,
    dirty_well=80,
    holes=100,
    bumpiness=4,
    height=3,
    progress_height=10,
    row_progress=30,
    well_depth=5,
)


def occupied_count(grid: Grid) -> int:
    return sum(1 for row in grid for cell in row if cell)


def well_depth(grid: Grid, well_col: int) -> int:
    """Number of rows where the well is open beside at least one filled cell."""
    depth = 0
    for row in range(BOARD_ROWS - 1, -1, -1):
        if grid[row][well_col]:
            break
        if any(grid[row][col] for col in range(BOARD_COLS) if col != well_col):
            depth += 1
    return depth


def row_progress_score(grid: Grid, well_col: int) -> float:
    """Convex reward for filling non-well cells while keeping the well open."""
    score = 0.0
    for row in range(BOARD_ROWS):
        if grid[row][well_col]:
            continue
        filled = sum(1 for col in range(BOARD_COLS) if col != well_col and grid[row][col])
        if filled:
            score += (filled / (BOARD_COLS - 1)) ** 2
    return score


def eval_quad_stack(
    grid: Grid,
    well_col: int,
    progress: float = 0.0,
    weights: HeuristicWeights = DEFAULT_WEIGHTS,
) -> float:
    height = max_height(grid)
    excess = max(0, height - 10)
    return (
        weights.ready * quad_ready_rows(grid, well_col)
        - weights.dirty_well * well_dirty_count(grid, well_col)
        - weights.holes * hole_count(grid)
        - weights.bumpiness * surface_bumpiness(grid, well_col)
        - (weights.height + weights.progress_height * progress) * excess
        + weights.cells * occupied_count(grid)
        + weights.well_depth * well_depth(grid, well_col)
        + weights.row_progress * row_progress_score(grid, well_col)
    )


def eval_sprint_any_clear(grid: Grid) -> float:
    """Survival-oriented board score for unrestricted 40L sprint play."""
    return (
        -0.9 * aggregate_height(grid)
        - 85.0 * hole_count(grid)
        - 4.0 * surface_bumpiness(grid, well_col=-1)
        - 8.0 * max_height(grid)
    )


# The glyph the versus engine writes into garbage cells, which is what arrives
# in a TBP `start` after an attack lands. Ordinary minos carry their own piece
# letter, so a row is garbage exactly when it holds one of these.
GARBAGE_GLYPH = "G"

# The garbage features below take `Board.grid` -- a grid of *glyphs* -- and not
# the `Grid` of booleans the rest of this module works on. That distinction is
# load-bearing rather than incidental: `grid_from_board_grid` collapses every
# cell to `bool`, which is exactly the information these need. Handed a boolean
# grid they silently report a board with no garbage on it at all, so the type
# is spelled out on every signature here.
GlyphGrid = list[list[str]]


def garbage_rows(grid: GlyphGrid) -> list[int]:
    """Row indices holding at least one garbage cell, top-down."""
    return [
        row
        for row in range(BOARD_ROWS)
        if any(cell == GARBAGE_GLYPH for cell in grid[row])
    ]


def garbage_row_count(grid: GlyphGrid) -> int:
    return len(garbage_rows(grid))


def garbage_hole_column(grid: GlyphGrid, row: int) -> int | None:
    """The single empty column of a garbage row, or None if it has none or many.

    A garbage row arrives with exactly one gap. It stops having one once the
    stack drops a piece into it, at which point there is nothing left to dig
    toward in that row.
    """
    empties = [col for col in range(BOARD_COLS) if not grid[row][col]]
    return empties[0] if len(empties) == 1 else None


def garbage_cover_depth(grid: GlyphGrid) -> int:
    """Cells stacked over the gaps in garbage rows: the digging debt.

    Garbage arrives with a hole column, and that row can only be cleared by
    filling the hole — so every cell resting above it, whether stack or a later
    garbage row whose own hole sits elsewhere, has to come off first. Counting
    them is what tells a search that capping the well is not free.

    This is deliberately not `hole_count` or `covered_cells`: both are blind to
    which holes are garbage, and so score a board that has buried its dig column
    the same as one that has not.
    """
    total = 0
    for row in garbage_rows(grid):
        col = garbage_hole_column(grid, row)
        if col is None:
            continue
        total += sum(1 for above in range(row) if grid[above][col])
    return total
