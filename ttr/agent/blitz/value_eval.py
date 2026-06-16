from __future__ import annotations

from dataclasses import dataclass

from ttr.board import BOARD_COLS, BOARD_ROWS, SpinKind
from ..blitz_score import is_difficult_clear
from ..heuristic import col_height, max_height, surface_bumpiness, well_depth
from ..placer import Grid


@dataclass(frozen=True)
class ValueWeights:
    """Cold-Clear-seeded feature weights, retargeted to BLITZ score. Tunable."""

    # Board quality (penalties are negative).
    height: float = -39.0
    top_half: float = -150.0
    top_quarter: float = -511.0
    bumpiness: float = -24.0
    bumpiness_sq: float = -7.0
    row_transitions: float = -5.0
    cavity_cells: float = -173.0
    cavity_cells_sq: float = -3.0
    overhang_cells: float = -34.0
    covered_cells: float = -17.0
    well_depth: float = 57.0
    max_well_depth: int = 17
    back_to_back: float = 52.0
    tslot_ready: float = 148.0

    # Clear rewards (transient).
    clear1: float = -143.0
    clear2: float = -100.0
    clear3: float = -58.0
    clear4: float = 390.0
    tspin1: float = 121.0
    tspin2: float = 410.0
    tspin3: float = 602.0
    mini_tspin1: float = -158.0
    mini_tspin2: float = -93.0
    perfect_clear: float = 999.0
    b2b_clear: float = 104.0

    # PC-able / clean-board bias (reward, positive).
    pc_proximity: float = 6.0


def choose_well(grid: Grid) -> int:
    """The dynamic well = the shortest column (lowest index on a tie)."""
    best_col = 0
    best_height = col_height(grid, 0)
    for col in range(1, BOARD_COLS):
        height = col_height(grid, col)
        if height < best_height:
            best_height = height
            best_col = col
    return best_col


def tiered_height_penalty(max_h: int, weights: ValueWeights) -> float:
    penalty = weights.height * max_h
    if max_h > 10:
        penalty += weights.top_half * (max_h - 10)
    if max_h > 15:
        penalty += weights.top_quarter * (max_h - 15)
    return penalty


def covered_cells(grid: Grid) -> int:
    total = 0
    for col in range(BOARD_COLS):
        empty_below = False
        for row in range(BOARD_ROWS - 1, -1, -1):
            if grid[row][col]:
                if empty_below:
                    total += 1
            else:
                empty_below = True
    return total


def cavity_cells(grid: Grid) -> int:
    total = 0
    for col in range(BOARD_COLS):
        for row in range(1, BOARD_ROWS):
            if not grid[row][col] and grid[row - 1][col]:
                total += 1
    return total


def overhang_cells(grid: Grid) -> int:
    total = 0
    for col in range(BOARD_COLS):
        seen_filled = False
        for row in range(BOARD_ROWS):
            if grid[row][col]:
                seen_filled = True
            elif seen_filled and not grid[row - 1][col]:
                total += 1
    return total


def row_transitions(grid: Grid) -> int:
    total = 0
    for row in range(BOARD_ROWS):
        prev = True
        for col in range(BOARD_COLS):
            cell = grid[row][col]
            if cell != prev:
                total += 1
            prev = cell
        if not prev:
            total += 1
    return total


def board_quality(
    grid: Grid,
    *,
    weights: ValueWeights,
    well: int | None = None,
    b2b_active: bool = False,
) -> float:
    if well is None:
        well = choose_well(grid)
    bump = surface_bumpiness(grid, well)
    depth = min(well_depth(grid, well), weights.max_well_depth)
    quality = (
        tiered_height_penalty(max_height(grid), weights)
        + weights.bumpiness * bump
        + weights.bumpiness_sq * bump * bump
        + weights.row_transitions * row_transitions(grid)
        + weights.cavity_cells * cavity_cells(grid)
        + weights.cavity_cells_sq * cavity_cells(grid) ** 2
        + weights.overhang_cells * overhang_cells(grid)
        + weights.covered_cells * covered_cells(grid)
        + weights.well_depth * depth
    )
    if b2b_active:
        quality += weights.back_to_back
    return quality


def clear_reward(
    lines_cleared: int,
    spin_kind: "SpinKind",
    all_clear: bool,
    *,
    b2b_active: bool,
    weights: ValueWeights,
) -> float:
    if lines_cleared <= 0:
        return 0.0
    if all_clear:
        return weights.perfect_clear
    if spin_kind is SpinKind.FULL:
        reward = {1: weights.tspin1, 2: weights.tspin2, 3: weights.tspin3}.get(
            lines_cleared, weights.tspin3
        )
    elif spin_kind is SpinKind.MINI:
        reward = {1: weights.mini_tspin1, 2: weights.mini_tspin2}.get(
            lines_cleared, weights.mini_tspin2
        )
    else:
        reward = {
            1: weights.clear1,
            2: weights.clear2,
            3: weights.clear3,
            4: weights.clear4,
        }.get(lines_cleared, weights.clear4)
    if b2b_active and is_difficult_clear(lines_cleared, spin_kind):
        reward += weights.b2b_clear
    return reward


def _filled(grid: Grid, row: int, col: int) -> bool:
    if row < 0 or row >= BOARD_ROWS or col < 0 or col >= BOARD_COLS:
        return True  # out-of-bounds = wall
    return grid[row][col]


def count_tslots(grid: Grid) -> int:
    """Count ready 'sky' TSD slots (a one-sided overhang T-notch)."""
    total = 0
    for row in range(1, BOARD_ROWS):
        for col in range(1, BOARD_COLS - 1):
            if grid[row][col]:
                continue
            if grid[row - 1][col]:
                continue
            if not (_filled(grid, row, col - 1) and _filled(grid, row, col + 1)):
                continue
            left_over = _filled(grid, row - 1, col - 1)
            right_over = _filled(grid, row - 1, col + 1)
            if left_over != right_over:
                total += 1
    return total


def tslot_reward(grid: Grid, *, weights: ValueWeights) -> float:
    return weights.tslot_ready * count_tslots(grid)


def pc_proximity(grid: Grid, *, weights: ValueWeights) -> float:
    if covered_cells(grid) > 0:
        return 0.0
    return weights.pc_proximity * max(0, 4 - max_height(grid))


def state_value(
    grid: Grid,
    *,
    weights: ValueWeights,
    well: int | None = None,
    b2b_active: bool = False,
) -> float:
    if well is None:
        well = choose_well(grid)
    return (
        board_quality(grid, weights=weights, well=well, b2b_active=b2b_active)
        + tslot_reward(grid, weights=weights)
        + pc_proximity(grid, weights=weights)
    )


def eval_value(
    lock,
    *,
    b2b_active: bool,
    weights: ValueWeights,
    well: int | None = None,
) -> float:
    metadata = lock.board.lock_metadata[-1]
    reward = clear_reward(
        lock.lines_cleared,
        metadata.spin_kind,
        metadata.all_clear,
        b2b_active=b2b_active,
        weights=weights,
    )
    return reward + state_value(
        lock.new_grid, weights=weights, well=well, b2b_active=b2b_active
    )
