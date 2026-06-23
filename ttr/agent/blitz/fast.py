from __future__ import annotations

from dataclasses import dataclass

from ttr.board import BOARD_COLS, BOARD_ROWS, Board, SpinKind

from ..blitz_score import BlitzScoreState, score_board_locks, score_lock_metadata
from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock, cached_legal_locks


@dataclass(frozen=True)
class BlitzStackFeatures:
    holes: int
    covered_holes: int
    aggregate_height: int
    max_height: int
    bumpiness: int
    invisible_cells: int
    wells: int


def choose_fast_blitz_lock(
    board: Board,
    *,
    score_state: BlitzScoreState | None = None,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> LegalLock | None:
    """Choose a fast one-ply BLITZ lock from currently visible information."""
    locks = cached_legal_locks(
        board,
        allow_hold=allow_hold,
        handling=handling,
        include_soft_drop=False,
    )
    if not locks:
        return None
    score_state = score_state or score_board_locks(board)
    ranked = sorted(
        locks,
        key=lambda lock: _fast_blitz_lock_rank(board, lock, score_state),
    )
    return ranked[0]


def _fast_blitz_lock_rank(board: Board, lock: LegalLock, score_state) -> tuple[float, int, int, tuple[str, ...]]:
    metadata = lock.board.lock_metadata[-1]
    _next_state, scored = score_lock_metadata(
        score_state,
        metadata,
        frames=lock.frames,
    )
    features = _stack_features(lock.board)
    difficult = metadata.lines_cleared == 4 or metadata.spin_kind in (
        SpinKind.FULL,
        SpinKind.MINI,
    )
    value = float(scored.total)
    if metadata.all_clear:
        value += 100_000.0
    if metadata.spin_kind is SpinKind.FULL and metadata.lines_cleared:
        value += 8_000.0
    elif metadata.spin_kind is SpinKind.MINI and metadata.lines_cleared:
        value += 2_000.0
    if difficult:
        value += 1_000.0
    if metadata.lines_cleared:
        value += 250.0 * metadata.lines_cleared
    value -= features.holes * 2_400.0
    value -= features.covered_holes * 650.0
    value -= features.invisible_cells * 4_000.0
    value -= features.max_height * 120.0
    value -= features.aggregate_height * 12.0
    value -= features.bumpiness * 35.0
    value += features.wells * 15.0
    value -= lock.frames * 7.5
    value -= lock.kappa * 18.0
    return (-value, lock.frames, lock.kappa, lock.input_sequence)


def _stack_features(board: Board) -> BlitzStackFeatures:
    heights: list[int] = []
    holes = 0
    covered_holes = 0
    invisible_cells = 0
    wells = 0
    for col in range(BOARD_COLS):
        first = None
        column_blocks = 0
        column_holes = 0
        for row in range(BOARD_ROWS):
            if board.grid[row][col]:
                column_blocks += 1
                if row < 20:
                    invisible_cells += 1
                if first is None:
                    first = row
            elif first is not None:
                column_holes += 1
        holes += column_holes
        covered_holes += column_holes * column_blocks
        heights.append(0 if first is None else BOARD_ROWS - first)
    for col, height in enumerate(heights):
        left = heights[col - 1] if col > 0 else BOARD_ROWS
        right = heights[col + 1] if col < BOARD_COLS - 1 else BOARD_ROWS
        if height + 2 <= left and height + 2 <= right:
            wells += min(left, right) - height
    return BlitzStackFeatures(
        holes=holes,
        covered_holes=covered_holes,
        aggregate_height=sum(heights),
        max_height=max(heights, default=0),
        bumpiness=sum(abs(left - right) for left, right in zip(heights, heights[1:])),
        invisible_cells=invisible_cells,
        wells=wells,
    )
