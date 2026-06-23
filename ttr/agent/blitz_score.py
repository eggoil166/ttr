from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

from ttr.board import Board, LockMetadata, SpinKind


@dataclass(frozen=True)
class BlitzScoreState:
    score: int = 0
    level: int = 1
    total_lines: int = 0
    combo: int = -1
    b2b: bool = False
    frames_elapsed: int = 0


@dataclass(frozen=True)
class BlitzLockScore:
    base_action: int
    b2b_bonus: int
    combo_bonus: int
    all_clear_bonus: int
    hard_drop_points: int
    soft_drop_points: int
    level: int

    @property
    def total(self) -> int:
        return (
            self.base_action
            + self.b2b_bonus
            + self.combo_bonus
            + self.all_clear_bonus
            + self.hard_drop_points
            + self.soft_drop_points
        )


LINE_CLEAR_BASE_POINTS: dict[int, int] = {
    0: 0,
    1: 100,
    2: 300,
    3: 500,
    4: 800,
}

SPIN_BASE_POINTS: dict[int, int] = {
    0: 400,
    1: 800,
    2: 1200,
    3: 1600,
    4: 2600,
}

MINI_SPIN_BASE_POINTS: dict[int, int] = {
    0: 100,
    1: 200,
    2: 400,
    3: 800,
    4: 1600,
}

ALL_CLEAR_BASE_POINTS = 3500

LEVEL_LINE_TOTALS: tuple[int, ...] = (
    0,
    3,
    8,
    15,
    24,
    35,
    48,
    63,
    80,
    99,
    120,
    144,
    170,
    198,
    228,
    260,
)
DOCUMENTED_LEVEL_LINE_LIMIT = LEVEL_LINE_TOTALS[-1]


def uses_inferred_level_extension(total_lines: int) -> bool:
    """Whether scoring depends on levels beyond the published BLITZ table."""
    return total_lines >= DOCUMENTED_LEVEL_LINE_LIMIT


def level_for_total_lines(total_lines: int) -> int:
    """Return the modeled BLITZ level reached after clearing `total_lines` lines.

    Thresholds through level 15 are published by the TETR.IO wiki. Higher
    thresholds extend the same 2.1-lines-per-level rule and require external
    replay or engine validation before being considered authoritative.
    """
    level = 1
    threshold = 0
    while True:
        threshold += ceil(2.1 * level - 1e-9)
        if total_lines < threshold:
            return level
        level += 1


def base_action_points(lines_cleared: int, spin_kind: SpinKind = SpinKind.NONE) -> int:
    if lines_cleared < 0 or lines_cleared > 4:
        raise ValueError(f"unsupported BLITZ line clear count {lines_cleared}")
    if spin_kind is SpinKind.FULL:
        return SPIN_BASE_POINTS[lines_cleared]
    if spin_kind is SpinKind.MINI:
        return MINI_SPIN_BASE_POINTS[lines_cleared]
    return LINE_CLEAR_BASE_POINTS[lines_cleared]


def is_difficult_clear(lines_cleared: int, spin_kind: SpinKind = SpinKind.NONE) -> bool:
    if lines_cleared <= 0:
        return False
    return lines_cleared == 4 or spin_kind in (SpinKind.FULL, SpinKind.MINI)


def score_lock(
    state: BlitzScoreState,
    *,
    lines_cleared: int,
    hard_drop_cells: int = 0,
    soft_drop_cells: int = 0,
    spin_kind: SpinKind = SpinKind.NONE,
    all_clear: bool = False,
    frames: int = 0,
) -> tuple[BlitzScoreState, BlitzLockScore]:
    """Score one locked piece under TETR.IO BLITZ solo scoring rules."""
    if hard_drop_cells < 0 or soft_drop_cells < 0 or frames < 0:
        raise ValueError("drop cells and frames must be non-negative")

    next_lines = state.total_lines + lines_cleared
    level = level_for_total_lines(next_lines)
    base = base_action_points(lines_cleared, spin_kind) * level

    difficult = is_difficult_clear(lines_cleared, spin_kind)
    b2b_bonus = base // 2 if difficult and state.b2b else 0

    if lines_cleared > 0:
        next_combo = state.combo + 1
    else:
        next_combo = -1
    combo_bonus = max(0, next_combo) * 50 * level

    all_clear_bonus = ALL_CLEAR_BASE_POINTS * level if all_clear else 0
    hard_drop_points = hard_drop_cells * 2
    soft_drop_points = soft_drop_cells

    lock_score = BlitzLockScore(
        base_action=base,
        b2b_bonus=b2b_bonus,
        combo_bonus=combo_bonus,
        all_clear_bonus=all_clear_bonus,
        hard_drop_points=hard_drop_points,
        soft_drop_points=soft_drop_points,
        level=level,
    )

    if difficult:
        next_b2b = True
    elif lines_cleared > 0:
        next_b2b = False
    else:
        next_b2b = state.b2b

    return (
        replace(
            state,
            score=state.score + lock_score.total,
            level=level_for_total_lines(next_lines),
            total_lines=next_lines,
            combo=next_combo,
            b2b=next_b2b,
            frames_elapsed=state.frames_elapsed + frames,
        ),
        lock_score,
    )


def score_lock_metadata(
    state: BlitzScoreState,
    metadata: LockMetadata,
    *,
    frames: int = 0,
) -> tuple[BlitzScoreState, BlitzLockScore]:
    return score_lock(
        state,
        lines_cleared=metadata.lines_cleared,
        hard_drop_cells=metadata.hard_drop_cells,
        soft_drop_cells=metadata.soft_drop_cells,
        spin_kind=metadata.spin_kind,
        all_clear=metadata.all_clear,
        frames=frames,
    )


def score_board_locks(board: Board) -> BlitzScoreState:
    state = BlitzScoreState()
    metadata_drop_points = 0
    for metadata in board.lock_metadata:
        state, lock_score = score_lock_metadata(state, metadata)
        metadata_drop_points += lock_score.hard_drop_points + lock_score.soft_drop_points
    if hasattr(board, "drop_score_points"):
        state = replace(
            state,
            score=state.score - metadata_drop_points + board.drop_score_points,
        )
    return state
