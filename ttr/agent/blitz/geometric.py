from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ttr.board import BOARD_COLS, BOARD_ROWS, CELLS, Board

from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock, cached_legal_locks
from .visibility import (
    VISIBLE_PREVIEW_PIECES,
    sampled_possible_unseen_sequences,
    visible_blitz_state,
    visible_player_board,
)


@dataclass(frozen=True)
class GeometryPcCandidate:
    lock: LegalLock
    total_locks: int
    total_lines: int
    tested_tails: int
    successful_tails: int
    searched_states: int
    exhausted: bool = False

    @property
    def win_probability(self) -> float:
        if self.tested_tails <= 0:
            return 0.0
        return self.successful_tails / self.tested_tails


@dataclass(frozen=True)
class _Placement:
    piece: str
    rot: int
    row: int
    col: int
    mask: int


@dataclass(frozen=True)
class _GeoState:
    mask: int
    current: str | None
    hold: str | None
    queue: tuple[str, ...]


@dataclass
class _GeoContext:
    region_lines: int
    max_states: int
    states: int = 0
    exhausted: bool = False
    memo: dict[tuple[_GeoState, int], bool] | None = None

    def __post_init__(self) -> None:
        if self.memo is None:
            self.memo = {}


def choose_geometric_pc_lock(
    board: Board,
    *,
    max_locks: int = 10,
    candidate_limit: int = 12,
    tail_limit: int | None = 8,
    min_probability: float = 0.0,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_states: int = 200,
) -> GeometryPcCandidate | None:
    """Choose a legal first lock by geometric PC coverage over hidden tails.

    This selector searches only the compact bottom-region occupancy mask after
    the first legal lock. It deliberately avoids generating legal input paths
    inside hidden-tail branches; the input planner is used once, for the
    selected first move.
    """
    if (
        max_locks <= 0
        or candidate_limit <= 0
        or max_states <= 0
        or board.current is None
    ):
        return None

    visible = visible_player_board(board, preview_pieces=preview_pieces)
    filled = _occupied_count(visible)
    if filled % 2:
        return None

    best: GeometryPcCandidate | None = None
    for remaining_locks, remaining_lines in _pc_goals(filled, max_locks):
        start_mask = _region_mask(visible, remaining_lines)
        if start_mask is None:
            continue
        if start_mask.bit_count() + remaining_locks * 4 != remaining_lines * BOARD_COLS:
            continue

        state = visible_blitz_state(visible, preview_pieces=preview_pieces)
        queue_needed = max(0, remaining_locks + 1 - len(visible._queue))
        tails = sampled_possible_unseen_sequences(state, queue_needed, tail_limit)
        if not tails:
            continue

        candidates = _candidate_first_locks(
            visible,
            region_lines=remaining_lines,
            remaining_locks=remaining_locks,
            remaining_lines=remaining_lines,
            allow_hold=allow_hold,
            handling=handling,
            limit=candidate_limit,
        )
        for lock in candidates:
            metadata = lock.board.lock_metadata[-1]
            next_remaining_lines = remaining_lines - metadata.lines_cleared
            if metadata.all_clear:
                successful = len(tails) if next_remaining_lines == 0 else 0
                context = _GeoContext(remaining_lines, max_states)
            else:
                context = _GeoContext(remaining_lines, max_states)
                successful = 0
                for tail in tails:
                    after = _state_after_first_lock(
                        visible,
                        lock,
                        tail,
                        region_lines=remaining_lines,
                        remaining_locks=remaining_locks - 1,
                        remaining_lines=next_remaining_lines,
                    )
                    if after is None:
                        continue
                    if _has_geometry_completion(
                        after,
                        remaining_locks - 1,
                        next_remaining_lines,
                        context,
                    ):
                        successful += 1
                    if context.exhausted:
                        break
            if successful <= 0:
                continue
            candidate = GeometryPcCandidate(
                lock=lock,
                total_locks=remaining_locks,
                total_lines=remaining_lines,
                tested_tails=len(tails),
                successful_tails=successful,
                searched_states=context.states,
                exhausted=context.exhausted,
            )
            if best is None or _candidate_rank(candidate) < _candidate_rank(best):
                best = candidate
            if candidate.win_probability >= 1.0 and not candidate.exhausted:
                break

    if best is None or best.win_probability < min_probability:
        return None
    return best


def _candidate_rank(candidate: GeometryPcCandidate) -> tuple[float, int, int, int, tuple[str, ...]]:
    lock = candidate.lock
    return (
        -candidate.win_probability,
        1 if candidate.exhausted else 0,
        candidate.total_locks,
        lock.kappa,
        lock.frames,
        lock.input_sequence,
    )


def _candidate_first_locks(
    board: Board,
    *,
    region_lines: int,
    remaining_locks: int,
    remaining_lines: int,
    allow_hold: bool,
    handling: HandlingProfile,
    limit: int,
) -> tuple[LegalLock, ...]:
    locks: list[LegalLock] = []
    for lock in cached_legal_locks(
        board,
        allow_hold=allow_hold,
        handling=handling,
        include_soft_drop=False,
    ):
        metadata = lock.board.lock_metadata[-1]
        next_remaining_lines = remaining_lines - metadata.lines_cleared
        if next_remaining_lines < 0:
            continue
        mask = _region_mask(lock.board, region_lines)
        if mask is None:
            continue
        if metadata.all_clear:
            if next_remaining_lines == 0:
                locks.append(lock)
            continue
        if remaining_locks <= 1:
            continue
        if mask.bit_count() + (remaining_locks - 1) * 4 != next_remaining_lines * BOARD_COLS:
            continue
        locks.append(lock)

    locks.sort(
        key=lambda lock: (
            0 if lock.board.lock_metadata[-1].all_clear else 1,
            _mask_rank(_region_mask(lock.board, region_lines) or 0, region_lines),
            lock.kappa,
            lock.frames,
            lock.input_sequence,
        )
    )
    return tuple(locks[:limit])


def _state_after_first_lock(
    board: Board,
    lock: LegalLock,
    tail: tuple[str, ...],
    *,
    region_lines: int,
    remaining_locks: int,
    remaining_lines: int,
) -> _GeoState | None:
    mask = _region_mask(lock.board, region_lines)
    if mask is None:
        return None
    if remaining_locks == 0:
        return _GeoState(mask, None, lock.board.hold, ())
    if mask == 0 and remaining_lines == 0:
        return _GeoState(mask, None, lock.board.hold, ())
    if mask.bit_count() + remaining_locks * 4 != remaining_lines * BOARD_COLS:
        return None

    consumed = len(board._queue) - len(lock.board._queue)
    if consumed < 0:
        return None
    full_queue = tuple(board._queue) + tail
    after_queue = full_queue[consumed:]
    current = None if lock.board.current is None else lock.board.current.piece
    return _GeoState(
        mask=mask,
        current=current,
        hold=lock.board.hold,
        queue=after_queue[: remaining_locks + 1],
    )


def _has_geometry_completion(
    state: _GeoState,
    remaining_locks: int,
    remaining_lines: int,
    context: _GeoContext,
) -> bool:
    region_lines = context.region_lines
    if state.mask == 0 and remaining_lines == 0:
        return True
    if remaining_locks == 0:
        return False
    if state.current is None:
        return False
    if context.states >= context.max_states:
        context.exhausted = True
        return False
    if remaining_lines <= 0:
        return False
    if state.mask.bit_count() + remaining_locks * 4 != remaining_lines * BOARD_COLS:
        return False
    key = (
        _GeoState(
            state.mask,
            state.current,
            state.hold,
            state.queue[: remaining_locks + 1],
        ),
        remaining_locks,
        remaining_lines,
    )
    assert context.memo is not None
    cached = context.memo.get(key)
    if cached is not None:
        return cached
    context.states += 1

    relaxed = _relaxed_available(state, remaining_locks)
    if len(relaxed) < remaining_locks:
        context.memo[key] = False
        return False

    for piece, next_current, next_hold, next_queue in _piece_choices(state):
        for placement in _placements(piece, region_lines):
            if placement.mask & state.mask:
                continue
            if not _grounded(placement.mask, state.mask, region_lines):
                continue
            after_mask, cleared = _clear_full_rows(state.mask | placement.mask, region_lines)
            if cleared > remaining_lines:
                continue
            next_remaining_lines = remaining_lines - cleared
            if after_mask == 0 and next_remaining_lines == 0:
                context.memo[key] = True
                return True
            if remaining_locks <= 1:
                continue
            if after_mask.bit_count() + (remaining_locks - 1) * 4 != next_remaining_lines * BOARD_COLS:
                continue
            if _has_geometry_completion(
                _GeoState(
                    mask=after_mask,
                    current=next_current,
                    hold=next_hold,
                    queue=next_queue[:remaining_locks],
                ),
                remaining_locks - 1,
                next_remaining_lines,
                context,
            ):
                context.memo[key] = True
                return True
    context.memo[key] = False
    return False


def _piece_choices(
    state: _GeoState,
) -> tuple[tuple[str, str | None, str | None, tuple[str, ...]], ...]:
    if state.current is None:
        return ()
    choices: list[tuple[str, str | None, str | None, tuple[str, ...]]] = []
    if state.queue:
        choices.append((state.current, state.queue[0], state.hold, state.queue[1:]))
    if state.hold is not None and state.queue:
        choices.append((state.hold, state.queue[0], state.current, state.queue[1:]))
    elif state.hold is None and len(state.queue) >= 2:
        choices.append((state.queue[0], state.queue[1], state.current, state.queue[2:]))
    return tuple(choices)


def _relaxed_available(state: _GeoState, needed: int) -> tuple[str, ...]:
    pieces: list[str] = []
    if state.current is not None:
        pieces.append(state.current)
    if state.hold is not None:
        pieces.append(state.hold)
    pieces.extend(state.queue[:needed])
    return tuple(pieces)


def _pc_goals(filled: int, max_locks: int) -> tuple[tuple[int, int], ...]:
    goals: list[tuple[int, int]] = []
    for locks in range(1, max_locks + 1):
        cells = filled + locks * 4
        if cells % BOARD_COLS:
            continue
        lines = cells // BOARD_COLS
        if 0 < lines <= 4:
            goals.append((locks, lines))
    return tuple(goals)


@lru_cache(maxsize=256)
def _placements(piece: str, region_lines: int) -> tuple[_Placement, ...]:
    start_row = BOARD_ROWS - region_lines
    placements: dict[tuple[int, int, int], _Placement] = {}
    for rot in range(4):
        for row in range(start_row, BOARD_ROWS):
            for col in range(BOARD_COLS):
                cells = tuple((row + dr, col + dc) for dr, dc in CELLS[piece][rot])
                if not all(
                    start_row <= cell_row < BOARD_ROWS
                    and 0 <= cell_col < BOARD_COLS
                    for cell_row, cell_col in cells
                ):
                    continue
                mask = 0
                for cell_row, cell_col in cells:
                    mask |= 1 << ((cell_row - start_row) * BOARD_COLS + cell_col)
                placements.setdefault((rot, row, col), _Placement(piece, rot, row, col, mask))
    return tuple(
        sorted(
            placements.values(),
            key=lambda placement: (
                _mask_rank(placement.mask, region_lines),
                placement.rot,
                placement.row,
                placement.col,
            ),
        )
    )


@lru_cache(maxsize=8_192)
def _placements_covering_first_missing(
    piece: str,
    missing: int,
    region_lines: int,
) -> tuple[_Placement, ...]:
    first_bit = missing & -missing
    return tuple(
        placement
        for placement in _placements(piece, region_lines)
        if placement.mask & first_bit and placement.mask & missing == placement.mask
    )


@lru_cache(maxsize=200_000)
def _can_tile_missing(
    missing: int,
    remaining_pieces: tuple[str, ...],
    needed: int,
    region_lines: int,
) -> bool:
    if needed == 0:
        return missing == 0
    if missing.bit_count() != needed * 4 or len(remaining_pieces) < needed:
        return False
    first_bit = missing & -missing
    previous_piece = None
    for index, piece in enumerate(remaining_pieces):
        if piece == previous_piece:
            continue
        previous_piece = piece
        after_pieces = remaining_pieces[:index] + remaining_pieces[index + 1:]
        for placement in _placements(piece, region_lines):
            if (
                placement.mask & first_bit
                and placement.mask & missing == placement.mask
                and _can_tile_missing(
                    missing ^ placement.mask,
                    after_pieces,
                    needed - 1,
                    region_lines,
                )
            ):
                return True
    return False


def _region_mask(board: Board, region_lines: int) -> int | None:
    start_row = BOARD_ROWS - region_lines
    mask = 0
    for row, values in enumerate(board.grid):
        for col, piece in enumerate(values):
            if not piece:
                continue
            if row < start_row:
                return None
            mask |= 1 << ((row - start_row) * BOARD_COLS + col)
    return mask


def _occupied_count(board: Board) -> int:
    return sum(1 for row in board.grid for cell in row if cell)


def _target_mask(region_lines: int) -> int:
    return (1 << (region_lines * BOARD_COLS)) - 1


def _row_mask(row: int) -> int:
    return ((1 << BOARD_COLS) - 1) << (row * BOARD_COLS)


def _has_full_row(mask: int, region_lines: int) -> bool:
    return any(
        mask & _row_mask(row) == _row_mask(row)
        for row in range(region_lines)
    )


def _clear_full_rows(mask: int, region_lines: int) -> tuple[int, int]:
    full_rows = tuple(
        row
        for row in range(region_lines)
        if mask & _row_mask(row) == _row_mask(row)
    )
    if not full_rows:
        return mask, 0
    full = set(full_rows)
    rows = [
        (mask >> (row * BOARD_COLS)) & ((1 << BOARD_COLS) - 1)
        for row in range(region_lines)
        if row not in full
    ]
    rows = [0] * len(full_rows) + rows
    next_mask = 0
    for row, row_bits in enumerate(rows):
        next_mask |= row_bits << (row * BOARD_COLS)
    return next_mask, len(full_rows)


def _grounded(piece_mask: int, occupied_mask: int, region_lines: int) -> bool:
    for row in range(region_lines):
        for col in range(BOARD_COLS):
            bit = 1 << (row * BOARD_COLS + col)
            if not piece_mask & bit:
                continue
            if row == region_lines - 1:
                return True
            below = 1 << ((row + 1) * BOARD_COLS + col)
            if occupied_mask & below and not piece_mask & below:
                return True
    return False


def _mask_rank(mask: int, region_lines: int) -> tuple[int, int, int]:
    heights: list[int] = []
    holes = 0
    for col in range(BOARD_COLS):
        occupied_rows = [
            row
            for row in range(region_lines)
            if mask & (1 << (row * BOARD_COLS + col))
        ]
        if not occupied_rows:
            heights.append(0)
            continue
        top = min(occupied_rows)
        heights.append(region_lines - top)
        holes += sum(
            1
            for row in range(top, region_lines)
            if not mask & (1 << (row * BOARD_COLS + col))
        )
    bumpiness = sum(abs(left - right) for left, right in zip(heights, heights[1:]))
    return (holes, max(heights, default=0), bumpiness)
