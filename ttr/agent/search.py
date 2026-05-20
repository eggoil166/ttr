from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from ttr.board import Board

from .cost import DEFAULT_HANDLING, HandlingProfile, board_grid_signature
from .heuristic import (
    DEFAULT_WEIGHTS,
    HeuristicWeights,
    eval_quad_stack,
    eval_sprint_any_clear,
    well_dirty_count,
)
from .input_planner import LegalLock, cached_legal_locks, legal_locks


@dataclass(order=True)
class _Prioritized:
    priority: float
    counter: int
    state: "_SearchState" = field(compare=False)


@dataclass(frozen=True)
class _SearchState:
    board: Board = field(compare=False)
    cost: int
    first_lock: LegalLock | None = field(compare=False)
    locks: tuple[LegalLock, ...] = field(compare=False, default=())


def _state_signature(board: Board) -> tuple:
    current = None
    if board.current is not None:
        current = (
            board.current.piece,
            board.current.rot,
            board.current.row,
            board.current.col,
        )
    return (
        board_grid_signature(board),
        current,
        board.hold,
        board.hold_used,
        tuple(board._queue),
        board.lines_cleared,
    )


def _lower_bound_remaining_quad_locks(lines: int) -> int:
    return max(0, (40 - lines + 3) // 4)


def _valid_quad_stack_lock(lock: LegalLock, well_col: int) -> bool:
    if lock.lines_cleared not in (0, 4):
        return False
    if lock.lines_cleared == 4:
        return True
    return well_dirty_count(lock.new_grid, well_col) == 0


def astar_40l_quad(
    board: Board,
    *,
    well_col: int = 9,
    max_expansions: int = 10_000,
    return_path: bool = False,
    weights: HeuristicWeights = DEFAULT_WEIGHTS,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> LegalLock | tuple[LegalLock, ...] | None:
    """A* over legal locks with the quad-only constraint.

    This returns the first lock of the best terminal path by default. If the
    search budget is exhausted, it returns the first lock from the best frontier
    state, which keeps it usable as a receding-horizon controller.
    """
    counter = 0
    root = _SearchState(board=board, cost=0, first_lock=None, locks=())
    frontier: list[_Prioritized] = [
        _Prioritized(_lower_bound_remaining_quad_locks(board.lines_cleared), counter, root)
    ]
    best_cost: dict[tuple, int] = {_state_signature(board): 0}
    best_frontier = root

    expansions = 0
    while frontier and expansions < max_expansions:
        item = heapq.heappop(frontier)
        state = item.state
        expansions += 1

        if state.board.lines_cleared >= 40:
            return state.locks if return_path else state.first_lock

        if state.first_lock is not None:
            best_frontier = state

        for lock in cached_legal_locks(state.board, allow_hold=allow_hold, handling=handling):
            if not _valid_quad_stack_lock(lock, well_col):
                continue
            if lock.lines_cleared == 0 and lock.board.lines_cleared >= 40:
                continue
            next_cost = state.cost + lock.kappa
            sig = _state_signature(lock.board)
            if next_cost >= best_cost.get(sig, 10**12):
                continue
            best_cost[sig] = next_cost
            first = state.first_lock or lock
            locks = state.locks + (lock,)
            h = _lower_bound_remaining_quad_locks(lock.board.lines_cleared)
            counter += 1
            heapq.heappush(
                frontier,
                _Prioritized(next_cost + h, counter, _SearchState(lock.board, next_cost, first, locks)),
            )

    if best_frontier.first_lock is None:
        locks = [
            lock
            for lock in cached_legal_locks(board, allow_hold=allow_hold, handling=handling)
            if _valid_quad_stack_lock(lock, well_col)
        ]
        if not locks:
            return None
        locks.sort(
            key=lambda lock: (
                -lock.lines_cleared,
                -eval_quad_stack(lock.new_grid, well_col, board.lines_cleared / 40, weights),
                lock.kappa,
            )
        )
        return (locks[0],) if return_path else locks[0]
    return best_frontier.locks if return_path else best_frontier.first_lock


def beam_search_baseline(
    board: Board,
    *,
    well_col: int = 9,
    depth: int = 3,
    width: int = 100,
    weights: HeuristicWeights = DEFAULT_WEIGHTS,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> LegalLock | None:
    """Fast non-optimal receding-horizon baseline over `LegalLock` records."""
    beam: list[tuple[Board, int, LegalLock | None]] = [(board, 0, None)]
    for _ in range(depth):
        candidates: list[tuple[float, Board, int, LegalLock]] = []
        for b, cost, first in beam:
            for lock in cached_legal_locks(b, allow_hold=allow_hold, handling=handling):
                if not _valid_quad_stack_lock(lock, well_col):
                    continue
                first_lock = first or lock
                progress = min(1.0, lock.board.lines_cleared / 40)
                score = (
                    eval_quad_stack(lock.new_grid, well_col, progress, weights)
                    - cost
                    - lock.kappa
                )
                candidates.append((score, lock.board, cost + lock.kappa, first_lock))
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = [(b, c, f) for _, b, c, f in candidates[:width]]
    return beam[0][2] if beam and beam[0][2] is not None else None


def beam_search_40l_any(
    board: Board,
    *,
    depth: int = 2,
    width: int = 80,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> LegalLock | None:
    """Completion-first 40L policy that allows any line-clear size.

    Ranking is intentionally aligned with the project metric: finish 40 lines,
    then fewer pieces, fewer keypresses, fewer frames, while using board quality
    only to break ties and avoid topout.
    """
    beam: list[tuple[Board, int, int, int, LegalLock | None]] = [(board, 0, 0, 0, None)]
    for _ in range(depth):
        candidates: list[tuple[float, Board, int, int, int, LegalLock]] = []
        for b, pieces, kappa, frames, first in beam:
            for lock in cached_legal_locks(b, allow_hold=allow_hold, handling=handling):
                if lock.lines_cleared < 0:
                    continue
                first_lock = first or lock
                next_pieces = pieces + 1
                next_kappa = kappa + lock.kappa
                next_frames = frames + lock.frames
                total_lines = min(40, lock.board.lines_cleared)
                remaining = max(0, 40 - total_lines)
                score = (
                    total_lines * 10_000
                    - remaining * 2_000
                    - next_pieces * 80
                    - next_kappa * 6
                    - next_frames * 0.8
                    + lock.lines_cleared * 1_500
                    + eval_sprint_any_clear(lock.new_grid)
                )
                candidates.append((score, lock.board, next_pieces, next_kappa, next_frames, first_lock))
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = [(b, p, k, f, first) for _, b, p, k, f, first in candidates[:width]]
    return beam[0][4] if beam and beam[0][4] is not None else None
