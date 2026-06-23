from __future__ import annotations

from dataclasses import dataclass

from ttr.board import BOARD_COLS, Board

from ..cost import DEFAULT_HANDLING, HandlingProfile, clone_board, replay_inputs
from ..input_planner import LegalLock, cached_legal_locks
from .oracle import _region_placement_masks
from .pc_solver import (
    PerfectClearPlan,
    occupied_cell_count,
    solve_visible_pc_completion,
)
from .visibility import (
    VISIBLE_PREVIEW_PIECES,
    possible_unseen_sequences,
    visible_blitz_state,
    visible_player_board,
)


@dataclass(frozen=True)
class SymbolicPcCandidate:
    lock: LegalLock
    total_locks: int
    total_lines: int
    searched_states: int
    searched_actions: int
    branch_count: int
    win_probability: float = 1.0
    exhausted: bool = False


@dataclass(frozen=True)
class _SolvedNode:
    lock: LegalLock
    branch_count: int


@dataclass
class _SearchContext:
    preview_pieces: int
    candidate_limit: int
    allow_hold: bool
    handling: HandlingProfile
    max_nodes: int
    max_states: int
    use_visible_completion: bool
    include_soft_drop: bool
    states: int = 0
    actions: int = 0
    exhausted: bool = False
    memo: dict[tuple, object | None] | None = None

    def __post_init__(self) -> None:
        if self.memo is None:
            self.memo = {}


def choose_symbolic_pc_lock(
    board: Board,
    *,
    max_locks: int = 10,
    candidate_limit: int = 24,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 2_000,
    max_states: int = 2_000,
    use_visible_completion: bool = False,
    min_probability: float = 1.0,
    include_soft_drop: bool = False,
) -> SymbolicPcCandidate | None:
    """Choose a visible-safe PC setup lock by branching on immediate reveals.

    This is a partial-observation AND/OR search. It never commits to an entire
    hidden tail. Instead, it tries one visible action and requires every
    possible newly revealed queue suffix to have a recursively winning visible
    continuation.
    """
    if max_locks <= 0 or candidate_limit <= 0 or max_states <= 0:
        return None
    visible = visible_player_board(board, preview_pieces=preview_pieces)
    goals = _pc_goals(visible, max_locks)
    if min_probability < 1.0:
        return _choose_expected_symbolic_pc_lock(
            visible,
            goals=goals,
            candidate_limit=candidate_limit,
            preview_pieces=preview_pieces,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=max_nodes,
            max_states=max_states,
            use_visible_completion=use_visible_completion,
            include_soft_drop=include_soft_drop,
            min_probability=min_probability,
        )
    for total_locks, total_lines in goals:
        context = _SearchContext(
            preview_pieces=preview_pieces,
            candidate_limit=candidate_limit,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=max_nodes,
            max_states=max_states,
            use_visible_completion=use_visible_completion,
            include_soft_drop=include_soft_drop,
        )
        solved = _solve_goal(
            visible,
            remaining_locks=total_locks,
            remaining_lines=total_lines,
            region_lines=total_lines,
            context=context,
        )
        if solved is None:
            continue
        return SymbolicPcCandidate(
            lock=solved.lock,
            total_locks=total_locks,
            total_lines=total_lines,
            searched_states=context.states,
            searched_actions=context.actions,
            branch_count=solved.branch_count,
            win_probability=1.0,
            exhausted=context.exhausted,
        )
    return None


def choose_shape_symbolic_pc_lock(
    board: Board,
    *,
    max_locks: int = 10,
    candidate_limit: int = 24,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 2_000,
    max_states: int = 2_000,
    min_probability: float = 1.0,
    include_soft_drop: bool = False,
) -> SymbolicPcCandidate | None:
    """Choose a legal lock using shape-level hidden-tail PC guarantees.

    The selected first lock is fully legal. Future branches are screened by the
    fast region shape solver; the live bot replans legally after each reveal.
    """
    if max_locks <= 0 or candidate_limit <= 0 or max_states <= 0:
        return None
    visible = visible_player_board(board, preview_pieces=preview_pieces)
    best: SymbolicPcCandidate | None = None
    for total_locks, total_lines in _pc_goals(visible, max_locks):
        context = _SearchContext(
            preview_pieces=preview_pieces,
            candidate_limit=candidate_limit,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=max_nodes,
            max_states=max_states,
            use_visible_completion=False,
            include_soft_drop=include_soft_drop,
        )
        if not _can_still_pc(
            visible,
            remaining_locks=total_locks,
            remaining_lines=total_lines,
            region_lines=total_lines,
        ):
            continue
        for lock in _candidate_locks(
            visible,
            remaining_locks=total_locks,
            remaining_lines=total_lines,
            region_lines=total_lines,
            context=context,
        ):
            if min_probability < 1.0:
                probability, branches = _expected_shape_lock_value(
                    visible,
                    lock,
                    remaining_locks=total_locks,
                    remaining_lines=total_lines,
                    region_lines=total_lines,
                    context=context,
                )
            else:
                probability, branches = _shape_lock_value(
                    visible,
                    lock,
                    remaining_locks=total_locks,
                    remaining_lines=total_lines,
                    region_lines=total_lines,
                    context=context,
                )
            if probability <= 0.0:
                continue
            candidate = SymbolicPcCandidate(
                lock=lock,
                total_locks=total_locks,
                total_lines=total_lines,
                searched_states=context.states,
                searched_actions=context.actions,
                branch_count=branches,
                win_probability=probability,
                exhausted=context.exhausted,
            )
            if best is None or _expected_candidate_rank(candidate) < _expected_candidate_rank(best):
                best = candidate
            if probability >= 1.0:
                return candidate
    if best is None or best.win_probability < min_probability:
        return None
    return best


def _choose_expected_symbolic_pc_lock(
    board: Board,
    *,
    goals: tuple[tuple[int, int], ...],
    candidate_limit: int,
    preview_pieces: int,
    allow_hold: bool,
    handling: HandlingProfile,
    max_nodes: int,
    max_states: int,
    use_visible_completion: bool,
    include_soft_drop: bool,
    min_probability: float,
) -> SymbolicPcCandidate | None:
    best: SymbolicPcCandidate | None = None
    for total_locks, total_lines in goals:
        context = _SearchContext(
            preview_pieces=preview_pieces,
            candidate_limit=candidate_limit,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=max_nodes,
            max_states=max_states,
            use_visible_completion=use_visible_completion,
            include_soft_drop=include_soft_drop,
        )
        if not _can_still_pc(
            board,
            remaining_locks=total_locks,
            remaining_lines=total_lines,
            region_lines=total_lines,
        ):
            continue
        for lock in _candidate_locks(
            board,
            remaining_locks=total_locks,
            remaining_lines=total_lines,
            region_lines=total_lines,
            context=context,
        ):
            probability, branches = _expected_lock_value(
                board,
                lock,
                remaining_locks=total_locks,
                remaining_lines=total_lines,
                region_lines=total_lines,
                context=context,
            )
            if probability <= 0.0:
                continue
            candidate = SymbolicPcCandidate(
                lock=lock,
                total_locks=total_locks,
                total_lines=total_lines,
                searched_states=context.states,
                searched_actions=context.actions,
                branch_count=branches,
                win_probability=probability,
                exhausted=context.exhausted,
            )
            if best is None or _expected_candidate_rank(candidate) < _expected_candidate_rank(best):
                best = candidate
            if probability >= 1.0:
                return candidate
    if best is None or best.win_probability < min_probability:
        return None
    return best


def _shape_lock_value(
    board: Board,
    lock: LegalLock,
    *,
    remaining_locks: int,
    remaining_lines: int,
    region_lines: int,
    context: _SearchContext,
) -> tuple[float, int]:
    context.actions += 1
    metadata = lock.board.lock_metadata[-1]
    next_remaining_lines = remaining_lines - metadata.lines_cleared
    if metadata.all_clear:
        return (1.0, 1) if next_remaining_lines == 0 else (0.0, 1)
    if remaining_locks <= 1 or next_remaining_lines <= 0:
        return (0.0, 1)
    tails = _immediate_reveal_tails(
        board,
        lock,
        preview_pieces=context.preview_pieces,
    )
    if not tails:
        return (0.0, 1)
    successes = 0
    branches = 0
    for tail in tails:
        after = _apply_lock_with_tail(
            board,
            lock,
            tail,
            preview_pieces=context.preview_pieces,
            handling=context.handling,
        )
        if after is None:
            branches += 1
            continue
        if not _can_still_pc(
            after,
            remaining_locks=remaining_locks - 1,
            remaining_lines=next_remaining_lines,
            region_lines=region_lines,
        ):
            branches += 1
            continue
        child = _solve_shape_goal(
            _shape_state_from_board(after, region_lines),
            remaining_locks=remaining_locks - 1,
            remaining_lines=next_remaining_lines,
            region_lines=region_lines,
            context=context,
        )
        if child is not None:
            successes += 1
            branches += child
        else:
            branches += 1
    return successes / len(tails), branches


def _expected_candidate_rank(candidate: SymbolicPcCandidate) -> tuple[float, int, int, int, tuple[str, ...]]:
    return (
        -candidate.win_probability,
        candidate.total_locks,
        candidate.lock.kappa,
        candidate.lock.frames,
        candidate.lock.input_sequence,
    )


def _expected_lock_value(
    board: Board,
    lock: LegalLock,
    *,
    remaining_locks: int,
    remaining_lines: int,
    region_lines: int,
    context: _SearchContext,
) -> tuple[float, int]:
    context.actions += 1
    metadata = lock.board.lock_metadata[-1]
    next_remaining_lines = remaining_lines - metadata.lines_cleared
    if metadata.all_clear:
        return (1.0, 1) if next_remaining_lines == 0 else (0.0, 1)
    if remaining_locks <= 1 or next_remaining_lines <= 0:
        return (0.0, 1)
    tails = _immediate_reveal_tails(
        board,
        lock,
        preview_pieces=context.preview_pieces,
    )
    if not tails:
        return (0.0, 1)
    total = 0.0
    branches = 0
    for tail in tails:
        after = _apply_lock_with_tail(
            board,
            lock,
            tail,
            preview_pieces=context.preview_pieces,
            handling=context.handling,
        )
        if after is None:
            branches += 1
            continue
        total += _expected_goal_value(
            after,
            remaining_locks=remaining_locks - 1,
            remaining_lines=next_remaining_lines,
            region_lines=region_lines,
            context=context,
        )
        branches += 1
    return total / len(tails), branches


def _expected_shape_lock_value(
    board: Board,
    lock: LegalLock,
    *,
    remaining_locks: int,
    remaining_lines: int,
    region_lines: int,
    context: _SearchContext,
) -> tuple[float, int]:
    context.actions += 1
    metadata = lock.board.lock_metadata[-1]
    next_remaining_lines = remaining_lines - metadata.lines_cleared
    if metadata.all_clear:
        return (1.0, 1) if next_remaining_lines == 0 else (0.0, 1)
    if remaining_locks <= 1 or next_remaining_lines <= 0:
        return (0.0, 1)
    tails = _immediate_reveal_tails(
        board,
        lock,
        preview_pieces=context.preview_pieces,
    )
    if not tails:
        return (0.0, 1)
    total = 0.0
    branches = 0
    for tail in tails:
        after = _apply_lock_with_tail(
            board,
            lock,
            tail,
            preview_pieces=context.preview_pieces,
            handling=context.handling,
        )
        if after is None or not _can_still_pc(
            after,
            remaining_locks=remaining_locks - 1,
            remaining_lines=next_remaining_lines,
            region_lines=region_lines,
        ):
            branches += 1
            continue
        total += _expected_shape_goal_value(
            _shape_state_from_board(after, region_lines),
            remaining_locks=remaining_locks - 1,
            remaining_lines=next_remaining_lines,
            region_lines=region_lines,
            context=context,
        )
        branches += 1
    return total / len(tails), branches


def _expected_shape_goal_value(
    state: _ShapeState,
    *,
    remaining_locks: int,
    remaining_lines: int,
    region_lines: int,
    context: _SearchContext,
) -> float:
    if state.mask == 0:
        return 1.0 if remaining_lines == 0 else 0.0
    if remaining_locks <= 0 or remaining_lines <= 0:
        return 0.0
    if context.states >= context.max_states:
        context.exhausted = True
        return 0.0
    if state.mask.bit_count() + remaining_locks * 4 != remaining_lines * BOARD_COLS:
        return 0.0

    key = (
        "shape-ev",
        state,
        remaining_locks,
        remaining_lines,
        region_lines,
    )
    assert context.memo is not None
    cached = context.memo.get(key)
    if isinstance(cached, float):
        return cached
    if key in context.memo:
        return 0.0
    context.states += 1

    best = 0.0
    for action in _shape_actions(
        state,
        remaining_locks=remaining_locks,
        remaining_lines=remaining_lines,
        region_lines=region_lines,
        context=context,
    ):
        tails = _shape_reveal_tails_for_action(
            state,
            action,
            preview_pieces=context.preview_pieces,
        )
        if not tails:
            continue
        total = 0.0
        for tail in tails:
            after = _apply_shape_action(state, action, tail, region_lines=region_lines)
            next_remaining_lines = remaining_lines - after.lines_cleared
            if after.mask == 0:
                total += 1.0 if next_remaining_lines == 0 else 0.0
                continue
            if remaining_locks <= 1 or next_remaining_lines <= 0:
                continue
            total += _expected_shape_goal_value(
                _ShapeState(
                    mask=after.mask,
                    current=after.current,
                    hold=after.hold,
                    queue=after.queue,
                    bag_index=after.bag_index,
                ),
                remaining_locks=remaining_locks - 1,
                remaining_lines=next_remaining_lines,
                region_lines=region_lines,
                context=context,
            )
        value = total / len(tails)
        if value > best:
            best = value
        if best >= 1.0:
            break
    context.memo[key] = best
    return best


def _expected_goal_value(
    board: Board,
    *,
    remaining_locks: int,
    remaining_lines: int,
    region_lines: int,
    context: _SearchContext,
) -> float:
    if remaining_locks <= 0 or remaining_lines <= 0:
        return 0.0
    if context.states >= context.max_states:
        context.exhausted = True
        return 0.0
    if not _can_still_pc(
        board,
        remaining_locks=remaining_locks,
        remaining_lines=remaining_lines,
        region_lines=region_lines,
    ):
        return 0.0
    key = (
        "ev",
        _visible_key(board, context.preview_pieces),
        remaining_locks,
        remaining_lines,
        region_lines,
    )
    assert context.memo is not None
    cached = context.memo.get(key)
    if isinstance(cached, float):
        return cached
    if key in context.memo:
        return 0.0
    context.states += 1
    best = 0.0
    for lock in _candidate_locks(
        board,
        remaining_locks=remaining_locks,
        remaining_lines=remaining_lines,
        region_lines=region_lines,
        context=context,
    ):
        value, _branches = _expected_lock_value(
            board,
            lock,
            remaining_locks=remaining_locks,
            remaining_lines=remaining_lines,
            region_lines=region_lines,
            context=context,
        )
        if value > best:
            best = value
        if best >= 1.0:
            break
    context.memo[key] = best
    return best


def _pc_goals(board: Board, max_locks: int) -> tuple[tuple[int, int], ...]:
    filled = occupied_cell_count(board)
    goals: list[tuple[int, int]] = []
    for locks in range(1, max_locks + 1):
        cells = filled + locks * 4
        if cells % BOARD_COLS:
            continue
        lines = cells // BOARD_COLS
        if 0 < lines <= 10:
            goals.append((locks, lines))
    return tuple(goals)


def _solve_goal(
    board: Board,
    *,
    remaining_locks: int,
    remaining_lines: int,
    region_lines: int,
    context: _SearchContext,
) -> _SolvedNode | None:
    if remaining_locks <= 0 or remaining_lines <= 0:
        return None
    if context.states >= context.max_states:
        context.exhausted = True
        return None
    if not _can_still_pc(
        board,
        remaining_locks=remaining_locks,
        remaining_lines=remaining_lines,
        region_lines=region_lines,
    ):
        return None

    key = (
        _visible_key(board, context.preview_pieces),
        remaining_locks,
        remaining_lines,
        region_lines,
    )
    assert context.memo is not None
    if key in context.memo:
        return context.memo[key]
    context.states += 1

    if context.use_visible_completion:
        visible_node = _visible_completion_node(
            board,
            remaining_locks=remaining_locks,
            remaining_lines=remaining_lines,
            context=context,
        )
        if visible_node is not None:
            context.memo[key] = visible_node
            return visible_node

    best_failed: _SolvedNode | None = None
    for lock in _candidate_locks(
        board,
        remaining_locks=remaining_locks,
        remaining_lines=remaining_lines,
        region_lines=region_lines,
        context=context,
    ):
        context.actions += 1
        metadata = lock.board.lock_metadata[-1]
        next_remaining_lines = remaining_lines - metadata.lines_cleared
        if metadata.all_clear:
            if next_remaining_lines == 0:
                solved = _SolvedNode(lock=lock, branch_count=1)
                context.memo[key] = solved
                return solved
            continue
        if remaining_locks <= 1 or next_remaining_lines <= 0:
            continue

        reveal_tails = _immediate_reveal_tails(
            board,
            lock,
            preview_pieces=context.preview_pieces,
        )
        if not reveal_tails:
            continue
        branch_count = 0
        solved_all = True
        for tail in reveal_tails:
            after = _apply_lock_with_tail(
                board,
                lock,
                tail,
                preview_pieces=context.preview_pieces,
                handling=context.handling,
            )
            if after is None:
                solved_all = False
                break
            child = _solve_goal(
                after,
                remaining_locks=remaining_locks - 1,
                remaining_lines=next_remaining_lines,
                region_lines=region_lines,
                context=context,
            )
            if child is None:
                solved_all = False
                break
            branch_count += child.branch_count
        if solved_all:
            solved = _SolvedNode(lock=lock, branch_count=max(1, branch_count))
            context.memo[key] = solved
            return solved
        best_failed = best_failed or _SolvedNode(lock=lock, branch_count=branch_count)

    context.memo[key] = None
    return best_failed if False else None


@dataclass(frozen=True)
class _ShapeState:
    mask: int
    current: str | None
    hold: str | None
    queue: tuple[str, ...]
    bag_index: int


@dataclass(frozen=True)
class _ShapeAction:
    kind: str
    piece: str
    placement: int
    after_mask: int
    lines_cleared: int
    consumed: int


@dataclass(frozen=True)
class _ShapeAfter:
    mask: int
    current: str | None
    hold: str | None
    queue: tuple[str, ...]
    bag_index: int
    lines_cleared: int


def _solve_shape_goal(
    state: _ShapeState,
    *,
    remaining_locks: int,
    remaining_lines: int,
    region_lines: int,
    context: _SearchContext,
) -> int | None:
    if remaining_locks <= 0 or remaining_lines <= 0:
        return None
    if state.mask == 0:
        return 1 if remaining_lines == 0 else None
    if context.states >= context.max_states:
        context.exhausted = True
        return None
    if state.mask.bit_count() + remaining_locks * 4 != remaining_lines * BOARD_COLS:
        return None

    key = (
        "shape",
        state,
        remaining_locks,
        remaining_lines,
        region_lines,
    )
    assert context.memo is not None
    cached = context.memo.get(key)
    if isinstance(cached, int):
        return cached
    if key in context.memo:
        return None
    context.states += 1

    for action in _shape_actions(
        state,
        remaining_locks=remaining_locks,
        remaining_lines=remaining_lines,
        region_lines=region_lines,
        context=context,
    ):
        context.actions += 1
        solved_all = True
        branch_count = 0
        tails = _shape_reveal_tails_for_action(
            state,
            action,
            preview_pieces=context.preview_pieces,
        )
        for tail in tails:
            after = _apply_shape_action(state, action, tail, region_lines=region_lines)
            next_remaining_lines = remaining_lines - after.lines_cleared
            if after.mask == 0:
                if next_remaining_lines == 0:
                    branch_count += 1
                    continue
                solved_all = False
                break
            if remaining_locks <= 1 or next_remaining_lines <= 0:
                solved_all = False
                break
            child = _solve_shape_goal(
                _ShapeState(
                    mask=after.mask,
                    current=after.current,
                    hold=after.hold,
                    queue=after.queue,
                    bag_index=after.bag_index,
                ),
                remaining_locks=remaining_locks - 1,
                remaining_lines=next_remaining_lines,
                region_lines=region_lines,
                context=context,
            )
            if child is None:
                solved_all = False
                break
            branch_count += child
        if solved_all:
            context.memo[key] = max(1, branch_count)
            return max(1, branch_count)

    context.memo[key] = None
    return None


def _shape_state_from_board(board: Board, region_lines: int) -> _ShapeState:
    start_row = 40 - region_lines
    mask = 0
    for row_index in range(start_row, 40):
        for col_index, cell in enumerate(board.grid[row_index]):
            if cell:
                mask |= 1 << ((row_index - start_row) * BOARD_COLS + col_index)
    return _ShapeState(
        mask=mask,
        current=None if board.current is None else board.current.piece,
        hold=board.hold,
        queue=tuple(board._queue[:VISIBLE_PREVIEW_PIECES]),
        bag_index=board.pieces_dealt % 7,
    )


def _shape_actions(
    state: _ShapeState,
    *,
    remaining_locks: int,
    remaining_lines: int,
    region_lines: int,
    context: _SearchContext,
) -> tuple[_ShapeAction, ...]:
    start_row = 40 - region_lines
    actions: list[_ShapeAction] = []
    for kind, piece, consumed in _shape_piece_choices(state, context.allow_hold):
        for placement in _region_placement_masks(piece, start_row):
            if placement & state.mask:
                continue
            after_mask, cleared = _clear_full_rows(state.mask | placement, region_lines)
            if cleared > remaining_lines:
                continue
            next_remaining_lines = remaining_lines - cleared
            if after_mask == 0:
                if next_remaining_lines == 0:
                    actions.append(
                        _ShapeAction(kind, piece, placement, after_mask, cleared, consumed)
                    )
                continue
            if remaining_locks <= 1 or next_remaining_lines <= 0:
                continue
            if after_mask.bit_count() + (remaining_locks - 1) * 4 != next_remaining_lines * BOARD_COLS:
                continue
            actions.append(
                _ShapeAction(kind, piece, placement, after_mask, cleared, consumed)
            )
    actions.sort(
        key=lambda action: (
            0 if action.after_mask == 0 else 1,
            0 if action.lines_cleared == 0 else 1,
            _shape_mask_rank(action.after_mask),
            action.kind,
            action.piece,
            action.placement,
        )
    )
    return tuple(actions[:context.candidate_limit])


def _shape_piece_choices(
    state: _ShapeState,
    allow_hold: bool,
) -> tuple[tuple[str, str, int], ...]:
    choices: list[tuple[str, str, int]] = []
    if state.current is not None and state.queue:
        choices.append(("current", state.current, 1))
    if not allow_hold or state.current is None:
        return tuple(choices)
    if state.hold is not None and state.queue:
        choices.append(("hold", state.hold, 1))
    elif state.hold is None and len(state.queue) >= 2:
        choices.append(("hold-empty", state.queue[0], 2))
    return tuple(choices)


def _shape_reveal_tails_for_action(
    state: _ShapeState,
    action: _ShapeAction,
    *,
    preview_pieces: int,
) -> tuple[tuple[str, ...], ...]:
    needed = preview_pieces - max(0, len(state.queue) - action.consumed)
    if needed <= 0:
        return ((),)
    return possible_unseen_sequences(
        visible_blitz_state_from_shape(state, preview_pieces),
        needed,
    )


def visible_blitz_state_from_shape(
    state: _ShapeState,
    preview_pieces: int,
):
    from .visibility import VisibleBlitzState

    return VisibleBlitzState(
        current=state.current,
        hold=state.hold,
        preview=state.queue[:preview_pieces],
        next_queue_bag_index=state.bag_index,
        pieces_dealt=state.bag_index,
    )


def _apply_shape_action(
    state: _ShapeState,
    action: _ShapeAction,
    tail: tuple[str, ...],
    *,
    region_lines: int,
) -> _ShapeAfter:
    queue = state.queue + tail
    if action.kind == "current":
        current = queue[0] if queue else None
        hold = state.hold
        next_queue = queue[1:]
    elif action.kind == "hold":
        current = queue[0] if queue else None
        hold = state.current
        next_queue = queue[1:]
    elif action.kind == "hold-empty":
        current = queue[1] if len(queue) > 1 else None
        hold = state.current
        next_queue = queue[2:]
    else:
        raise ValueError(f"unknown shape action kind {action.kind!r}")
    return _ShapeAfter(
        mask=action.after_mask,
        current=current,
        hold=hold,
        queue=next_queue[:VISIBLE_PREVIEW_PIECES],
        bag_index=(state.bag_index + action.consumed) % 7,
        lines_cleared=action.lines_cleared,
    )


def _clear_full_rows(mask: int, height: int) -> tuple[int, int]:
    full_rows = tuple(
        row
        for row in range(height)
        if mask & _row_mask(row) == _row_mask(row)
    )
    if not full_rows:
        return mask, 0
    full = set(full_rows)
    rows = [
        (mask >> (row * BOARD_COLS)) & ((1 << BOARD_COLS) - 1)
        for row in range(height)
        if row not in full
    ]
    rows = [0] * len(full_rows) + rows
    next_mask = 0
    for row, row_bits in enumerate(rows):
        next_mask |= row_bits << (row * BOARD_COLS)
    return next_mask, len(full_rows)


def _row_mask(row: int) -> int:
    return ((1 << BOARD_COLS) - 1) << (row * BOARD_COLS)


def _shape_mask_rank(mask: int) -> tuple[int, int, int]:
    if mask == 0:
        return (0, 0, 0)
    heights: list[int] = []
    holes = 0
    for col in range(BOARD_COLS):
        occupied = [row for row in range(10) if mask & (1 << (row * BOARD_COLS + col))]
        if not occupied:
            heights.append(0)
            continue
        top = min(occupied)
        heights.append(10 - top)
        holes += sum(
            1
            for row in range(top, 10)
            if not mask & (1 << (row * BOARD_COLS + col))
        )
    bumpiness = sum(abs(left - right) for left, right in zip(heights, heights[1:]))
    return (holes, max(heights, default=0), bumpiness)


def _visible_completion_node(
    board: Board,
    *,
    remaining_locks: int,
    remaining_lines: int,
    context: _SearchContext,
) -> _SolvedNode | None:
    plan = solve_visible_pc_completion(
        board,
        max_locks=remaining_locks,
        allow_hold=context.allow_hold,
        handling=context.handling,
        max_nodes=context.max_nodes,
        include_soft_drop=context.include_soft_drop,
    )
    if plan is None or plan.first_lock is None:
        return None
    if not _plan_fits_goal(
        plan,
        remaining_locks=remaining_locks,
        remaining_lines=remaining_lines,
    ):
        return None
    return _SolvedNode(lock=plan.first_lock, branch_count=1)


def _plan_fits_goal(
    plan: PerfectClearPlan,
    *,
    remaining_locks: int,
    remaining_lines: int,
) -> bool:
    if not plan.locks or len(plan.locks) > remaining_locks:
        return False
    if not plan.locks[-1].board.lock_metadata[-1].all_clear:
        return False
    cleared = sum(lock.board.lock_metadata[-1].lines_cleared for lock in plan.locks)
    return cleared == remaining_lines


def _candidate_locks(
    board: Board,
    *,
    remaining_locks: int,
    remaining_lines: int,
    region_lines: int,
    context: _SearchContext,
) -> tuple[LegalLock, ...]:
    locks: list[LegalLock] = []
    for lock in cached_legal_locks(
        board,
        allow_hold=context.allow_hold,
        handling=context.handling,
        include_soft_drop=context.include_soft_drop,
    ):
        metadata = lock.board.lock_metadata[-1]
        if metadata.lines_cleared > remaining_lines:
            continue
        if metadata.all_clear:
            locks.append(lock)
            continue
        if remaining_locks <= 1:
            continue
        if not _can_still_pc(
            lock.board,
            remaining_locks=remaining_locks - 1,
            remaining_lines=remaining_lines - metadata.lines_cleared,
            region_lines=region_lines,
        ):
            continue
        locks.append(lock)
    locks.sort(
        key=lambda lock: (
            0 if lock.board.lock_metadata[-1].all_clear else 1,
            0 if lock.lines_cleared == 0 else 1,
            lock.kappa,
            lock.frames,
            _placement_balance_rank(lock),
            lock.input_sequence,
        )
    )
    return _limited_diverse_locks(locks, context.candidate_limit)


def _can_still_pc(
    board: Board,
    *,
    remaining_locks: int,
    remaining_lines: int,
    region_lines: int,
) -> bool:
    if remaining_locks <= 0 or remaining_lines <= 0:
        return False
    if not _occupies_only_region(board, 40 - region_lines):
        return False
    filled = occupied_cell_count(board)
    return filled + remaining_locks * 4 == remaining_lines * BOARD_COLS


def _immediate_reveal_tails(
    board: Board,
    lock: LegalLock,
    *,
    preview_pieces: int,
) -> tuple[tuple[str, ...], ...]:
    needed = preview_pieces - len(lock.board._queue)
    if needed <= 0:
        return ((),)
    return possible_unseen_sequences(
        visible_blitz_state(board, preview_pieces=preview_pieces),
        needed,
    )


def _apply_lock_with_tail(
    board: Board,
    lock: LegalLock,
    tail: tuple[str, ...],
    *,
    preview_pieces: int,
    handling: HandlingProfile,
) -> Board | None:
    full = clone_board(board)
    full._queue.extend(tail)
    after = replay_inputs(full, lock.input_sequence, handling=handling)
    if len(after.lock_metadata) != len(board.lock_metadata) + 1:
        return None
    metadata = after.lock_metadata[-1]
    if (
        metadata.piece,
        metadata.rot,
        metadata.row,
        metadata.col,
        metadata.lines_cleared,
    ) != (
        lock.piece,
        lock.final_rot,
        lock.final_row,
        lock.final_col,
        lock.lines_cleared,
    ):
        return None
    return visible_player_board(after, preview_pieces=preview_pieces)


def _visible_key(board: Board, preview_pieces: int) -> tuple:
    current = None if board.current is None else board.current.piece
    return (
        tuple(tuple(bool(cell) for cell in row) for row in board.grid),
        current,
        board.hold,
        board.hold_used,
        tuple(board._queue[:preview_pieces]),
        board.pieces_dealt % 7,
    )


def _occupies_only_region(board: Board, start_row: int) -> bool:
    return all(not cell for row in board.grid[:start_row] for cell in row)


def _limited_diverse_locks(
    locks: list[LegalLock],
    limit: int,
) -> tuple[LegalLock, ...]:
    if limit <= 0:
        return ()
    if len(locks) <= limit:
        return tuple(locks)
    selected: list[LegalLock] = []
    seen: set[tuple[str, int, int, int, tuple[str, ...]]] = set()

    def add(lock: LegalLock) -> None:
        key = (
            lock.piece,
            lock.final_rot,
            lock.final_row,
            lock.final_col,
            lock.input_sequence,
        )
        if key in seen or len(selected) >= limit:
            return
        seen.add(key)
        selected.append(lock)

    cheap_budget = max(1, limit // 2)
    for lock in locks[:cheap_budget]:
        add(lock)
    for lock in sorted(
        locks,
        key=lambda lock: (
            _placement_edge_rank(lock),
            lock.kappa,
            lock.frames,
            lock.input_sequence,
        ),
    ):
        add(lock)
    for lock in locks:
        add(lock)
    return tuple(selected)


def _placement_balance_rank(lock: LegalLock) -> tuple[int, int]:
    cells = tuple(
        (row_index, col_index)
        for row_index, row in enumerate(lock.board.grid)
        for col_index, cell in enumerate(row)
        if cell
    )
    if not cells:
        return (0, 0)
    left_cells = sum(1 for _row, col in cells if col < BOARD_COLS // 2)
    right_cells = len(cells) - left_cells
    min_col = min(col for _row, col in cells)
    max_col = max(col for _row, col in cells)
    return (abs(left_cells - right_cells), BOARD_COLS - (max_col - min_col + 1))


def _placement_edge_rank(lock: LegalLock) -> tuple[int, int]:
    cells = tuple(
        (row_index, col_index)
        for row_index, row in enumerate(lock.board.grid)
        for col_index, cell in enumerate(row)
        if cell
    )
    if not cells:
        return (BOARD_COLS, 0)
    min_col = min(col for _row, col in cells)
    max_col = max(col for _row, col in cells)
    edge_distance = min(min_col, BOARD_COLS - 1 - max_col)
    width = max_col - min_col + 1
    return (edge_distance, -width)
