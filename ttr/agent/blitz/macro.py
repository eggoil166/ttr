from __future__ import annotations

from dataclasses import dataclass

from ttr.board import Board

from ..cost import DEFAULT_HANDLING, HandlingProfile, clone_board, replay_inputs
from ..input_planner import LegalLock
from .patterns import (
    PcRoute,
    PcTransitionLibrary,
    _locks_since_all_clear,
    _route_observation,
    _target_lock,
)
from .visibility import (
    VISIBLE_PREVIEW_PIECES,
    possible_unseen_sequences,
    sampled_possible_unseen_sequences,
    visible_blitz_state,
    visible_player_board,
)


@dataclass(frozen=True)
class RouteMacroCandidate:
    lock: LegalLock
    probability: float
    support_count: int
    searched_states: int
    searched_actions: int
    branch_count: int
    route_names: tuple[str, ...]
    loop_probability: float = 0.0
    route: PcRoute | None = None

    def expected_value(self, loop_weight: float) -> float:
        return self.probability + loop_weight * self.loop_probability


@dataclass(frozen=True)
class _MacroAction:
    lock: LegalLock
    routes: tuple[PcRoute, ...]

    @property
    def support_count(self) -> int:
        return len(self.routes)

    @property
    def route_names(self) -> tuple[str, ...]:
        return tuple(route.name for route in self.routes)


@dataclass
class _MacroContext:
    library: PcTransitionLibrary
    max_locks: int
    candidate_limit: int
    preview_pieces: int
    allow_hold: bool
    handling: HandlingProfile
    max_states: int
    include_phase_routes: bool
    tail_limit: int | None
    loop_weight: float = 0.0
    loop_tail_limit: int | None = 420
    states: int = 0
    actions: int = 0
    branches: int = 0
    memo: dict[tuple, float] | None = None
    loop_memo: dict[tuple, float] | None = None

    def __post_init__(self) -> None:
        if self.memo is None:
            self.memo = {}
        if self.loop_memo is None:
            self.loop_memo = {}


def choose_route_macro_pc_lock(
    board: Board,
    library: PcTransitionLibrary,
    *,
    max_locks: int = 10,
    candidate_limit: int = 32,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
    min_probability: float = 1.0,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_states: int = 2_000,
    include_phase_routes: bool = True,
    tail_limit: int | None = 2_520,
    loop_weight: float = 0.0,
    loop_tail_limit: int | None = 420,
) -> RouteMacroCandidate | None:
    ranked = rank_route_macro_pc_locks(
        board,
        library,
        max_locks=max_locks,
        candidate_limit=candidate_limit,
        preview_pieces=preview_pieces,
        allow_hold=allow_hold,
        handling=handling,
        max_states=max_states,
        include_phase_routes=include_phase_routes,
        tail_limit=tail_limit,
        loop_weight=loop_weight,
        loop_tail_limit=loop_tail_limit,
    )
    if not ranked:
        return None
    best = ranked[0]
    if best.probability < min_probability:
        return None
    return best


def rank_route_macro_pc_locks(
    board: Board,
    library: PcTransitionLibrary,
    *,
    max_locks: int = 10,
    candidate_limit: int = 32,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_states: int = 2_000,
    include_phase_routes: bool = True,
    tail_limit: int | None = 2_520,
    loop_weight: float = 0.0,
    loop_tail_limit: int | None = 420,
) -> tuple[RouteMacroCandidate, ...]:
    if max_locks <= 0 or candidate_limit <= 0 or max_states <= 0:
        return ()
    visible = visible_player_board(board, preview_pieces=preview_pieces)
    context = _MacroContext(
        library=library,
        max_locks=max_locks,
        candidate_limit=candidate_limit,
        preview_pieces=preview_pieces,
        allow_hold=allow_hold,
        handling=handling,
        max_states=max_states,
        include_phase_routes=include_phase_routes,
        tail_limit=tail_limit,
        loop_weight=loop_weight,
        loop_tail_limit=loop_tail_limit,
    )
    results: list[RouteMacroCandidate] = []
    for action in _macro_actions(visible, remaining_locks=max_locks, context=context):
        probability, loop_probability, route = _direct_action_probabilities(
            visible,
            action,
            context=context,
        )
        if probability <= 0.0:
            continue
        results.append(
            RouteMacroCandidate(
                lock=action.lock,
                probability=probability,
                support_count=action.support_count,
                searched_states=context.states,
                searched_actions=context.actions,
                branch_count=context.branches,
                route_names=action.route_names,
                loop_probability=loop_probability,
                route=route,
            )
        )
    results.sort(
        key=lambda candidate: (
            -candidate.expected_value(loop_weight),
            -candidate.probability,
            -candidate.loop_probability,
            -candidate.support_count,
            candidate.lock.kappa,
            candidate.lock.frames,
            candidate.lock.input_sequence,
        )
    )
    return tuple(results)


def _best_probability(
    board: Board,
    *,
    remaining_locks: int,
    context: _MacroContext,
) -> float:
    if remaining_locks <= 0:
        return 0.0
    if board.lock_metadata and board.lock_metadata[-1].all_clear:
        return 1.0
    if context.states >= context.max_states:
        return 0.0
    key = (_visible_key(board, context.preview_pieces), remaining_locks)
    assert context.memo is not None
    cached = context.memo.get(key)
    if cached is not None:
        return cached
    context.states += 1
    best = 0.0
    for action in _macro_actions(board, remaining_locks=remaining_locks, context=context):
        value = _action_probability(
            board,
            action,
            remaining_locks=remaining_locks,
            context=context,
        )
        if value > best:
            best = value
        if best >= 1.0:
            break
    context.memo[key] = best
    return best


def _action_probability(
    board: Board,
    action: _MacroAction,
    *,
    remaining_locks: int,
    context: _MacroContext,
) -> float:
    context.actions += 1
    if action.lock.board.lock_metadata[-1].all_clear:
        return 1.0
    if remaining_locks <= 1:
        return 0.0
    tails = _immediate_reveal_tails(
        board,
        action.lock,
        preview_pieces=context.preview_pieces,
    )
    if not tails:
        return 0.0
    total = 0.0
    for tail in tails:
        context.branches += 1
        after = _apply_lock_with_tail(
            board,
            action.lock,
            tail,
            preview_pieces=context.preview_pieces,
            handling=context.handling,
        )
        if after is None:
            continue
        total += _best_probability(
            after,
            remaining_locks=remaining_locks - 1,
            context=context,
        )
    return total / len(tails)


def _direct_action_probability(
    board: Board,
    action: _MacroAction,
    *,
    context: _MacroContext,
) -> float:
    return _direct_action_probabilities(board, action, context=context)[0]


def _direct_action_probabilities(
    board: Board,
    action: _MacroAction,
    *,
    context: _MacroContext,
) -> tuple[float, float, PcRoute | None]:
    best = 0.0
    best_loop = 0.0
    best_score = 0.0
    best_route: PcRoute | None = None
    for route in action.routes:
        probability, loop_probability = _direct_route_probabilities(
            board,
            route,
            context=context,
        )
        score = probability + context.loop_weight * loop_probability
        if score > best_score:
            best_score = score
            best = probability
            best_loop = loop_probability
            best_route = route
        if best >= 1.0 and (context.loop_weight <= 0.0 or best_loop >= 1.0):
            break
    return best, best_loop, best_route


def _direct_route_probability(
    board: Board,
    route: PcRoute,
    *,
    context: _MacroContext,
) -> float:
    return _direct_route_probabilities(board, route, context=context)[0]


def _direct_route_probabilities(
    board: Board,
    route: PcRoute,
    *,
    context: _MacroContext,
) -> tuple[float, float]:
    completed = _locks_since_all_clear(board)
    prefix_len = len(completed)
    if prefix_len >= len(route.targets):
        return 0.0, 0.0
    if len(route.targets) - prefix_len > context.max_locks:
        return 0.0, 0.0
    if completed:
        route_prefix = tuple(
            (
                target.piece,
                target.rot,
                target.row,
                target.col,
                target.cleared,
            )
            for target in route.targets[:prefix_len]
        )
        if route_prefix != completed:
            return 0.0, 0.0
    tails = _sampled_route_tails(
        board,
        route,
        prefix_len=prefix_len,
        context=context,
        tail_limit=context.tail_limit,
    )
    if not tails:
        return 0.0, 0.0
    successes = 0
    loop_total = 0.0
    for tail in tails:
        context.branches += 1
        if _route_piece_sequence_compatible(
            board,
            route,
            tail,
            prefix_len=prefix_len,
        ):
            successes += 1
            if context.loop_weight > 0.0:
                after = _route_succeeds_board_with_tail(
                    board,
                    route,
                    tail,
                    prefix_len=prefix_len,
                    context=context,
                )
                if after is not None:
                    loop_total += _boundary_continuation_probability(after, context)
    return successes / len(tails), loop_total / len(tails)


def _direct_route_piece_probability(
    board: Board,
    route: PcRoute,
    *,
    context: _MacroContext,
    tail_limit: int | None,
) -> float:
    completed = _locks_since_all_clear(board)
    prefix_len = len(completed)
    if prefix_len >= len(route.targets):
        return 0.0
    if len(route.targets) - prefix_len > context.max_locks:
        return 0.0
    if completed:
        route_prefix = tuple(
            (
                target.piece,
                target.rot,
                target.row,
                target.col,
                target.cleared,
            )
            for target in route.targets[:prefix_len]
        )
        if route_prefix != completed:
            return 0.0
    tails = _sampled_route_tails(
        board,
        route,
        prefix_len=prefix_len,
        context=context,
        tail_limit=tail_limit,
    )
    if not tails:
        return 0.0
    successes = 0
    for tail in tails:
        if _route_piece_sequence_compatible(
            board,
            route,
            tail,
            prefix_len=prefix_len,
        ):
            successes += 1
    return successes / len(tails)


def _sampled_route_tails(
    board: Board,
    route: PcRoute,
    *,
    prefix_len: int,
    context: _MacroContext,
    tail_limit: int | None,
) -> tuple[tuple[str, ...], ...]:
    tail_length = _minimum_tail_length_for_route(board, len(route.targets) - prefix_len)
    return sampled_possible_unseen_sequences(
        visible_blitz_state(board, preview_pieces=context.preview_pieces),
        tail_length,
        tail_limit,
    )


def _route_succeeds_board_with_tail(
    board: Board,
    route: PcRoute,
    tail: tuple[str, ...],
    *,
    prefix_len: int,
    context: _MacroContext,
) -> Board | None:
    current = clone_board(board)
    current._queue.extend(tail)
    for target in route.targets[prefix_len:]:
        lock = _target_lock(
            current,
            target,
            allow_hold=context.allow_hold,
            handling=context.handling,
        )
        context.actions += 1
        if lock is None:
            return None
        current = lock.board
    if current.lock_metadata and current.lock_metadata[-1].all_clear:
        return visible_player_board(current, preview_pieces=context.preview_pieces)
    return None


def _boundary_continuation_probability(
    board: Board,
    context: _MacroContext,
) -> float:
    key = ("loop", _visible_key(board, context.preview_pieces), context.max_locks)
    assert context.loop_memo is not None
    cached = context.loop_memo.get(key)
    if cached is not None:
        return cached
    if not (board.lock_metadata and board.lock_metadata[-1].all_clear):
        context.loop_memo[key] = 0.0
        return 0.0
    best = 0.0
    for action in _macro_actions(board, remaining_locks=context.max_locks, context=context):
        for route in action.routes:
            probability = _direct_route_piece_probability(
                board,
                route,
                context=context,
                tail_limit=context.loop_tail_limit,
            )
            if probability > best:
                best = probability
            if best >= 1.0:
                context.loop_memo[key] = best
                return best
    context.loop_memo[key] = best
    return best


def _route_piece_sequence_compatible(
    board: Board,
    route: PcRoute,
    tail: tuple[str, ...],
    *,
    prefix_len: int,
) -> bool:
    targets = tuple(target.piece for target in route.targets[prefix_len:])
    queue = tuple(board._queue) + tail
    start_current = None if board.current is None else board.current.piece
    seen: set[tuple[int, str | None, str | None, int]] = set()

    def visit(
        index: int,
        current: str | None,
        hold: str | None,
        queue_index: int,
    ) -> bool:
        if index >= len(targets):
            return True
        key = (index, current, hold, queue_index)
        if key in seen:
            return False
        seen.add(key)
        target = targets[index]

        def next_piece(next_queue_index: int) -> tuple[str | None, int] | None:
            if next_queue_index >= len(queue):
                return None
            return queue[next_queue_index], next_queue_index + 1

        if current == target:
            dealt = next_piece(queue_index)
            if dealt is not None and visit(index + 1, dealt[0], hold, dealt[1]):
                return True
            if index + 1 == len(targets):
                return True
        if hold == target and current is not None:
            dealt = next_piece(queue_index)
            if dealt is not None and visit(index + 1, dealt[0], current, dealt[1]):
                return True
            if index + 1 == len(targets):
                return True
        if hold is None and current is not None and queue_index < len(queue):
            if queue[queue_index] == target:
                dealt = next_piece(queue_index + 1)
                if dealt is not None and visit(index + 1, dealt[0], current, dealt[1]):
                    return True
                if index + 1 == len(targets):
                    return True
        return False

    return visit(0, start_current, board.hold, 0)


def _minimum_tail_length_for_route(board: Board, remaining_targets: int) -> int:
    available = len(board._queue)
    if board.current is not None:
        available += 1
    if board.hold is not None:
        available += 1
    return max(0, remaining_targets + 2 - available)


def _route_succeeds_with_tail(
    board: Board,
    route: PcRoute,
    tail: tuple[str, ...],
    *,
    prefix_len: int,
    context: _MacroContext,
) -> bool:
    current = clone_board(board)
    current._queue.extend(tail)
    for target in route.targets[prefix_len:]:
        lock = _target_lock(
            current,
            target,
            allow_hold=context.allow_hold,
            handling=context.handling,
        )
        context.actions += 1
        if lock is None:
            return False
        current = replay_inputs(current, lock.input_sequence, handling=context.handling)
    return bool(current.lock_metadata and current.lock_metadata[-1].all_clear)


def _macro_actions(
    board: Board,
    *,
    remaining_locks: int,
    context: _MacroContext,
) -> tuple[_MacroAction, ...]:
    completed = _locks_since_all_clear(board)
    routes = _candidate_routes(board, context)
    grouped: dict[tuple[str, int, int, int, tuple[str, ...]], tuple[LegalLock, dict[str, PcRoute]]] = {}
    for route in routes:
        prefix_len = len(completed)
        if prefix_len >= len(route.targets):
            continue
        if len(route.targets) - prefix_len > remaining_locks:
            continue
        if completed:
            route_prefix = tuple(
                (
                    target.piece,
                    target.rot,
                    target.row,
                    target.col,
                    target.cleared,
                )
                for target in route.targets[:prefix_len]
            )
            if route_prefix != completed:
                continue
        target = route.targets[prefix_len]
        lock = _target_lock(
            board,
            target,
            allow_hold=context.allow_hold,
            handling=context.handling,
        )
        if lock is None:
            continue
        key = (*lock.final_state, lock.input_sequence)
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = (lock, {route.name: route})
        else:
            existing[1][route.name] = route
    actions = [
        _MacroAction(
            lock=lock,
            routes=tuple(route_map[name] for name in sorted(route_map)),
        )
        for lock, route_map in grouped.values()
    ]
    actions.sort(
        key=lambda action: (
            0 if action.lock.board.lock_metadata[-1].all_clear else 1,
            -action.support_count,
            action.lock.kappa,
            action.lock.frames,
            action.lock.input_sequence,
        )
    )
    return tuple(actions[:context.candidate_limit])


def _candidate_routes(
    board: Board,
    context: _MacroContext,
) -> tuple[PcRoute, ...]:
    completed = _locks_since_all_clear(board)
    if completed:
        prefix_len = len(completed)
        matches: list[PcRoute] = []
        for route in context.library.routes:
            if prefix_len >= len(route.targets):
                continue
            route_prefix = tuple(
                (
                    target.piece,
                    target.rot,
                    target.row,
                    target.col,
                    target.cleared,
                )
                for target in route.targets[:prefix_len]
            )
            if route_prefix == completed:
                matches.append(route)
        return tuple(matches)
    observation = _route_observation(board)
    seen: set[str] = set()
    routes: list[PcRoute] = []

    def add(candidates: tuple[PcRoute, ...]) -> None:
        for route in candidates:
            if route.name in seen:
                continue
            seen.add(route.name)
            routes.append(route)

    add(context.library.routes_for_observation(observation))
    add(context.library.family_routes_for_observation(observation))
    if context.include_phase_routes:
        add(context.library.phase_routes_for_observation(observation))
    return tuple(routes)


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
        tuple(tuple(row) for row in board.grid),
        tuple(_locks_since_all_clear(board)),
        current,
        board.hold,
        board.hold_used,
        tuple(board._queue[:preview_pieces]),
        board.pieces_dealt % 7,
    )
