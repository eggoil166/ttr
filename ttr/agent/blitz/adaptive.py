from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ttr.board import BOARD_COLS, Board

from ..cost import DEFAULT_HANDLING, HandlingProfile, clone_board, replay_inputs
from ..input_planner import LegalLock, cached_legal_locks
from .oracle import (
    _piece_choices,
    _region_placement_masks,
    has_oracle_geometry_pc_within_horizon,
)
from .pc_solver import occupied_cell_count
from .visibility import (
    possible_unseen_sequences_with_prefix,
    visible_blitz_state,
    visible_player_board,
)


_COMMON_LINE_CLEAR_SIGNATURES: dict[int, tuple[tuple[int, ...], ...]] = {
    2: (
        (2,),
        (1, 1),
    ),
    4: (
        (1, 1, 2),
        (2, 2),
        (1, 2, 1),
        (2, 1, 1),
        (4,),
        (1, 3),
        (3, 1),
        (1, 1, 1, 1),
    ),
    6: (
        (2, 2, 2),
        (2, 1, 2, 1),
        (1, 2, 2, 1),
        (2, 2, 1, 1),
        (1, 1, 2, 2),
        (1, 2, 1, 2),
        (3, 3),
        (2, 4),
        (4, 2),
    ),
    8: (
        (4, 4),
        (2, 2, 2, 2),
        (2, 2, 4),
        (2, 4, 2),
        (4, 2, 2),
        (1, 1, 2, 2, 2),
        (2, 2, 2, 1, 1),
    ),
}


@dataclass(frozen=True)
class AdaptivePcCandidate:
    lock: LegalLock
    consistent_tails: int
    tested_tails: int
    shape_pc_tails: int

    @property
    def shape_probability(self) -> float:
        if self.tested_tails == 0:
            return 0.0
        return self.shape_pc_tails / self.tested_tails


@dataclass(frozen=True)
class BeliefPcCandidate:
    lock: LegalLock
    tested_tails: int
    solved_tails: int
    groups: int

    @property
    def solved_probability(self) -> float:
        if self.tested_tails == 0:
            return 0.0
        return self.solved_tails / self.tested_tails

    @property
    def proven_sample(self) -> bool:
        return self.tested_tails > 0 and self.solved_tails == self.tested_tails


def choose_belief_pc_lock(
    board: Board,
    *,
    unseen_length: int = 5,
    max_locks: int = 10,
    decision_depth: int = 3,
    candidate_limit: int = 12,
    continuation_limit: int | None = 16,
    min_probability: float = 1.0,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 20_000,
    allow_intermediate: bool = False,
) -> BeliefPcCandidate | None:
    candidates = rank_belief_pc_locks(
        board,
        unseen_length=unseen_length,
        max_locks=max_locks,
        decision_depth=decision_depth,
        candidate_limit=candidate_limit,
        continuation_limit=continuation_limit,
        allow_hold=allow_hold,
        handling=handling,
        max_nodes=max_nodes,
        allow_intermediate=allow_intermediate,
    )
    if not candidates:
        return None
    best = candidates[0]
    if best.solved_tails <= 0 or best.solved_probability < min_probability:
        return None
    return best


def rank_belief_pc_locks(
    board: Board,
    *,
    unseen_length: int = 5,
    max_locks: int = 10,
    decision_depth: int = 3,
    candidate_limit: int = 12,
    continuation_limit: int | None = 16,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 20_000,
    allow_intermediate: bool = False,
) -> tuple[BeliefPcCandidate, ...]:
    """Rank first locks with a sampled AND/OR hidden-tail policy search.

    Unlike `rank_adaptive_pc_locks`, this search does not require the first
    lock itself to leave every sampled tail directly PC-able. It recursively
    groups branches by the visible state revealed after each lock and chooses
    a new visible action per group.
    """
    if (
        unseen_length < 0
        or max_locks <= 1
        or decision_depth <= 0
        or candidate_limit <= 0
        or continuation_limit == 0
        or not _adaptive_pc_state(board)
    ):
        return ()

    visible = visible_player_board(board)
    tails = possible_unseen_sequences_with_prefix(
        visible_blitz_state(board),
        length=unseen_length,
        prefix=(),
    )
    if not tails:
        return ()
    if continuation_limit is not None and continuation_limit < len(tails):
        tails = tuple(
            tails[(index * len(tails)) // continuation_limit]
            for index in range(continuation_limit)
        )
    full_boards = tuple(_board_with_tail(visible, tail) for tail in tails)
    candidates = _candidate_tree_locks(
        visible,
        allow_hold=allow_hold,
        handling=handling,
        limit=candidate_limit,
    )
    if not candidates:
        return ()

    memo: dict[tuple, int] = {}
    terminal_cache: dict[tuple, bool] = {}
    results: list[BeliefPcCandidate] = []
    best_solved = -1
    for lock in candidates:
        after_boards = _apply_lock_to_boards(full_boards, lock, handling=handling)
        if after_boards is None:
            continue
        groups = _group_by_visible_state(after_boards)
        solved = 0
        for group_index, group in enumerate(groups.values()):
            if solved + sum(len(item) for item in list(groups.values())[group_index:]) < best_solved:
                break
            solved += _solve_belief_group(
                group,
                remaining_locks=max_locks - 1,
                decision_depth=decision_depth - 1,
                candidate_limit=candidate_limit,
                allow_hold=allow_hold,
                handling=handling,
                max_nodes=max_nodes,
                allow_intermediate=allow_intermediate,
                memo=memo,
                terminal_cache=terminal_cache,
            )
        best_solved = max(best_solved, solved)
        results.append(
            BeliefPcCandidate(
                lock=lock,
                tested_tails=len(tails),
                solved_tails=solved,
                groups=len(groups),
            )
        )

    results.sort(
        key=lambda result: (
            -result.solved_tails,
            result.lock.kappa,
            result.lock.frames,
            _placement_balance_rank(result.lock),
            result.lock.input_sequence,
        )
    )
    return tuple(results)


def choose_adaptive_pc_lock(
    board: Board,
    *,
    unseen_length: int = 5,
    max_locks: int = 10,
    candidate_limit: int = 48,
    continuation_limit: int | None = 48,
    min_probability: float = 0.0,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 2_000,
) -> AdaptivePcCandidate | None:
    candidates = rank_adaptive_pc_locks(
        board,
        unseen_length=unseen_length,
        max_locks=max_locks,
        candidate_limit=candidate_limit,
        continuation_limit=continuation_limit,
        allow_hold=allow_hold,
        handling=handling,
        max_nodes=max_nodes,
    )
    if not candidates:
        return None
    best = candidates[0]
    if best.shape_pc_tails <= 0 or best.shape_probability < min_probability:
        return None
    return best


def rank_adaptive_pc_locks(
    board: Board,
    *,
    unseen_length: int = 5,
    max_locks: int = 10,
    candidate_limit: int = 48,
    continuation_limit: int | None = 48,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 2_000,
) -> tuple[AdaptivePcCandidate, ...]:
    """Rank visible setup locks by hidden-tail direct-PC coverage.

    This is intentionally a fast live heuristic, not a proof. It asks whether
    each visible no-clear placement can still be tiled to a direct two- or
    four-line perfect clear for sampled bag-consistent unseen tails. The exact
    legal verifier remains the right tool for offline policy certification.
    """
    if (
        unseen_length < 0
        or max_locks <= 1
        or candidate_limit <= 0
        or continuation_limit == 0
        or not _adaptive_pc_state(board)
    ):
        return ()

    visible = visible_player_board(board)
    state = visible_blitz_state(board)
    tails = possible_unseen_sequences_with_prefix(
        state,
        length=unseen_length,
        prefix=(),
    )
    if not tails:
        return ()
    consistent_tails = len(tails)
    if continuation_limit is not None and continuation_limit < len(tails):
        tails = tuple(
            tails[(index * len(tails)) // continuation_limit]
            for index in range(continuation_limit)
        )

    candidates = _candidate_setup_locks(
        visible,
        allow_hold=allow_hold,
        handling=handling,
        limit=candidate_limit,
    )
    if not candidates:
        return ()

    results: list[AdaptivePcCandidate] = []
    best_successes = -1
    for lock in candidates:
        successes = 0
        for tail_index, tail in enumerate(tails):
            if successes + len(tails) - tail_index < best_successes:
                break
            full = clone_board(visible)
            full._queue.extend(tail)
            after = replay_inputs(full, lock.input_sequence, handling=handling)
            if has_oracle_geometry_pc_within_horizon(
                after,
                max_locks=max_locks - 1,
                max_nodes=max_nodes,
            ):
                successes += 1
        best_successes = max(best_successes, successes)
        results.append(
            AdaptivePcCandidate(
                lock=lock,
                consistent_tails=consistent_tails,
                tested_tails=len(tails),
                shape_pc_tails=successes,
            )
        )

    results.sort(
        key=lambda result: (
            -result.shape_pc_tails,
            result.lock.kappa,
            result.lock.frames,
            _placement_balance_rank(result.lock),
            result.lock.input_sequence,
        )
    )
    return tuple(results)


def _solve_belief_group(
    boards: tuple[Board, ...],
    *,
    remaining_locks: int,
    decision_depth: int,
    candidate_limit: int,
    allow_hold: bool,
    handling: HandlingProfile,
    max_nodes: int,
    allow_intermediate: bool,
    memo: dict[tuple, int],
    terminal_cache: dict[tuple, bool],
) -> int:
    if not boards:
        return 0
    key = (
        tuple(_full_board_signature(board, remaining_locks + 6) for board in boards),
        remaining_locks,
        decision_depth,
        candidate_limit,
        allow_intermediate,
    )
    cached = memo.get(key)
    if cached is not None:
        return cached

    terminal = _terminal_pc_count(
        boards,
        remaining_locks=remaining_locks,
        handling=handling,
        max_nodes=max_nodes,
        allow_intermediate=allow_intermediate,
        terminal_cache=terminal_cache,
    )
    if terminal == len(boards) or decision_depth <= 0 or remaining_locks <= 0:
        memo[key] = terminal
        return terminal

    visible = visible_player_board(boards[0])
    best = terminal
    for lock in _candidate_tree_locks(
        visible,
        allow_hold=allow_hold,
        handling=handling,
        limit=candidate_limit,
    ):
        after_boards = _apply_lock_to_boards(boards, lock, handling=handling)
        if after_boards is None:
            continue
        solved = 0
        groups = tuple(_group_by_visible_state(after_boards).values())
        for group_index, group in enumerate(groups):
            if solved + sum(len(item) for item in groups[group_index:]) <= best:
                break
            solved += _solve_belief_group(
                group,
                remaining_locks=remaining_locks - 1,
                decision_depth=decision_depth - 1,
                candidate_limit=candidate_limit,
                allow_hold=allow_hold,
                handling=handling,
                max_nodes=max_nodes,
                allow_intermediate=allow_intermediate,
                memo=memo,
                terminal_cache=terminal_cache,
            )
        best = max(best, solved)
        if best == len(boards):
            break

    memo[key] = best
    return best


def _terminal_pc_count(
    boards: tuple[Board, ...],
    *,
    remaining_locks: int,
    handling: HandlingProfile,
    max_nodes: int,
    allow_intermediate: bool,
    terminal_cache: dict[tuple, bool],
) -> int:
    if remaining_locks <= 0:
        return 0
    successes = 0
    for board in boards:
        if board.lock_metadata and board.lock_metadata[-1].all_clear:
            successes += 1
            continue
        key = (
            _full_board_signature(board, remaining_locks + 6),
            remaining_locks,
            allow_intermediate,
        )
        found = terminal_cache.get(key)
        if found is None:
            found = has_oracle_geometry_pc_within_horizon(
                board,
                max_locks=remaining_locks,
                max_nodes=max_nodes,
            )
            if not found and allow_intermediate:
                found = _has_common_signature_pc_completion(
                    board,
                    remaining_locks=remaining_locks,
                    handling=handling,
                    max_nodes=max_nodes,
                )
            terminal_cache[key] = found
        if found:
            successes += 1
    return successes


def _has_common_signature_pc_completion(
    board: Board,
    *,
    remaining_locks: int,
    handling: HandlingProfile,
    max_nodes: int,
) -> bool:
    filled = occupied_cell_count(board)
    for total_lines in (2, 4, 6, 8):
        target_cells = total_lines * BOARD_COLS
        if target_cells <= filled or (target_cells - filled) % 4:
            continue
        depth = (target_cells - filled) // 4
        if depth <= 0 or depth > remaining_locks:
            continue
        for signature in _COMMON_LINE_CLEAR_SIGNATURES.get(total_lines, ()):
            if _has_signature_geometry_pc_completion(
                board,
                signature,
                total_lines=total_lines,
                depth=depth,
                max_nodes=max(100, max_nodes),
            ):
                return True
    return False


def _has_signature_geometry_pc_completion(
    board: Board,
    signature: tuple[int, ...],
    *,
    total_lines: int,
    depth: int,
    max_nodes: int,
) -> bool:
    if sum(signature) != total_lines or depth <= 0:
        return False
    start_row = 40 - total_lines
    mask = _region_mask(board, start_row)
    if mask is None:
        return False
    current = board.current.piece if board.current is not None else None
    queue = tuple(board._queue[:depth + 2])
    return _signature_geometry_search(
        mask,
        current,
        board.hold,
        queue,
        start_row,
        depth,
        signature,
        max_nodes,
    )


def _region_mask(board: Board, start_row: int) -> int | None:
    mask = 0
    for row_index, row in enumerate(board.grid):
        for col_index, cell in enumerate(row):
            if not cell:
                continue
            if row_index < start_row:
                return None
            mask |= 1 << ((row_index - start_row) * BOARD_COLS + col_index)
    return mask


def _signature_geometry_search(
    start_mask: int,
    start_current: str | None,
    start_hold: str | None,
    start_queue: tuple[str, ...],
    start_row: int,
    depth: int,
    signature: tuple[int, ...],
    max_nodes: int,
) -> bool:
    height = 40 - start_row
    nodes = 0
    memo: dict[tuple[int, str | None, str | None, tuple[str, ...], int, int], bool] = {}

    def visit(
        mask: int,
        current: str | None,
        hold: str | None,
        queue: tuple[str, ...],
        remaining: int,
        clear_index: int,
    ) -> bool:
        nonlocal nodes
        if remaining == 0:
            return mask == 0 and clear_index == len(signature)
        if current is None or nodes >= max_nodes:
            return False
        remaining_lines = sum(signature[clear_index:])
        if mask.bit_count() + 4 * remaining != remaining_lines * BOARD_COLS:
            return False
        key = (mask, current, hold, queue[:remaining + 2], remaining, clear_index)
        cached = memo.get(key)
        if cached is not None:
            return cached
        nodes += 1
        for piece, _used_hold, next_current, next_hold, next_queue in _piece_choices(
            current,
            hold,
            queue,
        ):
            for placement in _region_placement_masks(piece, start_row):
                if placement & mask:
                    continue
                next_mask, cleared = _clear_full_rows(mask | placement, height)
                next_clear_index = clear_index
                if cleared:
                    if (
                        next_clear_index >= len(signature)
                        or cleared != signature[next_clear_index]
                    ):
                        continue
                    next_clear_index += 1
                elif remaining == 1:
                    continue
                if visit(
                    next_mask,
                    next_current,
                    next_hold,
                    next_queue[:remaining + 1],
                    remaining - 1,
                    next_clear_index,
                ):
                    memo[key] = True
                    return True
        memo[key] = False
        return memo[key]

    return visit(
        start_mask,
        start_current,
        start_hold,
        start_queue,
        depth,
        0,
    )


@lru_cache(maxsize=None)
def _row_mask(row: int) -> int:
    return ((1 << BOARD_COLS) - 1) << (row * BOARD_COLS)


def _clear_full_rows(mask: int, height: int) -> tuple[int, int]:
    row_mask = (1 << BOARD_COLS) - 1
    full_count = 0
    remaining_rows: list[int] = []
    for row in range(height):
        row_bits = (mask >> (row * BOARD_COLS)) & row_mask
        if row_bits == row_mask:
            full_count += 1
        else:
            remaining_rows.append(row_bits)
    if full_count == 0:
        return mask, 0
    rows = [0] * full_count + remaining_rows
    next_mask = 0
    for row, row_bits in enumerate(rows):
        next_mask |= row_bits << (row * BOARD_COLS)
    return next_mask, full_count


def _board_with_tail(board: Board, tail: tuple[str, ...]) -> Board:
    full = clone_board(board)
    full._queue.extend(tail)
    return full


def _apply_lock_to_boards(
    boards: tuple[Board, ...],
    lock: LegalLock,
    *,
    handling: HandlingProfile,
) -> tuple[Board, ...] | None:
    after_boards: list[Board] = []
    for board in boards:
        after = replay_inputs(board, lock.input_sequence, handling=handling)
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
        after_boards.append(after)
    return tuple(after_boards)


def _group_by_visible_state(boards: tuple[Board, ...]) -> dict[tuple, tuple[Board, ...]]:
    groups: dict[tuple, list[Board]] = {}
    for board in boards:
        groups.setdefault(_visible_group_signature(board), []).append(board)
    return {
        key: tuple(group_boards)
        for key, group_boards in groups.items()
    }


def _visible_group_signature(board: Board) -> tuple:
    current = board.current.piece if board.current is not None else None
    return (
        tuple(tuple(row) for row in board.grid),
        current,
        board.hold,
        tuple(board._queue[:5]),
        board.pieces_dealt % 7,
    )


def _full_board_signature(board: Board, queue_limit: int) -> tuple:
    current = board.current.piece if board.current is not None else None
    return (
        tuple(tuple(row) for row in board.grid),
        current,
        board.hold,
        board.hold_used,
        tuple(board._queue[:queue_limit]),
        board.pieces_dealt % 7,
    )


def _adaptive_pc_state(board: Board) -> bool:
    filled = occupied_cell_count(board)
    if filled >= 40 or filled % 4 != 0:
        return False
    if not _occupies_only_region(board, 36):
        return False
    return not _has_line_clear_since_last_pc(board)


def _has_line_clear_since_last_pc(board: Board) -> bool:
    for metadata in reversed(board.lock_metadata):
        if metadata.all_clear:
            return False
        if metadata.lines_cleared:
            return True
    return False


def _candidate_setup_locks(
    board: Board,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
    limit: int,
) -> tuple[LegalLock, ...]:
    locks = [
        lock
        for lock in cached_legal_locks(
            board,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=False,
        )
        if (
            lock.board.lock_metadata[-1].lines_cleared == 0
            and occupied_cell_count(lock.board) < 40
            and _occupies_only_region(lock.board, 36)
        )
    ]
    locks.sort(
        key=lambda lock: (
            lock.kappa,
            lock.frames,
            _placement_balance_rank(lock),
            lock.input_sequence,
        )
    )
    return _limited_diverse_locks(locks, limit)


def _candidate_tree_locks(
    board: Board,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
    limit: int,
) -> tuple[LegalLock, ...]:
    locks = [
        lock
        for lock in cached_legal_locks(
            board,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=False,
        )
        if (
            lock.board.lock_metadata[-1].all_clear
            or (
                occupied_cell_count(lock.board) < 40
                and _occupies_only_region(lock.board, 36)
            )
        )
    ]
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
    return _limited_diverse_locks(locks, limit)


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


def _occupies_only_region(board: Board, start_row: int) -> bool:
    return all(not cell for row in board.grid[:start_row] for cell in row)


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
