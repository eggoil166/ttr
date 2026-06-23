from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from time import monotonic

from ttr.board import BOARD_COLS, CELLS, Board
from ttr.prng import generate_sequence
from ttr.replay import Replay
from ttr.simulator import ReplaySimulator

from ..blitz_score import BlitzScoreState, score_lock_metadata
from ..cost import DEFAULT_HANDLING, HandlingProfile, clone_board, replay_inputs
from ..input_planner import (
    LegalLock,
    cached_legal_locks,
    clear_legal_locks_cache,
    legal_locks,
)
from .pc_solver import (
    PerfectClearPlan,
    occupied_cell_count,
    solve_visible_four_line_pc,
    solve_visible_pc_completion,
    solve_visible_two_line_pc,
)
from .patterns import (
    PcRoute,
    PcRouteObservation,
    PcTarget,
    PcTransitionLibrary,
    pc_routes_from_replay,
)
from .visibility import (
    VisibleBlitzState,
    possible_unseen_sequences,
    possible_unseen_sequences_with_prefix,
    visible_blitz_state,
    visible_player_board,
)


@dataclass(frozen=True)
class OraclePcOpportunity:
    """An earlier all-clear found by using the replay's known future queue."""

    after_lock: int
    reference_pc_lock: int | None
    reference_end_lock: int
    oracle_pc_lock: int
    reference_locks_remaining: int
    oracle_locks: int
    reference_score_delta: int
    oracle_score_delta: int
    visible_plan: PerfectClearPlan | None
    oracle_plan: PerfectClearPlan
    route: PcRoute
    visible_state: VisibleBlitzState
    revealed_after_oracle_locks: int | None

    @property
    def locks_saved(self) -> int | None:
        if self.reference_pc_lock is None:
            return None
        return self.reference_locks_remaining - self.oracle_locks

    @property
    def visible_supported(self) -> bool:
        """Whether one complete witness uses only pieces visible at this state."""
        return self.visible_plan is not None

    @property
    def adds_pc(self) -> bool:
        return self.reference_pc_lock is None


@dataclass(frozen=True)
class _ReplayLockSnapshot:
    lock_index: int
    board: Board
    score_state: BlitzScoreState


@dataclass(frozen=True)
class PcRouteReveal:
    route_name: str
    start_lock: int
    pc_lock: int
    route_locks: int
    revealed_after_locks: int | None

    @property
    def remaining_locks_at_reveal(self) -> int | None:
        if self.revealed_after_locks is None:
            return None
        return self.route_locks - self.revealed_after_locks


@dataclass(frozen=True)
class OracleFirstLockCoverage:
    lock: LegalLock
    consistent_continuations: int
    tested_continuations: int
    shape_pc_continuations: int
    successful_tails: tuple[tuple[str, ...], ...]

    @property
    def shape_pc_probability(self) -> float:
        if self.tested_continuations == 0:
            return 0.0
        return self.shape_pc_continuations / self.tested_continuations


@dataclass(frozen=True)
class ExplicitTailOracleCandidate:
    """Full-information PC label for one visible first lock and one hidden tail."""

    lock: LegalLock
    plan: PerfectClearPlan | None
    horizon: int | None = None
    solver: str | None = None
    recovered_observation: PcRouteObservation | None = None
    exact_reentry: bool = False
    family_reentry: bool = False
    phase_reentry: bool = False
    loop_reentry: bool = False
    timed_out: bool = False

    @property
    def success(self) -> bool:
        return self.plan is not None


@dataclass(frozen=True)
class OraclePcChainStep:
    pc_index: int
    start_lock: int
    start_score: int
    start_lines: int
    plan: PerfectClearPlan
    score_delta: int
    score_after: int
    level_after: int
    lines_after: int

    @property
    def locks(self) -> int:
        return len(self.plan.locks)

    @property
    def line_clears(self) -> tuple[int, ...]:
        return tuple(
            lock.board.lock_metadata[-1].lines_cleared
            for lock in self.plan.locks
        )


@dataclass(frozen=True)
class OraclePcChainResult:
    steps: tuple[OraclePcChainStep, ...]
    final_board: Board
    score_state: BlitzScoreState
    stopped_reason: str

    @property
    def all_clears(self) -> int:
        return len(self.steps)

    @property
    def locks(self) -> int:
        return sum(step.locks for step in self.steps)

    @property
    def score(self) -> int:
        return self.score_state.score


@dataclass(frozen=True)
class VerifiedOracleTransition:
    """A legal route witness for one unseen branch of a visible setup choice."""

    route: PcRoute
    witness_tail: tuple[str, ...]
    coverage: OracleFirstLockCoverage
    revealed_after_locks: int | None


@dataclass(frozen=True)
class _GeometryStep:
    piece: str
    cells: frozenset[tuple[int, int]]
    used_hold: bool


@lru_cache(maxsize=None)
def _region_placements(
    piece: str,
    start_row: int,
) -> tuple[frozenset[tuple[int, int]], ...]:
    placements: set[frozenset[tuple[int, int]]] = set()
    for rot in range(4):
        for row in range(start_row, 40):
            for col in range(BOARD_COLS):
                cells = frozenset((row + dr, col + dc) for dr, dc in CELLS[piece][rot])
                if all(
                    start_row <= cell_row < 40 and 0 <= cell_col < BOARD_COLS
                    for cell_row, cell_col in cells
                ):
                    placements.add(cells)
    return tuple(placements)


@lru_cache(maxsize=None)
def _region_placement_masks(piece: str, start_row: int) -> tuple[int, ...]:
    masks: set[int] = set()
    for cells in _region_placements(piece, start_row):
        mask = 0
        for row, col in cells:
            mask |= 1 << ((row - start_row) * BOARD_COLS + col)
        masks.add(mask)
    return tuple(sorted(masks))


def _region_missing_mask(board: Board, start_row: int) -> int | None:
    mask = 0
    for row, values in enumerate(board.grid):
        for col, piece in enumerate(values):
            if piece and row < start_row:
                return None
            if not piece and row >= start_row:
                mask |= 1 << ((row - start_row) * BOARD_COLS + col)
    return mask


def _has_ordered_exact_cover_region(
    board: Board,
    *,
    start_row: int,
    depth: int,
    max_nodes: int,
) -> bool:
    missing = _region_missing_mask(board, start_row)
    if missing is None:
        return False
    nodes = 0
    seen: set[tuple[int, str | None, str | None, tuple[str, ...], int]] = set()

    def visit(
        current_missing: int,
        current: str | None,
        hold: str | None,
        queue: tuple[str, ...],
        remaining: int,
    ) -> bool:
        nonlocal nodes
        if remaining == 0:
            return current_missing == 0
        if current_missing.bit_count() != remaining * 4 or current is None:
            return False
        if nodes >= max_nodes:
            return False
        nodes += 1
        key = (current_missing, current, hold, queue[:remaining + 1], remaining)
        if key in seen:
            return False
        seen.add(key)
        for piece, _used_hold, next_current, next_hold, next_queue in _piece_choices(
            current,
            hold,
            queue,
        ):
            for placement in _region_placement_masks(piece, start_row):
                if placement & current_missing == placement and visit(
                    current_missing ^ placement,
                    next_current,
                    next_hold,
                    next_queue[:remaining + 1],
                    remaining - 1,
                ):
                    return True
        return False

    return visit(
        missing,
        board.current.piece if board.current is not None else None,
        board.hold,
        tuple(board._queue[:depth + 1]),
        depth,
    )



@lru_cache(maxsize=None)
def _can_tile_region(
    missing: frozenset[tuple[int, int]],
    remaining_pieces: tuple[str, ...],
    needed: int,
    start_row: int,
) -> bool:
    if needed == 0:
        return not missing
    if len(remaining_pieces) < needed:
        return False
    first = min(missing)
    for index, piece in enumerate(remaining_pieces):
        if index and piece == remaining_pieces[index - 1]:
            continue
        after_piece = remaining_pieces[:index] + remaining_pieces[index + 1:]
        for cells in _region_placements(piece, start_row):
            if first in cells and cells <= missing:
                if _can_tile_region(missing - cells, after_piece, needed - 1, start_row):
                    return True
    return False


def _pieces_relaxed_available(
    current: str | None,
    hold: str | None,
    queue: tuple[str, ...],
    needed: int,
) -> tuple[str, ...]:
    pieces: list[str] = []
    if current is not None:
        pieces.append(current)
    if hold is not None:
        pieces.append(hold)
    pieces.extend(queue[:needed])
    return tuple(sorted(pieces))


def _piece_choices(
    current: str | None,
    hold: str | None,
    queue: tuple[str, ...],
) -> tuple[tuple[str, bool, str | None, str | None, tuple[str, ...]], ...]:
    choices: list[tuple[str, bool, str | None, str | None, tuple[str, ...]]] = []
    if current is None:
        return ()
    if queue:
        choices.append((current, False, queue[0], hold, queue[1:]))
    if hold is not None and queue:
        choices.append((hold, True, queue[0], current, queue[1:]))
    elif hold is None and len(queue) >= 2:
        choices.append((queue[0], True, queue[1], current, queue[2:]))
    return tuple(choices)


def _lock_cells(lock: LegalLock) -> frozenset[tuple[int, int]]:
    return frozenset(
        (lock.final_row + dr, lock.final_col + dc)
        for dr, dc in CELLS[lock.piece][lock.final_rot]
    )


def _reconstruct_geometry_plan(
    board: Board,
    steps: tuple[_GeometryStep, ...],
    *,
    cleared_lines: int,
    allow_hold: bool,
    handling: HandlingProfile,
    include_soft_drop: bool,
    cache_locks: bool,
    deadline: float | None,
) -> PerfectClearPlan | None:
    current = board
    locks: list[LegalLock] = []
    for index, step in enumerate(steps):
        if _deadline_expired(deadline):
            return None
        last = index == len(steps) - 1
        candidate_locks = (
            cached_legal_locks(
                current,
                allow_hold=allow_hold,
                handling=handling,
                include_soft_drop=include_soft_drop,
            )
            if cache_locks
            else legal_locks(
                current,
                allow_hold=allow_hold,
                handling=handling,
                include_soft_drop=include_soft_drop,
            )
        )
        matches = [
            lock
            for lock in candidate_locks
            if (
                lock.piece == step.piece
                and lock.used_hold == step.used_hold
                and _lock_cells(lock) == step.cells
                and lock.board.lock_metadata[-1].lines_cleared == (cleared_lines if last else 0)
                and lock.board.lock_metadata[-1].all_clear == last
            )
        ]
        if not matches:
            return None
        matches.sort(key=lambda lock: (lock.kappa, lock.frames, lock.input_sequence))
        locks.append(matches[0])
        current = matches[0].board
    return PerfectClearPlan(tuple(locks))


def _solve_region_geometry_pc(
    board: Board,
    *,
    start_row: int,
    depth: int,
    cleared_lines: int,
    allow_hold: bool,
    handling: HandlingProfile,
    max_nodes: int,
    include_soft_drop: bool,
    geometry_witness_limit: int,
    cache_locks: bool,
    deadline: float | None,
) -> PerfectClearPlan | None:
    if board.current is None:
        return None
    for steps in _collect_region_geometry_steps(
        board,
        start_row=start_row,
        depth=depth,
        max_nodes=max_nodes,
        result_limit=geometry_witness_limit,
    ):
        if _deadline_expired(deadline):
            return None
        plan = _reconstruct_geometry_plan(
            board,
            steps,
            cleared_lines=cleared_lines,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=include_soft_drop,
            cache_locks=cache_locks,
            deadline=deadline,
        )
        if plan is not None:
            return plan
    return None


def _find_region_geometry_steps(
    board: Board,
    *,
    start_row: int,
    depth: int,
    max_nodes: int,
) -> tuple[_GeometryStep, ...] | None:
    if board.current is None:
        return None
    unfilled_start = frozenset(
        (row, col)
        for row in range(start_row, 40)
        for col in range(BOARD_COLS)
        if not board.grid[row][col]
    )
    region = frozenset(
        (row, col)
        for row in range(start_row, 40)
        for col in range(BOARD_COLS)
    )
    nodes = 0
    seen: set[tuple] = set()

    def visit(
        unfilled: frozenset[tuple[int, int]],
        current: str | None,
        hold: str | None,
        queue: tuple[str, ...],
        steps: tuple[_GeometryStep, ...],
    ) -> tuple[_GeometryStep, ...] | None:
        nonlocal nodes
        if nodes >= max_nodes:
            return None
        nodes += 1
        remaining = depth - len(steps)
        if remaining == 0:
            return steps if not unfilled else None
        signature = (unfilled, current, hold, queue[:remaining + 1], remaining)
        if signature in seen:
            return None
        seen.add(signature)
        relaxed = _pieces_relaxed_available(current, hold, queue, remaining)
        if not _can_tile_region(unfilled, relaxed, remaining, start_row):
            return None
        occupied = region - unfilled
        for piece, used_hold, next_current, next_hold, next_queue in _piece_choices(
            current, hold, queue
        ):
            for cells in _region_placements(piece, start_row):
                if cells <= unfilled and _is_grounded_geometry(cells, occupied):
                    found = visit(
                        unfilled - cells,
                        next_current,
                        next_hold,
                        next_queue,
                        steps + (_GeometryStep(piece, cells, used_hold),),
                    )
                    if found is not None:
                        return found
        return None

    return visit(
        unfilled_start,
        board.current.piece,
        board.hold,
        tuple(board._queue),
        (),
    )


def _collect_region_geometry_steps(
    board: Board,
    *,
    start_row: int,
    depth: int,
    max_nodes: int,
    result_limit: int,
) -> tuple[tuple[_GeometryStep, ...], ...]:
    if board.current is None or result_limit <= 0:
        return ()
    unfilled_start = frozenset(
        (row, col)
        for row in range(start_row, 40)
        for col in range(BOARD_COLS)
        if not board.grid[row][col]
    )
    region = frozenset(
        (row, col)
        for row in range(start_row, 40)
        for col in range(BOARD_COLS)
    )
    nodes = 0
    results: list[tuple[_GeometryStep, ...]] = []
    seen: set[tuple] = set()

    def visit(
        unfilled: frozenset[tuple[int, int]],
        current: str | None,
        hold: str | None,
        queue: tuple[str, ...],
        steps: tuple[_GeometryStep, ...],
    ) -> None:
        nonlocal nodes
        if nodes >= max_nodes or len(results) >= result_limit:
            return
        nodes += 1
        remaining = depth - len(steps)
        if remaining == 0:
            if not unfilled:
                results.append(steps)
            return
        signature = (unfilled, current, hold, queue[:remaining + 1], remaining)
        if signature in seen:
            return
        seen.add(signature)
        relaxed = _pieces_relaxed_available(current, hold, queue, remaining)
        if not _can_tile_region(unfilled, relaxed, remaining, start_row):
            return
        occupied = region - unfilled
        for piece, used_hold, next_current, next_hold, next_queue in _piece_choices(
            current, hold, queue
        ):
            for cells in _region_placements(piece, start_row):
                if cells <= unfilled and _is_grounded_geometry(cells, occupied):
                    visit(
                        unfilled - cells,
                        next_current,
                        next_hold,
                        next_queue,
                        steps + (_GeometryStep(piece, cells, used_hold),),
                    )
                    if len(results) >= result_limit:
                        return

    visit(
        unfilled_start,
        board.current.piece,
        board.hold,
        tuple(board._queue),
        (),
    )
    return tuple(results)


def _has_region_geometry_pc(
    board: Board,
    *,
    start_row: int,
    depth: int,
    max_nodes: int,
) -> bool:
    return _find_region_geometry_steps(
        board,
        start_row=start_row,
        depth=depth,
        max_nodes=max_nodes,
    ) is not None


def _occupies_only_region(board: Board, start_row: int) -> bool:
    return all(not cell for row in board.grid[:start_row] for cell in row)


def _is_grounded_geometry(
    cells: frozenset[tuple[int, int]],
    occupied: frozenset[tuple[int, int]],
) -> bool:
    return any(
        row == 39 or ((row + 1, col) in occupied and (row + 1, col) not in cells)
        for row, col in cells
    )


def oracle_plan_reveal_offset(
    board: Board,
    plan: PerfectClearPlan,
    *,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> int | None:
    """Return the first oracle-step offset where the fixed suffix is visible."""
    state = board
    for offset in range(len(plan.locks)):
        pieces = tuple(lock.piece for lock in plan.locks[offset:])
        if _fixed_piece_sequence_is_visible(state, pieces):
            return offset
        state = plan.locks[offset].board
    return None


def _fixed_piece_sequence_is_visible(
    board: Board,
    pieces: tuple[str, ...],
) -> bool:
    """Whether hold decisions can place a fixed suffix from current preview."""
    if not pieces or board.current is None:
        return not pieces
    states: set[tuple[str, str | None, tuple[str, ...]]] = {
        (board.current.piece, board.hold, tuple(board._queue[:5]))
    }
    for index, piece in enumerate(pieces):
        last = index == len(pieces) - 1
        next_states: set[tuple[str, str | None, tuple[str, ...]]] = set()
        for current, hold, queue in states:
            if piece == current:
                if last:
                    return True
                if queue:
                    next_states.add((queue[0], hold, queue[1:]))
            if hold is not None and piece == hold:
                if last:
                    return True
                if queue:
                    next_states.add((queue[0], current, queue[1:]))
            if hold is None and queue and piece == queue[0]:
                if last:
                    return True
                if len(queue) >= 2:
                    next_states.add((queue[1], current, queue[2:]))
        states = next_states
        if not states:
            return False
    return False


def _route_visible_from_state(
    board: Board,
    route: PcRoute,
    offset: int,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
) -> bool:
    return _fixed_piece_sequence_is_visible(
        board,
        tuple(target.piece for target in route.targets[offset:]),
    )


def analyze_replay_route_reveals(
    replay: Replay,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> tuple[PcRouteReveal, ...]:
    """Measure when each recorded PC route is fully playable from visible state."""
    snapshots = _replay_lock_snapshots(replay)
    routes = pc_routes_from_replay(replay)
    results: list[PcRouteReveal] = []
    start_lock = 0
    for route in routes:
        revealed_after: int | None = None
        for offset in range(len(route.targets)):
            if _route_visible_from_state(
                snapshots[start_lock + offset].board,
                route,
                offset,
                allow_hold=allow_hold,
                handling=handling,
            ):
                revealed_after = offset
                break
        results.append(
            PcRouteReveal(
                route_name=route.name,
                start_lock=start_lock,
                pc_lock=start_lock + len(route.targets),
                route_locks=len(route.targets),
                revealed_after_locks=revealed_after,
            )
        )
        start_lock += len(route.targets)
    return tuple(results)


def _compact_oracle_board(board: Board) -> Board:
    """Copy physical state without retaining irrelevant pre-search lock history."""
    if not board.lock_history and not board.lock_metadata:
        return board
    compact = clone_board(board)
    compact.lock_history = []
    compact.lock_metadata = []
    return compact


def _deadline_expired(deadline: float | None) -> bool:
    return deadline is not None and monotonic() >= deadline


def solve_oracle_pc_completion(
    board: Board,
    *,
    max_locks: int,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 20_000,
    include_soft_drop: bool = False,
    geometry_witness_limit: int = 100,
    cache_locks: bool = True,
    deadline: float | None = None,
) -> PerfectClearPlan | None:
    """Find the earliest PC completion while permitting the board's full queue."""
    if _deadline_expired(deadline):
        return None
    board = _compact_oracle_board(board)
    filled = occupied_cell_count(board)
    if (
        filled <= 20
        and _occupies_only_region(board, 38)
        and (20 - filled) % 4 == 0
    ):
        depth = (20 - filled) // 4
        if depth > 0 and max_locks >= depth:
            plan = _solve_region_geometry_pc(
                board,
                start_row=38,
                depth=depth,
                cleared_lines=2,
                allow_hold=allow_hold,
                handling=handling,
                max_nodes=max_nodes,
                include_soft_drop=include_soft_drop,
                geometry_witness_limit=geometry_witness_limit,
                cache_locks=cache_locks,
                deadline=deadline,
            )
            if plan is not None:
                return plan
    if (
        filled <= 40
        and _occupies_only_region(board, 36)
        and (40 - filled) % 4 == 0
    ):
        depth = (40 - filled) // 4
        if depth > 0 and max_locks >= depth:
            plan = _solve_region_geometry_pc(
                board,
                start_row=36,
                depth=depth,
                cleared_lines=4,
                allow_hold=allow_hold,
                handling=handling,
                max_nodes=max_nodes,
                include_soft_drop=include_soft_drop,
                geometry_witness_limit=geometry_witness_limit,
                cache_locks=cache_locks,
                deadline=deadline,
            )
            if plan is not None:
                return plan
    if filled == 0:
        return None
    for lock_limit in range(1, max_locks + 1):
        if _deadline_expired(deadline):
            return None
        plan = solve_visible_pc_completion(
            board,
            max_locks=lock_limit,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=max_nodes,
            include_soft_drop=include_soft_drop,
            cache_locks=cache_locks,
            deadline=deadline,
        )
        if plan is not None:
            return plan
    return None


def _bridge_signature(board: Board, depth: int) -> tuple:
    current = None if board.current is None else board.current.piece
    return (
        tuple(tuple(bool(cell) for cell in row) for row in board.grid[36:]),
        current,
        board.hold,
        tuple(board._queue[:16]),
        depth,
    )


def _bridge_rank(
    board: Board,
    *,
    has_intermediate_clear: bool,
    total_kappa: int,
) -> tuple[int, int, int, int, int]:
    heights: list[int] = []
    holes = 0
    for col in range(BOARD_COLS):
        occupied = [row for row in range(36, 40) if board.grid[row][col]]
        if not occupied:
            heights.append(0)
            continue
        top = min(occupied)
        heights.append(40 - top)
        holes += sum(1 for row in range(top, 40) if not board.grid[row][col])
    bumpiness = sum(abs(left - right) for left, right in zip(heights, heights[1:]))
    return (
        0 if has_intermediate_clear else 1,
        holes,
        max(heights, default=0),
        bumpiness,
        total_kappa,
    )


def solve_oracle_intermediate_pc_completion(
    board: Board,
    *,
    max_locks: int,
    beam_width: int = 40,
    max_expansions: int = 400,
    max_generated_states: int = 4_000,
    max_suffix_checks: int = 24,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 20_000,
    include_soft_drop: bool = False,
    geometry_witness_limit: int = 100,
    cache_locks: bool = True,
    deadline: float | None = None,
) -> PerfectClearPlan | None:
    """Search full-queue empty-boundary PCs that use intermediate line clears.

    This is an offline oracle screen. It intentionally reads the known future
    queue and bounds setup growth to the bottom four rows before delegating a
    direct suffix to the constructive geometry solver.
    """
    if (
        max_locks <= 0
        or beam_width <= 0
        or max_expansions <= 0
        or max_generated_states <= 0
        or max_suffix_checks <= 0
        or _deadline_expired(deadline)
    ):
        return None
    board = _compact_oracle_board(board)
    bounded_nodes = min(max_nodes, 5_000)
    direct = solve_oracle_pc_completion(
        board,
        max_locks=max_locks,
        allow_hold=allow_hold,
        handling=handling,
        max_nodes=bounded_nodes,
        include_soft_drop=include_soft_drop,
        geometry_witness_limit=geometry_witness_limit,
        cache_locks=cache_locks,
        deadline=deadline,
    )
    if direct is not None:
        return direct

    frontier: list[tuple[Board, tuple[LegalLock, ...], bool, int]] = [
        (board, (), False, 0)
    ]
    seen: set[tuple] = set()
    expansions = 0
    generated_states = 0
    suffix_checks = 0
    for depth in range(max_locks):
        if _deadline_expired(deadline):
            return None
        candidates: list[tuple[Board, tuple[LegalLock, ...], bool, int]] = []
        for current, path, has_clear, total_kappa in frontier:
            if _deadline_expired(deadline):
                return None
            expansions += 1
            if expansions > max_expansions:
                return None
            remaining = max_locks - len(path)
            if has_clear and suffix_checks < max_suffix_checks:
                suffix_checks += 1
                suffix = solve_oracle_pc_completion(
                    current,
                    max_locks=remaining,
                    allow_hold=allow_hold,
                    handling=handling,
                    max_nodes=bounded_nodes,
                    include_soft_drop=include_soft_drop,
                    geometry_witness_limit=geometry_witness_limit,
                    cache_locks=cache_locks,
                    deadline=deadline,
                )
                if suffix is not None:
                    return PerfectClearPlan(path + suffix.locks)
            if remaining <= 0:
                continue
            locks = legal_locks(
                current,
                allow_hold=allow_hold,
                handling=handling,
                include_soft_drop=include_soft_drop,
            )
            for lock in locks:
                if _deadline_expired(deadline):
                    return None
                metadata = lock.board.lock_metadata[-1]
                next_path = path + (lock,)
                if metadata.all_clear:
                    return PerfectClearPlan(next_path)
                if not _occupies_only_region(lock.board, 36):
                    continue
                next_has_clear = has_clear or metadata.lines_cleared > 0
                signature = _bridge_signature(lock.board, depth + 1)
                if signature in seen:
                    continue
                seen.add(signature)
                generated_states += 1
                if generated_states > max_generated_states:
                    return None
                candidates.append(
                    (
                        lock.board,
                        next_path,
                        next_has_clear,
                        total_kappa + lock.kappa,
                    )
                )
        candidates.sort(
            key=lambda candidate: _bridge_rank(
                candidate[0],
                has_intermediate_clear=candidate[2],
                total_kappa=candidate[3],
            )
        )
        frontier = candidates[:beam_width]
        if not frontier:
            return None
    return None


def solve_oracle_pc_chain(
    board: Board,
    *,
    max_pcs: int = 50,
    max_total_locks: int = 700,
    max_locks_per_pc: int = 15,
    allow_intermediate: bool = False,
    intermediate_beam_width: int = 40,
    intermediate_expansions: int = 400,
    intermediate_states: int = 4_000,
    intermediate_suffix_checks: int = 24,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 20_000,
    include_soft_drop: bool = False,
    geometry_witness_limit: int = 100,
    cache_locks: bool = True,
    deadline: float | None = None,
) -> OraclePcChainResult:
    """Greedily chain full-information PCs from the exact board/queue state."""
    if max_pcs <= 0 or max_total_locks <= 0 or max_locks_per_pc <= 0:
        return OraclePcChainResult((), board, BlitzScoreState(), "budget")
    current = _compact_oracle_board(board)
    score_state = BlitzScoreState()
    steps: list[OraclePcChainStep] = []
    total_locks = 0
    stopped_reason = "max_pcs"
    for pc_index in range(1, max_pcs + 1):
        if _deadline_expired(deadline):
            stopped_reason = "deadline"
            break
        if current.current is None:
            stopped_reason = "queue_exhausted"
            break
        remaining_lock_budget = max_total_locks - total_locks
        if remaining_lock_budget <= 0:
            stopped_reason = "max_total_locks"
            break
        pc_lock_budget = min(max_locks_per_pc, remaining_lock_budget)
        plan = solve_oracle_pc_completion(
            current,
            max_locks=pc_lock_budget,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=max_nodes,
            include_soft_drop=include_soft_drop,
            geometry_witness_limit=geometry_witness_limit,
            cache_locks=cache_locks,
            deadline=deadline,
        )
        if plan is None and allow_intermediate:
            plan = solve_oracle_intermediate_pc_completion(
                current,
                max_locks=pc_lock_budget,
                beam_width=intermediate_beam_width,
                max_expansions=intermediate_expansions,
                max_generated_states=intermediate_states,
                max_suffix_checks=intermediate_suffix_checks,
                allow_hold=allow_hold,
                handling=handling,
                max_nodes=max_nodes,
                include_soft_drop=include_soft_drop,
                geometry_witness_limit=geometry_witness_limit,
                cache_locks=cache_locks,
                deadline=deadline,
            )
        if plan is None or not plan.locks:
            stopped_reason = "no_pc"
            break
        score_before = score_state.score
        lines_before = score_state.total_lines
        for lock in plan.locks:
            metadata = lock.board.lock_metadata[-1]
            score_state, _lock_score = score_lock_metadata(
                score_state,
                metadata,
                frames=lock.frames,
            )
        total_locks += len(plan.locks)
        current = plan.locks[-1].board
        steps.append(
            OraclePcChainStep(
                pc_index=pc_index,
                start_lock=total_locks - len(plan.locks),
                start_score=score_before,
                start_lines=lines_before,
                plan=plan,
                score_delta=score_state.score - score_before,
                score_after=score_state.score,
                level_after=score_state.level,
                lines_after=score_state.total_lines,
            )
        )
    else:
        stopped_reason = "max_pcs"
    return OraclePcChainResult(
        steps=tuple(steps),
        final_board=current,
        score_state=score_state,
        stopped_reason=stopped_reason,
    )


def run_oracle_pc_chain_seed(
    seed: int,
    *,
    queue_len: int = 1_800,
    no_szo: bool = False,
    **kwargs,
) -> OraclePcChainResult:
    return solve_oracle_pc_chain(
        Board(generate_sequence(seed, queue_len, no_szo=no_szo)),
        **kwargs,
    )


def rank_explicit_tail_oracle_first_locks(
    board: Board,
    tail: tuple[str, ...],
    *,
    horizons: tuple[int, ...] = (15, 20, 25),
    route_library: PcTransitionLibrary | None = None,
    candidate_limit: int = 20,
    candidate_offset: int = 0,
    beam_width: int = 40,
    max_expansions: int = 400,
    max_generated_states: int = 4_000,
    max_suffix_checks: int = 24,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 20_000,
    include_soft_drop: bool = False,
    geometry_witness_limit: int = 100,
    candidate_time_limit_seconds: float | None = 10.0,
) -> tuple[ExplicitTailOracleCandidate, ...]:
    """Rank visible first locks using the known hidden tail as an oracle.

    This is an offline labeler for policy development. It deliberately uses the
    complete queue after `tail` is supplied, but it keeps the first lock legal
    under only the currently visible board.
    """
    if candidate_limit <= 0:
        return ()
    if candidate_offset < 0:
        raise ValueError("candidate_offset must be non-negative")
    usable_horizons = tuple(sorted(horizon for horizon in set(horizons) if horizon > 1))
    if not usable_horizons:
        return ()

    visible = visible_player_board(board)
    full = clone_board(visible)
    full._queue.extend(tail)
    results: list[ExplicitTailOracleCandidate] = []
    for lock in _visible_no_clear_candidate_locks(
        board,
        allow_hold=allow_hold,
        handling=handling,
        limit=candidate_limit,
        offset=candidate_offset,
    ):
        after = replay_inputs(full, lock.input_sequence, handling=handling)
        deadline = (
            None
            if candidate_time_limit_seconds is None
            else monotonic() + candidate_time_limit_seconds
        )
        clear_legal_locks_cache()
        try:
            label = _label_tail_oracle_candidate(
                lock,
                after,
                horizons=usable_horizons,
                route_library=route_library,
                beam_width=beam_width,
                max_expansions=max_expansions,
                max_generated_states=max_generated_states,
                max_suffix_checks=max_suffix_checks,
                allow_hold=allow_hold,
                handling=handling,
                max_nodes=max_nodes,
                include_soft_drop=include_soft_drop,
                geometry_witness_limit=geometry_witness_limit,
                deadline=deadline,
            )
        finally:
            clear_legal_locks_cache()
        results.append(label)
    results.sort(
        key=lambda result: (
            0 if result.success else 1,
            result.horizon if result.horizon is not None else 10_000,
            0 if result.loop_reentry else 1,
            0 if result.exact_reentry else 1,
            0 if result.family_reentry else 1,
            0 if result.phase_reentry else 1,
            result.lock.kappa,
            result.lock.frames,
            result.lock.input_sequence,
        )
    )
    return tuple(results)


def _label_tail_oracle_candidate(
    lock: LegalLock,
    after: Board,
    *,
    horizons: tuple[int, ...],
    route_library: PcTransitionLibrary | None,
    beam_width: int,
    max_expansions: int,
    max_generated_states: int,
    max_suffix_checks: int,
    allow_hold: bool,
    handling: HandlingProfile,
    max_nodes: int,
    include_soft_drop: bool,
    geometry_witness_limit: int,
    deadline: float | None,
) -> ExplicitTailOracleCandidate:
    for horizon in horizons:
        if _deadline_expired(deadline):
            return ExplicitTailOracleCandidate(lock=lock, plan=None, timed_out=True)
        plan = solve_oracle_intermediate_pc_completion(
            after,
            max_locks=horizon - 1,
            beam_width=beam_width,
            max_expansions=max_expansions,
            max_generated_states=max_generated_states,
            max_suffix_checks=max_suffix_checks,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=max_nodes,
            include_soft_drop=include_soft_drop,
            geometry_witness_limit=geometry_witness_limit,
            cache_locks=False,
            deadline=deadline,
        )
        if plan is None:
            continue
        recovered_observation = _observation_from_board(plan.locks[-1].board)
        classification = (
            None
            if route_library is None
            else route_library.classify_boundary_observation(recovered_observation)
        )
        solver = (
            "intermediate"
            if any(
                lock.board.lock_metadata[-1].lines_cleared > 0
                and not lock.board.lock_metadata[-1].all_clear
                for lock in plan.locks
            )
            else "direct"
        )
        return ExplicitTailOracleCandidate(
            lock=lock,
            plan=plan,
            horizon=horizon,
            solver=solver,
            recovered_observation=recovered_observation,
            exact_reentry=bool(classification and classification.exact_routes),
            family_reentry=bool(classification and classification.family_routes),
            phase_reentry=bool(classification and classification.phase_routes),
            loop_reentry=bool(classification and classification.reenters_loop),
        )
    return ExplicitTailOracleCandidate(
        lock=lock,
        plan=None,
        timed_out=_deadline_expired(deadline),
    )


def _visible_no_clear_candidate_locks(
    board: Board,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
    limit: int,
    offset: int = 0,
) -> tuple[LegalLock, ...]:
    if limit <= 0:
        return ()
    if offset < 0:
        raise ValueError("offset must be non-negative")
    visible = visible_player_board(board)
    candidates = [
        lock
        for lock in cached_legal_locks(
            visible,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=False,
        )
        if (
            lock.board.lock_metadata[-1].lines_cleared == 0
            and (visible.hold is not None or not lock.used_hold)
            and _occupies_only_region(lock.board, 36)
        )
    ]
    candidates.sort(key=lambda lock: (lock.kappa, lock.frames, lock.input_sequence))
    return tuple(candidates[offset:offset + limit])


def _has_geometry_pc_within_horizon(
    board: Board,
    *,
    max_locks: int,
    max_nodes: int,
) -> bool:
    filled = occupied_cell_count(board)
    if (
        filled <= 20
        and _occupies_only_region(board, 38)
        and (20 - filled) % 4 == 0
    ):
        depth = (20 - filled) // 4
        if 0 < depth <= max_locks:
            if _has_ordered_exact_cover_region(
                board,
                start_row=38,
                depth=depth,
                max_nodes=max_nodes,
            ):
                return True
    if (
        filled <= 40
        and _occupies_only_region(board, 36)
        and (40 - filled) % 4 == 0
    ):
        depth = (40 - filled) // 4
        if 0 < depth <= max_locks:
            if _has_ordered_exact_cover_region(
                board,
                start_row=36,
                depth=depth,
                max_nodes=max_nodes,
            ):
                return True
    return False


def has_oracle_geometry_pc_within_horizon(
    board: Board,
    *,
    max_locks: int,
    max_nodes: int = 20_000,
) -> bool:
    """Fast oracle shape screen for a direct two- or four-line PC horizon."""
    return _has_geometry_pc_within_horizon(
        board,
        max_locks=max_locks,
        max_nodes=max_nodes,
    )


def _collect_geometry_steps_within_horizon(
    board: Board,
    *,
    max_locks: int,
    max_nodes: int,
    result_limit: int,
) -> tuple[tuple[tuple[_GeometryStep, ...], int], ...]:
    filled = occupied_cell_count(board)
    results: list[tuple[tuple[_GeometryStep, ...], int]] = []
    for start_row, cells, cleared_lines in ((38, 20, 2), (36, 40, 4)):
        if (
            filled <= cells
            and _occupies_only_region(board, start_row)
            and (cells - filled) % 4 == 0
        ):
            depth = (cells - filled) // 4
            if 0 < depth <= max_locks:
                plans = _collect_region_geometry_steps(
                    board,
                    start_row=start_row,
                    depth=depth,
                    max_nodes=max_nodes,
                    result_limit=result_limit - len(results),
                )
                results.extend((steps, cleared_lines) for steps in plans)
                if len(results) >= result_limit:
                    break
    return tuple(results)


def rank_visible_boundary_first_locks(
    board: Board,
    *,
    unseen_length: int = 5,
    max_locks: int = 10,
    candidate_limit: int = 20,
    continuation_limit: int | None = None,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 20_000,
    tail_prefix: tuple[str, ...] = (),
) -> tuple[OracleFirstLockCoverage, ...]:
    """Rank visible no-clear setup moves by geometric PC coverage over unseen tails.

    This is a fast policy-development screen, not a live oracle action or a
    legal-route proof: candidate moves use only visible state, while each
    continuation is checked for a grounded geometric tiling. High-ranking
    witnesses must subsequently be reconstructed through the legal planner.
    """
    if (
        occupied_cell_count(board) != 0
        or unseen_length < 0
        or max_locks <= 1
        or continuation_limit == 0
    ):
        return ()
    visible = visible_player_board(board)
    state = visible_blitz_state(board)
    required_unseen = max(0, max_locks - len(visible._queue))
    if unseen_length < required_unseen:
        raise ValueError(
            f"unseen_length must be at least {required_unseen} for a {max_locks}-lock horizon"
        )
    tails = possible_unseen_sequences_with_prefix(
        state,
        length=unseen_length,
        prefix=tail_prefix,
    )
    if not tails:
        return ()
    consistent_continuations = len(tails)
    if continuation_limit is not None and continuation_limit < len(tails):
        tails = tuple(
            tails[(index * len(tails)) // continuation_limit]
            for index in range(continuation_limit)
        )
    candidates = [
        lock
        for lock in cached_legal_locks(
            visible,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=False,
        )
        if (
            lock.board.lock_metadata[-1].lines_cleared == 0
            and (visible.hold is not None or not lock.used_hold)
            and _occupies_only_region(lock.board, 36)
        )
    ]
    candidates.sort(key=lambda lock: (lock.kappa, lock.frames, lock.input_sequence))
    results: list[OracleFirstLockCoverage] = []
    for candidate in candidates[:candidate_limit]:
        successful_tails: list[tuple[str, ...]] = []
        for tail in tails:
            full = clone_board(visible)
            full._queue.extend(tail)
            after = replay_inputs(full, candidate.input_sequence, handling=handling)
            if _has_geometry_pc_within_horizon(
                after,
                max_locks=max_locks - 1,
                max_nodes=max_nodes,
            ):
                successful_tails.append(tail)
        results.append(
            OracleFirstLockCoverage(
                lock=candidate,
                consistent_continuations=consistent_continuations,
                tested_continuations=len(tails),
                shape_pc_continuations=len(successful_tails),
                successful_tails=tuple(successful_tails),
            )
        )
    results.sort(
        key=lambda result: (
            -result.shape_pc_continuations,
            result.lock.kappa,
            result.lock.frames,
            result.lock.input_sequence,
        )
    )
    return tuple(results)


def rank_replay_boundary_first_locks(
    replay: Replay,
    after_lock: int,
    **kwargs: object,
) -> tuple[OracleFirstLockCoverage, ...]:
    """Evaluate visible first moves at a recorded replay boundary."""
    snapshots = _replay_lock_snapshots(replay)
    if after_lock < 0 or after_lock >= len(snapshots):
        raise ValueError("after_lock is outside the replay lock range")
    return rank_visible_boundary_first_locks(snapshots[after_lock].board, **kwargs)


def _observation_from_board(board: Board) -> PcRouteObservation:
    visible = visible_blitz_state(board)
    return PcRouteObservation(
        current=visible.current,
        hold=visible.hold,
        preview=visible.preview,
        next_queue_bag_index=visible.next_queue_bag_index,
    )


def _route_from_plan(
    name: str,
    start_board: Board,
    plan: PerfectClearPlan,
) -> PcRoute:
    targets: list[PcTarget] = []
    for lock in plan.locks:
        metadata = lock.board.lock_metadata[-1]
        targets.append(
            PcTarget(
                metadata.piece,
                metadata.rot,
                metadata.row,
                metadata.col,
                metadata.lines_cleared,
                expected_spin_kind=metadata.spin_kind,
                expected_hard_drop_cells=metadata.hard_drop_cells,
                expected_soft_drop_cells=metadata.soft_drop_cells,
            )
        )
    return PcRoute(
        name=name,
        targets=tuple(targets),
        start_observation=_observation_from_board(start_board),
    )


def _rebind_first_lock(
    board: Board,
    visible_lock: LegalLock,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
) -> LegalLock | None:
    matches = [
        lock
        for lock in cached_legal_locks(
            board,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=False,
        )
        if (
            lock.input_sequence == visible_lock.input_sequence
            and lock.final_state == visible_lock.final_state
            and lock.used_hold == visible_lock.used_hold
        )
    ]
    return matches[0] if matches else None


def verified_visible_boundary_transitions(
    board: Board,
    *,
    name_prefix: str = "oracle-candidate",
    unseen_length: int = 5,
    max_locks: int = 10,
    candidate_limit: int = 20,
    continuation_limit: int | None = None,
    witness_limit: int = 1,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    shape_nodes: int = 20_000,
    verification_nodes: int = 100_000,
    geometry_witness_limit: int = 25,
    include_soft_drop: bool = False,
    tail_prefix: tuple[str, ...] = (),
) -> tuple[VerifiedOracleTransition, ...]:
    """Legally reconstruct sampled oracle continuations for ranked visible prefixes."""
    if witness_limit <= 0:
        return ()
    coverage = rank_visible_boundary_first_locks(
        board,
        unseen_length=unseen_length,
        max_locks=max_locks,
        candidate_limit=candidate_limit,
        continuation_limit=continuation_limit,
        allow_hold=allow_hold,
        handling=handling,
        max_nodes=shape_nodes,
        tail_prefix=tail_prefix,
    )
    visible = visible_player_board(board)
    results: list[VerifiedOracleTransition] = []
    for candidate in coverage:
        for tail in candidate.successful_tails:
            full = clone_board(visible)
            full._queue.extend(tail)
            first = _rebind_first_lock(
                full,
                candidate.lock,
                allow_hold=allow_hold,
                handling=handling,
            )
            if first is None:
                continue
            geometries = _collect_geometry_steps_within_horizon(
                first.board,
                max_locks=max_locks - 1,
                max_nodes=verification_nodes,
                result_limit=geometry_witness_limit,
            )
            for steps, cleared_lines in geometries:
                suffix = _reconstruct_geometry_plan(
                    first.board,
                    steps,
                    cleared_lines=cleared_lines,
                    allow_hold=allow_hold,
                    handling=handling,
                    include_soft_drop=include_soft_drop,
                    cache_locks=True,
                    deadline=None,
                )
                if suffix is None:
                    continue
                plan = PerfectClearPlan((first, *suffix.locks))
                route = _route_from_plan(
                    f"{name_prefix}-{len(results) + 1}",
                    board,
                    plan,
                )
                results.append(
                    VerifiedOracleTransition(
                        route=route,
                        witness_tail=tail,
                        coverage=candidate,
                        revealed_after_locks=oracle_plan_reveal_offset(
                            full,
                            plan,
                            handling=handling,
                        ),
                    )
                )
                if len(results) >= witness_limit:
                    return tuple(results)
    return tuple(results)


def verified_replay_boundary_transitions(
    replay: Replay,
    after_lock: int,
    **kwargs: object,
) -> tuple[VerifiedOracleTransition, ...]:
    """Legally reconstruct sampled candidate transitions from a replay boundary."""
    snapshots = _replay_lock_snapshots(replay)
    if after_lock < 0 or after_lock >= len(snapshots):
        raise ValueError("after_lock is outside the replay lock range")
    return verified_visible_boundary_transitions(snapshots[after_lock].board, **kwargs)


def _score_plan(
    score_state: BlitzScoreState,
    plan: PerfectClearPlan,
) -> int:
    resulting_state = score_state
    for lock in plan.locks:
        resulting_state, _ = score_lock_metadata(
            resulting_state,
            lock.board.lock_metadata[-1],
            frames=lock.frames,
        )
    return resulting_state.score - score_state.score


def _replay_lock_snapshots(replay: Replay) -> tuple[_ReplayLockSnapshot, ...]:
    simulator = ReplaySimulator(replay)
    score_state = BlitzScoreState()
    snapshots = [_ReplayLockSnapshot(0, clone_board(simulator.board), score_state)]
    pieces_placed = 0
    while simulator.step() is not None:
        board = simulator.board
        if board.pieces_placed == pieces_placed:
            continue
        pieces_placed = board.pieces_placed
        score_state, _ = score_lock_metadata(score_state, board.lock_metadata[-1])
        snapshots.append(
            _ReplayLockSnapshot(pieces_placed, clone_board(board), score_state)
        )
    return tuple(snapshots)


def audit_replay_pc_opportunities(
    replay: Replay,
    *,
    max_locks: int = 3,
    max_nodes: int = 25,
    start_lock: int = 0,
    end_lock: int | None = None,
    max_results: int = 10,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    include_soft_drop: bool = False,
    boundaries_only: bool = False,
    min_reference_locks: int = 0,
) -> tuple[OraclePcOpportunity, ...]:
    """Search replay states for PCs completed sooner than the replay's next PC.

    This audit deliberately uses the actual replay queue and is therefore an
    oracle, not a permissible live policy. `visible_supported` identifies a
    full completion already constructible from the legal five-piece preview;
    it does not prove or disprove an adaptive policy across future reveals.
    """
    if max_locks <= 0 or max_nodes <= 0 or max_results <= 0:
        return ()

    snapshots = _replay_lock_snapshots(replay)
    last_lock = len(snapshots) - 1 if end_lock is None else min(end_lock, len(snapshots) - 1)
    pc_locks = tuple(
        snapshot.lock_index
        for snapshot in snapshots[1:]
        if snapshot.board.lock_metadata[-1].all_clear
    )
    results: list[OraclePcOpportunity] = []
    reported_reference_pcs: set[int] = set()

    for snapshot in snapshots[max(0, start_lock):last_lock + 1]:
        if snapshot.lock_index == 0:
            continue
        if boundaries_only and not snapshot.board.lock_metadata[-1].all_clear:
            continue
        reference_pc_lock = next(
            (pc_lock for pc_lock in pc_locks if pc_lock > snapshot.lock_index),
            None,
        )
        if reference_pc_lock is None:
            reference_end_lock = len(snapshots) - 1
            reference_locks = reference_end_lock - snapshot.lock_index
            search_locks = min(max_locks, reference_locks)
        else:
            if reference_pc_lock in reported_reference_pcs:
                continue
            reference_end_lock = reference_pc_lock
            reference_locks = reference_pc_lock - snapshot.lock_index
            search_locks = min(max_locks, reference_locks - 1)
        if reference_locks < min_reference_locks:
            continue
        if search_locks <= 0:
            continue

        oracle_plan = solve_oracle_pc_completion(
            snapshot.board,
            max_locks=search_locks,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=max_nodes,
            include_soft_drop=include_soft_drop,
        )
        if oracle_plan is None:
            continue

        visible_plan = solve_oracle_pc_completion(
            visible_player_board(snapshot.board),
            max_locks=len(oracle_plan.locks),
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=max_nodes,
            include_soft_drop=include_soft_drop,
        )
        reference_score_delta = (
            snapshots[reference_end_lock].score_state.score - snapshot.score_state.score
        )
        results.append(
            OraclePcOpportunity(
                after_lock=snapshot.lock_index,
                reference_pc_lock=reference_pc_lock,
                reference_end_lock=reference_end_lock,
                oracle_pc_lock=snapshot.lock_index + len(oracle_plan.locks),
                reference_locks_remaining=reference_locks,
                oracle_locks=len(oracle_plan.locks),
                reference_score_delta=reference_score_delta,
                oracle_score_delta=_score_plan(snapshot.score_state, oracle_plan),
                visible_plan=visible_plan,
                oracle_plan=oracle_plan,
                route=_route_from_plan(
                    f"oracle-opportunity-{snapshot.lock_index}",
                    snapshot.board,
                    oracle_plan,
                ),
                visible_state=visible_blitz_state(snapshot.board),
                revealed_after_oracle_locks=oracle_plan_reveal_offset(
                    snapshot.board,
                    oracle_plan,
                    handling=handling,
                ),
            )
        )
        if reference_pc_lock is not None:
            reported_reference_pcs.add(reference_pc_lock)
        if len(results) >= max_results:
            break
    return tuple(results)
