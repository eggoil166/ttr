from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ttr.board import Board, SpinKind
from ttr.prng import generate_sequence

from ..cost import DEFAULT_HANDLING, HandlingProfile, replay_inputs
from ..input_planner import LegalLock
from ..search import beam_search_40l_any
from ..blitz_score import BlitzScoreState, score_lock_metadata
from .pc_solver import (
    PerfectClearPlan,
    occupied_cell_count,
    solve_visible_pc_completion,
    solve_visible_four_line_pc,
    solve_visible_two_line_pc,
)
from .adaptive import choose_adaptive_pc_lock, choose_belief_pc_lock
from .fast import choose_fast_blitz_lock
from .geometric import choose_geometric_pc_lock
from .macro import choose_route_macro_pc_lock
from .rust_core import (
    DEFAULT_RUST_PC_SIGNATURES,
    choose_rust_pc_bridge_lock,
    choose_rust_pc_continuation_lock,
    choose_rust_pc_lock,
)
from .symbolic import choose_shape_symbolic_pc_lock, choose_symbolic_pc_lock
from .patterns import (
    PcRoute,
    PcTransitionLibrary,
    choose_pc_route_lock,
    choose_standard_pco_lock,
    load_pc_routes_json,
    rank_family_prefix_locks,
    select_pc_route,
)
from .policy import BlitzPolicy, BlitzPolicyAction, load_blitz_policy_json
from .visibility import (
    VISIBLE_PREVIEW_PIECES,
    VisibleBlitzState,
    visible_blitz_state,
    visible_player_board,
)


BLITZ_FRAMES = 120 * 60
_VISIBLE_COMPLETION_NODES = 25


@dataclass(frozen=True)
class BlitzPlacementRecord:
    piece: str
    final_rot: int
    final_row: int
    final_col: int
    source: str
    inputs: tuple[str, ...]
    kappa: int
    frames: int
    lines_cleared: int
    used_hold: bool
    all_clear: bool
    spin_kind: SpinKind
    hard_drop_cells: int
    soft_drop_cells: int
    score_delta: int
    total_score: int
    total_lines: int
    level: int
    visible_state: VisibleBlitzState
    pc_plan: PerfectClearPlan | None


@dataclass(frozen=True)
class BlitzResult:
    score: int
    level: int
    lines_cleared: int
    pieces_placed: int
    total_kappa: int
    total_frames: int
    all_clears: int
    records: tuple[BlitzPlacementRecord, ...]
    unsupported_pc_boundaries: tuple[VisibleBlitzState, ...]


@dataclass(frozen=True)
class BlitzLockScoreDivergence:
    lock_index: int
    expected_score_delta: int
    actual_score_delta: int
    expected_total_score: int
    actual_total_score: int
    expected_spin_kind: SpinKind
    actual_spin_kind: SpinKind
    expected_hard_drop_cells: int
    actual_hard_drop_cells: int
    expected_soft_drop_cells: int
    actual_soft_drop_cells: int


@dataclass(frozen=True)
class BlitzBotConfig:
    preview_pieces: int = VISIBLE_PREVIEW_PIECES
    pc_nodes: int = 500
    pc_family_prefix_locks: int = 0
    macro_pc: bool = False
    macro_max_locks: int = 10
    macro_candidate_limit: int = 32
    macro_max_states: int = 2_000
    macro_min_probability: float = 1.0
    macro_phase_routes: bool = True
    macro_tail_limit: int | None = 2_520
    macro_loop_weight: float = 0.0
    macro_loop_tail_limit: int | None = 420
    macro_commit_route: bool = False
    rust_pc: bool = False
    rust_pc_max_locks: int = 15
    rust_pc_max_lines: int = 6
    rust_pc_tail_limit: int = 60
    rust_pc_candidate_limit: int = 32
    rust_pc_max_states: int = 5_000
    rust_pc_min_probability: float = 0.0
    rust_pc_allow_exhausted: bool = True
    rust_pc_signatures: str = DEFAULT_RUST_PC_SIGNATURES
    rust_bridge_pc: bool = False
    rust_bridge_unseen_length: int = 5
    rust_bridge_tail_limit: int | None = 16
    rust_bridge_first_candidate_limit: int = 12
    rust_bridge_max_locks: int = 3
    rust_bridge_beam_width: int = 80
    rust_bridge_candidate_limit: int = 24
    rust_bridge_check_limit: int = 20
    rust_bridge_check_min_depth: int = 1
    rust_bridge_pc_max_locks: int = 15
    rust_bridge_pc_max_lines: int = 6
    rust_bridge_min_probability: float = 0.0
    symbolic_pc: bool = False
    symbolic_shape_pc: bool = False
    symbolic_max_locks: int = 10
    symbolic_candidate_limit: int = 24
    symbolic_max_states: int = 2_000
    symbolic_min_probability: float = 1.0
    symbolic_soft_drop: bool = False
    adaptive_pc: bool = False
    adaptive_tree: bool = False
    adaptive_unseen_length: int = 5
    adaptive_max_locks: int = 10
    adaptive_tree_depth: int = 3
    adaptive_candidate_limit: int = 48
    adaptive_continuation_limit: int | None = 48
    adaptive_min_probability: float = 0.0
    adaptive_tree_min_probability: float = 1.0
    adaptive_tree_intermediate: bool = False
    geometric_pc: bool = True
    geometric_max_locks: int = 10
    geometric_candidate_limit: int = 12
    geometric_tail_limit: int | None = 8
    geometric_min_probability: float = 0.0
    geometric_max_states: int = 200
    fallback_depth: int = 1
    fallback_width: int = 40
    fast_fallback: bool = True
    allow_hold: bool = True
    handling: HandlingProfile = DEFAULT_HANDLING


@dataclass(frozen=True)
class BlitzDecision:
    lock: LegalLock
    pc_plan: PerfectClearPlan | None
    visible_state: VisibleBlitzState
    source: str

    @property
    def inputs(self) -> tuple[str, ...]:
        return self.lock.input_sequence


@dataclass(frozen=True)
class _RustPcCommitment:
    signature: tuple[int, ...]
    max_locks: int
    start_lock_count: int


def first_replay_score_divergence(
    result: BlitzResult,
    reference_board: Board,
) -> BlitzLockScoreDivergence | None:
    """Return the first lock whose modeled score differs from a replay run."""
    expected_state = BlitzScoreState()
    for lock_index, (record, metadata) in enumerate(
        zip(result.records, reference_board.lock_metadata),
        start=1,
    ):
        expected_state, expected_score = score_lock_metadata(expected_state, metadata)
        if expected_score.total == record.score_delta:
            continue
        return BlitzLockScoreDivergence(
            lock_index=lock_index,
            expected_score_delta=expected_score.total,
            actual_score_delta=record.score_delta,
            expected_total_score=expected_state.score,
            actual_total_score=record.total_score,
            expected_spin_kind=metadata.spin_kind,
            actual_spin_kind=record.spin_kind,
            expected_hard_drop_cells=metadata.hard_drop_cells,
            actual_hard_drop_cells=record.hard_drop_cells,
            expected_soft_drop_cells=metadata.soft_drop_cells,
            actual_soft_drop_cells=record.soft_drop_cells,
        )
    return None


def _has_intermediate_clear_since_last_pc(board: Board) -> bool:
    for metadata in reversed(board.lock_metadata):
        if metadata.all_clear:
            return False
        if metadata.lines_cleared:
            return True
    return False


def _parse_rust_pc_signature(value: str) -> tuple[int, ...]:
    if not value or value == "any":
        return ()
    return tuple(int(part) for part in value.split("+") if part)


def _remaining_rust_pc_target(
    board: Board,
    commitment: _RustPcCommitment,
) -> tuple[tuple[int, ...], int] | None:
    locks = board.lock_metadata[commitment.start_lock_count:]
    if len(locks) >= commitment.max_locks:
        return None
    signature_index = 0
    for metadata in locks:
        if metadata.lines_cleared <= 0:
            continue
        if (
            signature_index >= len(commitment.signature)
            or metadata.lines_cleared != commitment.signature[signature_index]
        ):
            return None
        signature_index += 1
    remaining_signature = commitment.signature[signature_index:]
    remaining_locks = commitment.max_locks - len(locks)
    if not remaining_signature or remaining_locks <= 0:
        return None
    return remaining_signature, remaining_locks


def _choose_visible_pc_plan(
    board: Board,
    *,
    preview_pieces: int,
    pc_nodes: int,
    allow_hold: bool,
    handling: HandlingProfile,
) -> PerfectClearPlan | None:
    visible = visible_player_board(board, preview_pieces=preview_pieces)
    pc_plan = solve_visible_two_line_pc(
        visible,
        allow_hold=allow_hold,
        handling=handling,
        max_nodes=pc_nodes,
    )
    if pc_plan is None:
        pc_plan = solve_visible_four_line_pc(
            visible,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=pc_nodes,
        )
    if (
        pc_plan is None
        and occupied_cell_count(visible) > 0
        and _has_intermediate_clear_since_last_pc(board)
    ):
        pc_plan = solve_visible_pc_completion(
            visible,
            max_locks=2,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=min(pc_nodes, _VISIBLE_COMPLETION_NODES),
        )
    return pc_plan


def choose_blitz_lock(
    board: Board,
    *,
    score_state: BlitzScoreState | None = None,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
    pc_nodes: int = 500,
    pc_routes: tuple[PcRoute, ...] = (),
    active_pc_route: PcRoute | None = None,
    fallback_depth: int = 1,
    fallback_width: int = 40,
    fast_fallback: bool = True,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> tuple[LegalLock, PerfectClearPlan | None] | None:
    visible = visible_player_board(board, preview_pieces=preview_pieces)
    if pc_routes:
        route_lock = choose_pc_route_lock(
            visible,
            routes=pc_routes,
            active_route=active_pc_route,
            allow_hold=allow_hold,
            handling=handling,
        )
        if route_lock is not None:
            return route_lock, None
    pc_plan = _choose_visible_pc_plan(
        board,
        preview_pieces=preview_pieces,
        pc_nodes=pc_nodes,
        allow_hold=allow_hold,
        handling=handling,
    )
    if pc_plan is not None and pc_plan.first_lock is not None:
        return pc_plan.first_lock, pc_plan

    pco_lock = choose_standard_pco_lock(
        visible,
        allow_hold=allow_hold,
        handling=handling,
    )
    if pco_lock is not None:
        return pco_lock, None

    if fast_fallback:
        fast = choose_fast_blitz_lock(
            visible,
            score_state=score_state,
            allow_hold=allow_hold,
            handling=handling,
        )
        if fast is not None:
            return fast, None

    fallback = beam_search_40l_any(
        visible,
        depth=fallback_depth,
        width=fallback_width,
        allow_hold=allow_hold,
        handling=handling,
    )
    if fallback is None:
        return None
    return fallback, None


class BlitzBot:
    """Stateful live BLITZ policy.

    Call `choose` once per placement with the board state visible to the
    player. The bot keeps only route/freestyle-prefix state between calls; it
    does not require or inspect queue pieces beyond the configured preview.
    """

    def __init__(
        self,
        *,
        pc_routes: tuple[PcRoute, ...] = (),
        pc_library: PcTransitionLibrary | None = None,
        policy: BlitzPolicy | None = None,
        config: BlitzBotConfig | None = None,
        recovery_policy=None,
    ) -> None:
        self.config = config or BlitzBotConfig()
        self.pc_library = pc_library or PcTransitionLibrary(pc_routes)
        self.pc_routes = self.pc_library.routes
        self.policy = policy
        self.recovery_policy = recovery_policy
        self.active_pc_route: PcRoute | None = None
        self.active_family_prefix_locks: tuple[LegalLock, ...] = ()
        self.active_rust_pc: _RustPcCommitment | None = None
        self.unsupported_pc_boundaries: list[VisibleBlitzState] = []

    @classmethod
    def from_route_json(
        cls,
        path: str,
        *,
        config: BlitzBotConfig | None = None,
    ) -> BlitzBot:
        return cls(pc_routes=load_pc_routes_json(path), config=config)

    @classmethod
    def from_policy_json(
        cls,
        path: str,
        *,
        config: BlitzBotConfig | None = None,
    ) -> BlitzBot:
        return cls(policy=load_blitz_policy_json(path), config=config)

    def choose(
        self,
        board: Board,
        *,
        score_state: BlitzScoreState | None = None,
    ) -> BlitzDecision | None:
        if self.recovery_policy is not None:
            recovery_decision = self.recovery_policy.choose(
                board, score_state=score_state
            )
            if recovery_decision is None:
                return None
            return BlitzDecision(
                lock=recovery_decision.lock,
                pc_plan=recovery_decision.pc_plan,
                visible_state=visible_blitz_state(
                    board, preview_pieces=self.config.preview_pieces
                ),
                source=recovery_decision.source,
            )
        config = self.config
        family_prefix_lock: LegalLock | None = None
        source = "fallback"
        visible_state = visible_blitz_state(
            board,
            preview_pieces=config.preview_pieces,
        )
        at_empty_boundary = occupied_cell_count(board) == 0
        if at_empty_boundary and self.active_rust_pc is not None:
            self.active_rust_pc = None
        if config.rust_pc and self.active_rust_pc is not None:
            remaining = _remaining_rust_pc_target(board, self.active_rust_pc)
            if remaining is None:
                self.active_rust_pc = None
            else:
                remaining_signature, remaining_locks = remaining
                rust_follow = choose_rust_pc_continuation_lock(
                    board,
                    remaining_signature=remaining_signature,
                    remaining_locks=remaining_locks,
                    preview_pieces=config.preview_pieces,
                    tail_limit=config.rust_pc_tail_limit,
                    candidate_limit=config.rust_pc_candidate_limit,
                    max_states=config.rust_pc_max_states,
                    min_probability=config.rust_pc_min_probability,
                    allow_exhausted=config.rust_pc_allow_exhausted,
                    allow_hold=config.allow_hold,
                    handling=config.handling,
                )
                if rust_follow is not None:
                    candidate = rust_follow.candidate
                    return BlitzDecision(
                        lock=rust_follow.lock,
                        pc_plan=None,
                        visible_state=visible_state,
                        source=(
                            f"rust-pc-follow:{candidate.signature}:"
                            f"{candidate.successes}/{candidate.tested}"
                        ),
                    )
        if self.policy is not None and at_empty_boundary:
            policy_action = self.policy.action_for_board(
                visible_player_board(
                    board,
                    preview_pieces=config.preview_pieces,
                )
            )
            if policy_action is not None:
                lock = _policy_action_lock(
                    board,
                    policy_action,
                    allow_hold=config.allow_hold,
                    handling=config.handling,
                )
                if lock is not None:
                    return BlitzDecision(
                        lock=lock,
                        pc_plan=None,
                        visible_state=visible_state,
                        source=f"policy:{policy_action.source}",
                    )
        if config.rust_pc and at_empty_boundary:
            rust_choice = choose_rust_pc_lock(
                board,
                preview_pieces=config.preview_pieces,
                max_locks=config.rust_pc_max_locks,
                max_lines=config.rust_pc_max_lines,
                tail_limit=config.rust_pc_tail_limit,
                candidate_limit=config.rust_pc_candidate_limit,
                max_states=config.rust_pc_max_states,
                signatures=config.rust_pc_signatures,
                min_probability=config.rust_pc_min_probability,
                allow_exhausted=config.rust_pc_allow_exhausted,
                allow_hold=config.allow_hold,
                handling=config.handling,
            )
            if rust_choice is not None:
                candidate = rust_choice.candidate
                signature = _parse_rust_pc_signature(candidate.signature)
                if signature:
                    self.active_rust_pc = _RustPcCommitment(
                        signature=signature,
                        max_locks=candidate.goal_locks,
                        start_lock_count=len(board.lock_metadata),
                    )
                return BlitzDecision(
                    lock=rust_choice.lock,
                    pc_plan=None,
                    visible_state=visible_state,
                    source=(
                        f"rust-pc:{candidate.signature}:"
                        f"{candidate.successes}/{candidate.tested}"
                    ),
                )
        if self.active_family_prefix_locks:
            family_prefix_lock = self.active_family_prefix_locks[0]
            self.active_family_prefix_locks = self.active_family_prefix_locks[1:]
            source = "family-prefix"

        at_pc_boundary = at_empty_boundary
        if self.pc_routes and at_pc_boundary:
            self.active_family_prefix_locks = ()
            visible_board = visible_player_board(
                board,
                preview_pieces=config.preview_pieces,
            )
            candidate_routes = self.pc_library.routes_for_board(visible_board)
            self.active_pc_route = (
                select_pc_route(
                    visible_board,
                    routes=candidate_routes,
                    allow_hold=config.allow_hold,
                    handling=config.handling,
                )
                if candidate_routes
                else None
            )
            if self.active_pc_route is None:
                self.unsupported_pc_boundaries.append(visible_state)
                if config.pc_family_prefix_locks > 0:
                    candidates = rank_family_prefix_locks(
                        board,
                        self.pc_library,
                        prefix_locks=config.pc_family_prefix_locks,
                        allow_hold=config.allow_hold,
                        handling=config.handling,
                    )
                    if candidates:
                        family_prefix_lock = candidates[0].lock
                        self.active_family_prefix_locks = candidates[0].locks[1:]
                        source = "family-prefix"
            else:
                source = "route"

        choice: tuple[LegalLock, PerfectClearPlan | None] | None = None
        if family_prefix_lock is not None:
            choice = (family_prefix_lock, None)
        elif self.active_pc_route is None:
            visible_pc_plan = _choose_visible_pc_plan(
                board,
                preview_pieces=config.preview_pieces,
                pc_nodes=config.pc_nodes,
                allow_hold=config.allow_hold,
                handling=config.handling,
            )
            if visible_pc_plan is not None and visible_pc_plan.first_lock is not None:
                source = "visible-pc"
                choice = (visible_pc_plan.first_lock, visible_pc_plan)
            if choice is None and config.macro_pc and self.pc_routes:
                macro = choose_route_macro_pc_lock(
                    board,
                    self.pc_library,
                    max_locks=config.macro_max_locks,
                    candidate_limit=config.macro_candidate_limit,
                    preview_pieces=config.preview_pieces,
                    min_probability=config.macro_min_probability,
                    allow_hold=config.allow_hold,
                    handling=config.handling,
                    max_states=config.macro_max_states,
                    include_phase_routes=config.macro_phase_routes,
                    tail_limit=config.macro_tail_limit,
                    loop_weight=config.macro_loop_weight,
                    loop_tail_limit=config.macro_loop_tail_limit,
                )
                if macro is not None:
                    source = (
                        "macro-pc:"
                        f"{macro.probability:.2f}/"
                        f"{macro.loop_probability:.2f}l/"
                        f"{macro.support_count}r/"
                        f"{macro.searched_states}s"
                    )
                    choice = (macro.lock, None)
                    if config.macro_commit_route:
                        self.active_pc_route = macro.route
            if choice is None and config.geometric_pc:
                geometric = choose_geometric_pc_lock(
                    board,
                    max_locks=config.geometric_max_locks,
                    candidate_limit=config.geometric_candidate_limit,
                    tail_limit=config.geometric_tail_limit,
                    min_probability=config.geometric_min_probability,
                    preview_pieces=config.preview_pieces,
                    allow_hold=config.allow_hold,
                    handling=config.handling,
                    max_states=config.geometric_max_states,
                )
                if geometric is not None:
                    source = (
                        "geometry-pc:"
                        f"{geometric.successful_tails}/{geometric.tested_tails}/"
                        f"{geometric.searched_states}s"
                    )
                    choice = (geometric.lock, None)
            if choice is None and config.symbolic_shape_pc:
                symbolic = choose_shape_symbolic_pc_lock(
                    board,
                    max_locks=config.symbolic_max_locks,
                    candidate_limit=config.symbolic_candidate_limit,
                    preview_pieces=config.preview_pieces,
                    allow_hold=config.allow_hold,
                    handling=config.handling,
                    max_nodes=config.pc_nodes,
                    max_states=config.symbolic_max_states,
                    min_probability=config.symbolic_min_probability,
                    include_soft_drop=config.symbolic_soft_drop,
                )
                if symbolic is not None:
                    source = (
                        "shape-pc:"
                        f"{symbolic.total_locks}p/"
                        f"{symbolic.total_lines}L/"
                        f"{symbolic.win_probability:.2f}/"
                        f"{symbolic.searched_states}s"
                    )
                    choice = (symbolic.lock, None)
            if choice is None and config.symbolic_pc:
                symbolic = choose_symbolic_pc_lock(
                    board,
                    max_locks=config.symbolic_max_locks,
                    candidate_limit=config.symbolic_candidate_limit,
                    preview_pieces=config.preview_pieces,
                    allow_hold=config.allow_hold,
                    handling=config.handling,
                    max_nodes=config.pc_nodes,
                    max_states=config.symbolic_max_states,
                    min_probability=config.symbolic_min_probability,
                    include_soft_drop=config.symbolic_soft_drop,
                )
                if symbolic is not None:
                    source = (
                        "symbolic-pc:"
                        f"{symbolic.total_locks}p/"
                        f"{symbolic.total_lines}L/"
                        f"{symbolic.win_probability:.2f}/"
                        f"{symbolic.searched_states}s"
                    )
                    choice = (symbolic.lock, None)
            if choice is None and config.adaptive_pc:
                belief = (
                    choose_belief_pc_lock(
                        board,
                        unseen_length=config.adaptive_unseen_length,
                        max_locks=config.adaptive_max_locks,
                        decision_depth=config.adaptive_tree_depth,
                        candidate_limit=config.adaptive_candidate_limit,
                        continuation_limit=config.adaptive_continuation_limit,
                        min_probability=config.adaptive_tree_min_probability,
                        allow_hold=config.allow_hold,
                        handling=config.handling,
                        max_nodes=config.pc_nodes,
                        allow_intermediate=config.adaptive_tree_intermediate,
                    )
                    if config.adaptive_tree
                    else None
                )
                if belief is not None:
                    source = (
                        "belief-pc:"
                        f"{belief.solved_tails}/{belief.tested_tails}"
                    )
                    choice = (belief.lock, None)
            if choice is None:
                if config.adaptive_pc:
                    adaptive = choose_adaptive_pc_lock(
                        board,
                        unseen_length=config.adaptive_unseen_length,
                        max_locks=config.adaptive_max_locks,
                        candidate_limit=config.adaptive_candidate_limit,
                        continuation_limit=config.adaptive_continuation_limit,
                        min_probability=config.adaptive_min_probability,
                        allow_hold=config.allow_hold,
                        handling=config.handling,
                        max_nodes=config.pc_nodes,
                    )
                    if adaptive is not None:
                        source = (
                            "adaptive-pc:"
                            f"{adaptive.shape_pc_tails}/{adaptive.tested_tails}"
                        )
                        choice = (adaptive.lock, None)
            if choice is None and config.rust_bridge_pc:
                bridge = choose_rust_pc_bridge_lock(
                    board,
                    unseen_length=config.rust_bridge_unseen_length,
                    continuation_limit=config.rust_bridge_tail_limit,
                    first_candidate_limit=config.rust_bridge_first_candidate_limit,
                    min_probability=config.rust_bridge_min_probability,
                    max_bridge_locks=config.rust_bridge_max_locks,
                    bridge_beam_width=config.rust_bridge_beam_width,
                    bridge_candidate_limit=config.rust_bridge_candidate_limit,
                    bridge_check_limit=config.rust_bridge_check_limit,
                    bridge_check_min_depth=config.rust_bridge_check_min_depth,
                    preview_pieces=config.preview_pieces,
                    pc_max_locks=config.rust_bridge_pc_max_locks,
                    pc_max_lines=config.rust_bridge_pc_max_lines,
                    pc_candidate_limit=config.rust_pc_candidate_limit,
                    pc_max_states=config.rust_pc_max_states,
                    signatures=config.rust_pc_signatures,
                    allow_hold=config.allow_hold,
                    handling=config.handling,
                )
                if bridge is not None:
                    source = (
                        "rust-bridge:"
                        f"{bridge.solved_tails}/{bridge.tested_tails}/"
                        f"{bridge.solved_probability:.2f}"
                    )
                    choice = (bridge.lock, None)
        if choice is None:
            choice = choose_blitz_lock(
                board,
                score_state=score_state,
                preview_pieces=config.preview_pieces,
                pc_nodes=config.pc_nodes,
                pc_routes=self.pc_routes,
                active_pc_route=self.active_pc_route,
                fallback_depth=config.fallback_depth,
                fallback_width=config.fallback_width,
                fast_fallback=config.fast_fallback,
                allow_hold=config.allow_hold,
                handling=config.handling,
            )
        if choice is None:
            return None

        lock, pc_plan = choice
        if pc_plan is not None:
            source = "visible-pc"
        if lock.board.lock_metadata and lock.board.lock_metadata[-1].all_clear:
            self.active_pc_route = None
            self.active_family_prefix_locks = ()
        return BlitzDecision(
            lock=lock,
            pc_plan=pc_plan,
            visible_state=visible_state,
            source=source,
        )

    def choose_inputs(self, board: Board) -> tuple[str, ...] | None:
        decision = self.choose(board)
        return None if decision is None else decision.inputs


class BlitzSession:
    def __init__(
        self,
        queue: list[str],
        *,
        preview_pieces: int = VISIBLE_PREVIEW_PIECES,
        pc_nodes: int = 500,
        pc_routes: tuple[PcRoute, ...] = (),
        pc_library: PcTransitionLibrary | None = None,
        policy: BlitzPolicy | None = None,
        pc_family_prefix_locks: int = 0,
        macro_pc: bool = False,
        macro_max_locks: int = 10,
        macro_candidate_limit: int = 32,
        macro_max_states: int = 2_000,
        macro_min_probability: float = 1.0,
        macro_phase_routes: bool = True,
        macro_tail_limit: int | None = 2_520,
        macro_loop_weight: float = 0.0,
        macro_loop_tail_limit: int | None = 420,
        macro_commit_route: bool = False,
        rust_pc: bool = False,
        rust_pc_max_locks: int = 15,
        rust_pc_max_lines: int = 6,
        rust_pc_tail_limit: int = 60,
        rust_pc_candidate_limit: int = 32,
        rust_pc_max_states: int = 5_000,
        rust_pc_min_probability: float = 0.0,
        rust_pc_allow_exhausted: bool = True,
        rust_pc_signatures: str = DEFAULT_RUST_PC_SIGNATURES,
        rust_bridge_pc: bool = False,
        rust_bridge_unseen_length: int = 5,
        rust_bridge_tail_limit: int | None = 16,
        rust_bridge_first_candidate_limit: int = 12,
        rust_bridge_max_locks: int = 3,
        rust_bridge_beam_width: int = 80,
        rust_bridge_candidate_limit: int = 24,
        rust_bridge_check_limit: int = 20,
        rust_bridge_check_min_depth: int = 1,
        rust_bridge_pc_max_locks: int = 15,
        rust_bridge_pc_max_lines: int = 6,
        rust_bridge_min_probability: float = 0.0,
        symbolic_pc: bool = False,
        symbolic_shape_pc: bool = False,
        symbolic_max_locks: int = 10,
        symbolic_candidate_limit: int = 24,
        symbolic_max_states: int = 2_000,
        symbolic_min_probability: float = 1.0,
        symbolic_soft_drop: bool = False,
        adaptive_pc: bool = False,
        adaptive_tree: bool = False,
        adaptive_unseen_length: int = 5,
        adaptive_max_locks: int = 10,
        adaptive_tree_depth: int = 3,
        adaptive_candidate_limit: int = 48,
        adaptive_continuation_limit: int | None = 48,
        adaptive_min_probability: float = 0.0,
        adaptive_tree_min_probability: float = 1.0,
        adaptive_tree_intermediate: bool = False,
        geometric_pc: bool = True,
        geometric_max_locks: int = 10,
        geometric_candidate_limit: int = 12,
        geometric_tail_limit: int | None = 8,
        geometric_min_probability: float = 0.0,
        geometric_max_states: int = 200,
        fallback_depth: int = 1,
        fallback_width: int = 40,
        fast_fallback: bool = True,
        allow_hold: bool = True,
        handling: HandlingProfile = DEFAULT_HANDLING,
        frame_limit: int = BLITZ_FRAMES,
    ) -> None:
        self.board = Board(queue)
        self.score_state = BlitzScoreState()
        self.bot = BlitzBot(
            pc_routes=pc_routes,
            pc_library=pc_library,
            policy=policy,
            config=BlitzBotConfig(
                preview_pieces=preview_pieces,
                pc_nodes=pc_nodes,
                pc_family_prefix_locks=pc_family_prefix_locks,
                macro_pc=macro_pc,
                macro_max_locks=macro_max_locks,
                macro_candidate_limit=macro_candidate_limit,
                macro_max_states=macro_max_states,
                macro_min_probability=macro_min_probability,
                macro_phase_routes=macro_phase_routes,
                macro_tail_limit=macro_tail_limit,
                macro_loop_weight=macro_loop_weight,
                macro_loop_tail_limit=macro_loop_tail_limit,
                macro_commit_route=macro_commit_route,
                rust_pc=rust_pc,
                rust_pc_max_locks=rust_pc_max_locks,
                rust_pc_max_lines=rust_pc_max_lines,
                rust_pc_tail_limit=rust_pc_tail_limit,
                rust_pc_candidate_limit=rust_pc_candidate_limit,
                rust_pc_max_states=rust_pc_max_states,
                rust_pc_min_probability=rust_pc_min_probability,
                rust_pc_allow_exhausted=rust_pc_allow_exhausted,
                rust_pc_signatures=rust_pc_signatures,
                rust_bridge_pc=rust_bridge_pc,
                rust_bridge_unseen_length=rust_bridge_unseen_length,
                rust_bridge_tail_limit=rust_bridge_tail_limit,
                rust_bridge_first_candidate_limit=rust_bridge_first_candidate_limit,
                rust_bridge_max_locks=rust_bridge_max_locks,
                rust_bridge_beam_width=rust_bridge_beam_width,
                rust_bridge_candidate_limit=rust_bridge_candidate_limit,
                rust_bridge_check_limit=rust_bridge_check_limit,
                rust_bridge_check_min_depth=rust_bridge_check_min_depth,
                rust_bridge_pc_max_locks=rust_bridge_pc_max_locks,
                rust_bridge_pc_max_lines=rust_bridge_pc_max_lines,
                rust_bridge_min_probability=rust_bridge_min_probability,
                symbolic_pc=symbolic_pc,
                symbolic_shape_pc=symbolic_shape_pc,
                symbolic_max_locks=symbolic_max_locks,
                symbolic_candidate_limit=symbolic_candidate_limit,
                symbolic_max_states=symbolic_max_states,
                symbolic_min_probability=symbolic_min_probability,
                symbolic_soft_drop=symbolic_soft_drop,
                adaptive_pc=adaptive_pc,
                adaptive_tree=adaptive_tree,
                adaptive_unseen_length=adaptive_unseen_length,
                adaptive_max_locks=adaptive_max_locks,
                adaptive_tree_depth=adaptive_tree_depth,
                adaptive_candidate_limit=adaptive_candidate_limit,
                adaptive_continuation_limit=adaptive_continuation_limit,
                adaptive_min_probability=adaptive_min_probability,
                adaptive_tree_min_probability=adaptive_tree_min_probability,
                adaptive_tree_intermediate=adaptive_tree_intermediate,
                geometric_pc=geometric_pc,
                geometric_max_locks=geometric_max_locks,
                geometric_candidate_limit=geometric_candidate_limit,
                geometric_tail_limit=geometric_tail_limit,
                geometric_min_probability=geometric_min_probability,
                geometric_max_states=geometric_max_states,
                fallback_depth=fallback_depth,
                fallback_width=fallback_width,
                fast_fallback=fast_fallback,
                allow_hold=allow_hold,
                handling=handling,
            ),
        )
        self.unsupported_pc_boundaries = self.bot.unsupported_pc_boundaries
        self.handling = handling
        self.frame_limit = frame_limit

    def step(self) -> BlitzPlacementRecord | None:
        decision = self.bot.choose(self.board, score_state=self.score_state)
        if decision is None:
            return None
        lock = decision.lock
        if self.score_state.frames_elapsed + lock.frames > self.frame_limit:
            return None

        next_board = replay_inputs(self.board, lock.input_sequence, handling=self.handling)
        if not next_board.lock_history:
            raise ValueError("BLITZ input sequence did not lock a piece")
        metadata = next_board.lock_metadata[-1]
        previous_score = self.score_state.score
        next_score, _scored = score_lock_metadata(
            self.score_state,
            metadata,
            frames=lock.frames,
        )
        self.board = next_board
        self.score_state = next_score
        if metadata.all_clear:
            self.bot.active_pc_route = None
            self.bot.active_family_prefix_locks = ()
        piece, rot, row, col, cleared = next_board.lock_history[-1]
        return BlitzPlacementRecord(
            piece=piece,
            final_rot=rot,
            final_row=row,
            final_col=col,
            source=decision.source,
            inputs=lock.input_sequence,
            kappa=lock.kappa,
            frames=lock.frames,
            lines_cleared=cleared,
            used_hold="hold" in lock.input_sequence,
            all_clear=metadata.all_clear,
            spin_kind=metadata.spin_kind,
            hard_drop_cells=metadata.hard_drop_cells,
            soft_drop_cells=metadata.soft_drop_cells,
            score_delta=next_score.score - previous_score,
            total_score=next_score.score,
            total_lines=next_score.total_lines,
            level=next_score.level,
            visible_state=decision.visible_state,
            pc_plan=decision.pc_plan,
        )

    def run(self, *, max_pieces: int = 700) -> BlitzResult:
        records: list[BlitzPlacementRecord] = []
        while self.board.current is not None and self.score_state.frames_elapsed < self.frame_limit:
            if len(records) >= max_pieces:
                break
            record = self.step()
            if record is None:
                break
            records.append(record)
        return BlitzResult(
            score=self.score_state.score,
            level=self.score_state.level,
            lines_cleared=self.score_state.total_lines,
            pieces_placed=self.board.pieces_placed,
            total_kappa=sum(record.kappa for record in records),
            total_frames=self.score_state.frames_elapsed,
            all_clears=sum(1 for record in records if record.all_clear),
            records=tuple(records),
            unsupported_pc_boundaries=tuple(self.unsupported_pc_boundaries),
        )


def run_blitz_bot_seed(
    seed: int,
    *,
    route_json: str | Path | None = None,
    policy_json: str | Path | None = None,
    pc_routes: tuple[PcRoute, ...] = (),
    policy: BlitzPolicy | None = None,
    config: BlitzBotConfig | None = None,
    queue_len: int = 1800,
    no_szo: bool = False,
    max_pieces: int = 1600,
    frame_limit: int = BLITZ_FRAMES,
) -> BlitzResult:
    """Run the public BLITZ bot policy against a generated TETR.IO seed."""
    if route_json is not None:
        pc_routes = load_pc_routes_json(route_json) + pc_routes
    if policy_json is not None:
        policy = load_blitz_policy_json(policy_json)
    config = config or BlitzBotConfig()
    session = BlitzSession(
        generate_sequence(seed, queue_len, no_szo=no_szo),
        preview_pieces=config.preview_pieces,
        pc_nodes=config.pc_nodes,
        pc_routes=pc_routes,
        policy=policy,
        pc_family_prefix_locks=config.pc_family_prefix_locks,
        macro_pc=config.macro_pc,
        macro_max_locks=config.macro_max_locks,
        macro_candidate_limit=config.macro_candidate_limit,
        macro_max_states=config.macro_max_states,
        macro_min_probability=config.macro_min_probability,
        macro_phase_routes=config.macro_phase_routes,
        macro_tail_limit=config.macro_tail_limit,
        macro_loop_weight=config.macro_loop_weight,
        macro_loop_tail_limit=config.macro_loop_tail_limit,
        macro_commit_route=config.macro_commit_route,
        rust_pc=config.rust_pc,
        rust_pc_max_locks=config.rust_pc_max_locks,
        rust_pc_max_lines=config.rust_pc_max_lines,
        rust_pc_tail_limit=config.rust_pc_tail_limit,
        rust_pc_candidate_limit=config.rust_pc_candidate_limit,
        rust_pc_max_states=config.rust_pc_max_states,
        rust_pc_min_probability=config.rust_pc_min_probability,
        rust_pc_allow_exhausted=config.rust_pc_allow_exhausted,
        rust_pc_signatures=config.rust_pc_signatures,
        rust_bridge_pc=config.rust_bridge_pc,
        rust_bridge_unseen_length=config.rust_bridge_unseen_length,
        rust_bridge_tail_limit=config.rust_bridge_tail_limit,
        rust_bridge_first_candidate_limit=config.rust_bridge_first_candidate_limit,
        rust_bridge_max_locks=config.rust_bridge_max_locks,
        rust_bridge_beam_width=config.rust_bridge_beam_width,
        rust_bridge_candidate_limit=config.rust_bridge_candidate_limit,
        rust_bridge_check_limit=config.rust_bridge_check_limit,
        rust_bridge_check_min_depth=config.rust_bridge_check_min_depth,
        rust_bridge_pc_max_locks=config.rust_bridge_pc_max_locks,
        rust_bridge_pc_max_lines=config.rust_bridge_pc_max_lines,
        rust_bridge_min_probability=config.rust_bridge_min_probability,
        symbolic_pc=config.symbolic_pc,
        symbolic_shape_pc=config.symbolic_shape_pc,
        symbolic_max_locks=config.symbolic_max_locks,
        symbolic_candidate_limit=config.symbolic_candidate_limit,
        symbolic_max_states=config.symbolic_max_states,
        symbolic_min_probability=config.symbolic_min_probability,
        symbolic_soft_drop=config.symbolic_soft_drop,
        adaptive_pc=config.adaptive_pc,
        adaptive_tree=config.adaptive_tree,
        adaptive_unseen_length=config.adaptive_unseen_length,
        adaptive_max_locks=config.adaptive_max_locks,
        adaptive_tree_depth=config.adaptive_tree_depth,
        adaptive_candidate_limit=config.adaptive_candidate_limit,
        adaptive_continuation_limit=config.adaptive_continuation_limit,
        adaptive_min_probability=config.adaptive_min_probability,
        adaptive_tree_min_probability=config.adaptive_tree_min_probability,
        adaptive_tree_intermediate=config.adaptive_tree_intermediate,
        geometric_pc=config.geometric_pc,
        geometric_max_locks=config.geometric_max_locks,
        geometric_candidate_limit=config.geometric_candidate_limit,
        geometric_tail_limit=config.geometric_tail_limit,
        geometric_min_probability=config.geometric_min_probability,
        geometric_max_states=config.geometric_max_states,
        fallback_depth=config.fallback_depth,
        fallback_width=config.fallback_width,
        fast_fallback=config.fast_fallback,
        allow_hold=config.allow_hold,
        handling=config.handling,
        frame_limit=frame_limit,
    )
    return session.run(max_pieces=max_pieces)


def _policy_action_lock(
    board: Board,
    action: BlitzPolicyAction,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
) -> LegalLock | None:
    from ..input_planner import cached_legal_locks

    visible = visible_player_board(board)
    for lock in cached_legal_locks(
        visible,
        allow_hold=allow_hold,
        handling=handling,
        include_soft_drop=True,
    ):
        if (
            lock.final_state == action.final_state
            and lock.input_sequence == action.inputs
        ):
            return lock
    return None
