from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import subprocess

from ttr.board import BOARD_COLS, Board
from ttr.prng import generate_sequence

from ..blitz_score import BlitzScoreState, score_lock_metadata
from ..cost import DEFAULT_HANDLING, HandlingProfile, clone_board, replay_inputs
from ..input_planner import LegalLock, cached_legal_locks
from .pc_solver import solve_line_clear_sequence_pc
from .patterns import PcRouteObservation
from .policy import BlitzPolicy, BlitzPolicyAction, BlitzPolicyEntry
from .visibility import possible_unseen_sequence_count, sampled_possible_unseen_sequences, visible_blitz_state
from .visibility import VISIBLE_PREVIEW_PIECES, visible_player_board


DEFAULT_RUST_PC_SIGNATURES = "1+1+2,2+2,1+3,4,2+2+2,2+1+1+2,2+2+1+1"


@dataclass(frozen=True)
class RustPcRankCandidate:
    piece: str
    rot: int
    row: int
    col: int
    used_hold: bool
    goal_locks: int
    goal_lines: int
    signature: str
    successes: int
    tested: int
    states: int
    exhausted: bool

    @property
    def probability(self) -> float:
        if self.tested <= 0:
            return 0.0
        return self.successes / self.tested

    @property
    def final_state(self) -> tuple[str, int, int, int]:
        return (self.piece, self.rot, self.row, self.col)


@dataclass(frozen=True)
class RustPcRankResult:
    current: str
    hold: str | None
    preview: str
    bag_index: int
    candidates: tuple[RustPcRankCandidate, ...]


@dataclass(frozen=True)
class RustPcSolveLock:
    piece: str
    rot: int
    row: int
    col: int
    used_hold: bool
    lines_cleared: int

    @property
    def final_state(self) -> tuple[str, int, int, int]:
        return (self.piece, self.rot, self.row, self.col)


@dataclass(frozen=True)
class RustPcSolvedPlan:
    goal_locks: int
    goal_lines: int
    signature: str
    tested: int
    states: int
    exhausted: bool
    locks: tuple[RustPcSolveLock, ...]

    @property
    def line_clears(self) -> tuple[int, ...]:
        return tuple(lock.lines_cleared for lock in self.locks if lock.lines_cleared)


@dataclass(frozen=True)
class RustPcSolveResult:
    current: str
    hold: str | None
    preview: str
    bag_index: int
    plans: tuple[RustPcSolvedPlan, ...]


@dataclass(frozen=True)
class RustPcPolicyBuildReport:
    policy: BlitzPolicy
    observations: int
    ranked_observations: int
    entries: int
    rank_failures: int
    filtered_candidates: int
    legal_failures: int
    unrealizable_candidates: int


@dataclass(frozen=True)
class RustPcLockChoice:
    lock: LegalLock
    candidate: RustPcRankCandidate


@dataclass(frozen=True)
class RustPcChainStep:
    pc_index: int
    start_lock: int
    plan: RustPcSolvedPlan
    locks: tuple[LegalLock, ...]
    score_delta: int
    score_after: int
    level_after: int
    lines_after: int

    @property
    def line_clears(self) -> tuple[int, ...]:
        return tuple(
            lock.board.lock_metadata[-1].lines_cleared
            for lock in self.locks
            if lock.board.lock_metadata[-1].lines_cleared
        )


@dataclass(frozen=True)
class RustPcChainResult:
    steps: tuple[RustPcChainStep, ...]
    final_board: Board
    score_state: BlitzScoreState
    stopped_reason: str

    @property
    def all_clears(self) -> int:
        return len(self.steps)

    @property
    def locks(self) -> int:
        return sum(len(step.locks) for step in self.steps)

    @property
    def score(self) -> int:
        return self.score_state.score


@dataclass(frozen=True)
class RustPcBridgeResult:
    bridge_locks: tuple[LegalLock, ...]
    pc_plan: RustPcSolvedPlan
    pc_locks: tuple[LegalLock, ...]
    region_lines: int
    final_board: Board
    score_state: BlitzScoreState
    stopped_reason: str = "found"
    checked: int = 0
    expanded: int = 0
    depth: int = 0

    @property
    def all_clears(self) -> int:
        return 1 if self.pc_locks else 0

    @property
    def locks(self) -> int:
        return len(self.bridge_locks) + len(self.pc_locks)


@dataclass(frozen=True)
class RustPcBridgeCoverageCandidate:
    lock: LegalLock
    consistent_tails: int
    tested_tails: int
    solved_tails: int
    average_bridge_locks: float
    average_pc_locks: float
    checked_states: int
    expanded_states: int

    @property
    def solved_probability(self) -> float:
        if self.tested_tails <= 0:
            return 0.0
        return self.solved_tails / self.tested_tails


@dataclass(frozen=True)
class RustBeliefPcCandidate:
    lock: LegalLock
    consistent_tails: int
    tested_tails: int
    solved_tails: int
    groups: int
    nodes: int
    terminal_checks: int
    exhausted: bool

    @property
    def solved_probability(self) -> float:
        if self.tested_tails <= 0:
            return 0.0
        return self.solved_tails / self.tested_tails


@dataclass(frozen=True)
class _RustPcBridgeProbe:
    found: bool
    bridge_steps: tuple[RustPcSolveLock, ...]
    pc_plan: RustPcSolvedPlan | None
    stopped_reason: str
    checked: int
    expanded: int
    depth: int


@dataclass(frozen=True)
class _EntryBuildAttempt:
    entry: BlitzPolicyEntry | None
    filtered: int
    legal_failures: int
    unrealizable: int


@dataclass(frozen=True)
class _RustPcChainSearch:
    pcs: int
    lines: int
    frames: int
    kappa: int
    items: tuple[tuple[RustPcSolvedPlan, tuple[LegalLock, ...]], ...]
    final_board: Board
    stopped_reason: str


@dataclass(frozen=True)
class _RustPcBridgeState:
    board: Board
    score_state: BlitzScoreState
    locks: tuple[LegalLock, ...]
    kappa: int
    frames: int


def rank_rust_pc_boundary(
    *,
    current: str,
    hold: str | None,
    preview: str,
    bag_index: int,
    initial_mask: int = 0,
    max_locks: int = 15,
    max_lines: int = 6,
    tail_limit: int = 60,
    candidate_limit: int = 32,
    max_states: int = 5_000,
    signatures: str = DEFAULT_RUST_PC_SIGNATURES,
    include_soft_drop: bool = False,
    use_cargo: bool = True,
) -> RustPcRankResult:
    """Rank geometric PC first moves with the local Rust offline core."""
    command = _rust_pc_command(use_cargo=use_cargo)
    command.extend(
        (
            "rank",
            "--current",
            current,
            "--hold",
            "-" if hold is None else hold,
            "--preview",
            preview,
            "--bag-index",
            str(bag_index),
            "--mask",
            str(initial_mask),
            "--max-locks",
            str(max_locks),
            "--max-lines",
            str(max_lines),
            "--tail-limit",
            str(tail_limit),
            "--candidate-limit",
            str(candidate_limit),
            "--max-states",
            str(max_states),
            "--signatures",
            signatures,
            "--soft-drop",
            str(int(include_soft_drop)),
        )
    )
    completed = subprocess.run(
        command,
        cwd=_rust_core_dir(),
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(completed.stdout)
    return RustPcRankResult(
        current=str(data["current"]),
        hold=None if data["hold"] == "-" else str(data["hold"]),
        preview=str(data["preview"]),
        bag_index=int(data["bag_index"]),
        candidates=tuple(_candidate_from_data(item) for item in data["candidates"]),
    )


def solve_rust_pc_boundary(
    *,
    current: str,
    hold: str | None,
    preview: str,
    bag_index: int,
    initial_mask: int = 0,
    max_locks: int = 15,
    max_lines: int = 6,
    tail_limit: int = 1,
    candidate_limit: int = 32,
    max_states: int = 5_000,
    signatures: str = DEFAULT_RUST_PC_SIGNATURES,
    include_soft_drop: bool = False,
    use_cargo: bool = True,
) -> RustPcSolveResult:
    """Return concrete Rust PC witness plans for the current boundary."""
    command = _rust_pc_command(use_cargo=use_cargo)
    command.extend(
        (
            "solve",
            "--current",
            current,
            "--hold",
            "-" if hold is None else hold,
            "--preview",
            preview,
            "--bag-index",
            str(bag_index),
            "--mask",
            str(initial_mask),
            "--max-locks",
            str(max_locks),
            "--max-lines",
            str(max_lines),
            "--tail-limit",
            str(tail_limit),
            "--candidate-limit",
            str(candidate_limit),
            "--max-states",
            str(max_states),
            "--signatures",
            signatures,
            "--soft-drop",
            str(int(include_soft_drop)),
        )
    )
    completed = subprocess.run(
        command,
        cwd=_rust_core_dir(),
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(completed.stdout)
    return RustPcSolveResult(
        current=str(data["current"]),
        hold=None if data["hold"] == "-" else str(data["hold"]),
        preview=str(data["preview"]),
        bag_index=int(data["bag_index"]),
        plans=tuple(_solved_plan_from_data(item) for item in data["plans"]),
    )


def solve_rust_pc_bridge(
    board: Board,
    *,
    max_bridge_locks: int = 4,
    bridge_beam_width: int = 200,
    bridge_candidate_limit: int = 48,
    bridge_check_limit: int = 200,
    bridge_check_min_depth: int = 0,
    preview_pieces: int = 32,
    pc_max_locks: int = 20,
    pc_max_lines: int = 8,
    pc_tail_limit: int = 1,
    pc_candidate_limit: int = 32,
    pc_max_states: int = 5_000,
    signatures: str = "any",
    include_soft_drop: bool = False,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    use_cargo: bool = True,
) -> RustPcBridgeResult | None:
    """Search Rust-internal bridge residues and replay the exact witness plan."""
    probe = _run_rust_pc_bridge_probe(
        board,
        max_bridge_locks=max_bridge_locks,
        bridge_beam_width=bridge_beam_width,
        bridge_candidate_limit=bridge_candidate_limit,
        bridge_check_limit=bridge_check_limit,
        bridge_check_min_depth=bridge_check_min_depth,
        preview_pieces=preview_pieces,
        pc_max_locks=pc_max_locks,
        pc_max_lines=pc_max_lines,
        pc_tail_limit=pc_tail_limit,
        pc_candidate_limit=pc_candidate_limit,
        pc_max_states=pc_max_states,
        signatures=signatures,
        include_soft_drop=include_soft_drop,
        use_cargo=use_cargo,
    )
    if probe is None:
        return None
    return _replay_rust_pc_bridge_probe(
        board,
        probe,
        allow_hold=allow_hold,
        handling=handling,
        include_soft_drop=include_soft_drop,
    )


def _run_rust_pc_bridge_probe(
    board: Board,
    *,
    max_bridge_locks: int,
    bridge_beam_width: int,
    bridge_candidate_limit: int,
    bridge_check_limit: int,
    bridge_check_min_depth: int,
    preview_pieces: int,
    pc_max_locks: int,
    pc_max_lines: int,
    pc_tail_limit: int,
    pc_candidate_limit: int,
    pc_max_states: int,
    signatures: str,
    include_soft_drop: bool,
    use_cargo: bool,
) -> _RustPcBridgeProbe | None:
    visible = visible_blitz_state(board, preview_pieces=preview_pieces)
    if visible.current is None or not visible.preview:
        return None
    initial_mask = _bottom_region_mask(board, pc_max_lines)
    if initial_mask is None:
        return None
    command = _rust_pc_command(use_cargo=use_cargo)
    command.extend(
        (
            "bridge",
            "--current",
            visible.current,
            "--hold",
            "-" if visible.hold is None else visible.hold,
            "--preview",
            "".join(visible.preview),
            "--bag-index",
            str(visible.next_queue_bag_index),
            "--mask",
            str(initial_mask),
            "--max-locks",
            str(pc_max_locks),
            "--max-lines",
            str(pc_max_lines),
            "--tail-limit",
            str(pc_tail_limit),
            "--candidate-limit",
            str(pc_candidate_limit),
            "--max-states",
            str(pc_max_states),
            "--signatures",
            signatures,
            "--soft-drop",
            str(int(include_soft_drop)),
            "--bridge-locks",
            str(max_bridge_locks),
            "--bridge-beam",
            str(bridge_beam_width),
            "--bridge-candidate-limit",
            str(bridge_candidate_limit),
            "--bridge-check-limit",
            str(bridge_check_limit),
            "--bridge-check-min-depth",
            str(bridge_check_min_depth),
        )
    )
    completed = subprocess.run(
        command,
        cwd=_rust_core_dir(),
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(completed.stdout)
    plan_data = data.get("pc_plan")
    pc_plan = _solved_plan_from_data(plan_data) if plan_data is not None else None
    bridge_steps = tuple(_solve_lock_from_data(item) for item in data.get("bridge_locks", ()))
    return _RustPcBridgeProbe(
        found=bool(data.get("found")) and pc_plan is not None,
        bridge_steps=bridge_steps,
        pc_plan=pc_plan,
        stopped_reason=str(data["stopped"]),
        checked=int(data["checked"]),
        expanded=int(data["expanded"]),
        depth=int(data["depth"]),
    )


def _replay_rust_pc_bridge_probe(
    board: Board,
    probe: _RustPcBridgeProbe,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
    include_soft_drop: bool,
) -> RustPcBridgeResult | None:
    if not probe.found or probe.pc_plan is None:
        return None
    replayed_bridge = _replay_rust_locks(
        board,
        probe.bridge_steps,
        allow_hold=allow_hold,
        handling=handling,
        include_soft_drop=include_soft_drop,
        require_all_clear=False,
    )
    if replayed_bridge is None:
        return None
    bridge_board, bridge_locks = replayed_bridge
    replayed_pc = _replay_rust_locks(
        bridge_board,
        probe.pc_plan.locks,
        allow_hold=allow_hold,
        handling=handling,
        include_soft_drop=include_soft_drop,
        require_all_clear=True,
    )
    if replayed_pc is None:
        return None
    final_board, pc_locks = replayed_pc
    score_state = BlitzScoreState()
    for lock in (*bridge_locks, *pc_locks):
        score_state, _scored = score_lock_metadata(
            score_state,
            lock.board.lock_metadata[-1],
            frames=lock.frames,
        )
    return RustPcBridgeResult(
        bridge_locks=bridge_locks,
        pc_plan=probe.pc_plan,
        pc_locks=pc_locks,
        region_lines=probe.pc_plan.goal_lines,
        final_board=final_board,
        score_state=score_state,
        stopped_reason=probe.stopped_reason,
        checked=probe.checked,
        expanded=probe.expanded,
        depth=probe.depth,
    )


def choose_rust_pc_bridge_lock(
    board: Board,
    *,
    unseen_length: int = 5,
    continuation_limit: int | None = 16,
    first_candidate_limit: int = 12,
    min_probability: float = 0.0,
    max_bridge_locks: int = 3,
    bridge_beam_width: int = 80,
    bridge_candidate_limit: int = 24,
    bridge_check_limit: int = 20,
    bridge_check_min_depth: int = 1,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
    pc_max_locks: int = 15,
    pc_max_lines: int = 6,
    pc_candidate_limit: int = 8,
    pc_max_states: int = 800,
    signatures: str = "any",
    include_soft_drop: bool = False,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    use_cargo: bool = True,
) -> RustPcBridgeCoverageCandidate | None:
    candidates = rank_rust_pc_bridge_locks(
        board,
        unseen_length=unseen_length,
        continuation_limit=continuation_limit,
        first_candidate_limit=first_candidate_limit,
        max_bridge_locks=max_bridge_locks,
        bridge_beam_width=bridge_beam_width,
        bridge_candidate_limit=bridge_candidate_limit,
        bridge_check_limit=bridge_check_limit,
        bridge_check_min_depth=bridge_check_min_depth,
        preview_pieces=preview_pieces,
        pc_max_locks=pc_max_locks,
        pc_max_lines=pc_max_lines,
        pc_candidate_limit=pc_candidate_limit,
        pc_max_states=pc_max_states,
        signatures=signatures,
        include_soft_drop=include_soft_drop,
        allow_hold=allow_hold,
        handling=handling,
        use_cargo=use_cargo,
    )
    if not candidates:
        return None
    best = candidates[0]
    if best.solved_tails <= 0 or best.solved_probability < min_probability:
        return None
    return best


def rank_rust_pc_bridge_locks(
    board: Board,
    *,
    unseen_length: int = 5,
    continuation_limit: int | None = 16,
    first_candidate_limit: int = 12,
    max_bridge_locks: int = 3,
    bridge_beam_width: int = 80,
    bridge_candidate_limit: int = 24,
    bridge_check_limit: int = 20,
    bridge_check_min_depth: int = 1,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
    pc_max_locks: int = 15,
    pc_max_lines: int = 6,
    pc_candidate_limit: int = 8,
    pc_max_states: int = 800,
    signatures: str = "any",
    include_soft_drop: bool = False,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    use_cargo: bool = True,
    ) -> tuple[RustPcBridgeCoverageCandidate, ...]:
    """Rank visible bridge first locks by Rust PC-reentry coverage over tails."""
    if (
        unseen_length < 0
        or continuation_limit == 0
        or first_candidate_limit <= 0
        or max_bridge_locks < 0
        or bridge_beam_width <= 0
        or bridge_candidate_limit <= 0
        or bridge_check_limit <= 0
        or pc_max_locks <= 0
        or pc_max_lines <= 0
    ):
        return ()
    state = visible_blitz_state(board, preview_pieces=preview_pieces)
    if state.current is None or not state.preview:
        return ()
    visible = visible_player_board(board, preview_pieces=preview_pieces)
    consistent_tails = possible_unseen_sequence_count(state, unseen_length)
    tail_limit = consistent_tails if continuation_limit is None else continuation_limit
    if tail_limit <= 0:
        return ()
    initial_mask = _bottom_region_mask(board, pc_max_lines)
    if initial_mask is None:
        return ()
    command = _rust_pc_command(use_cargo=use_cargo)
    command.extend(
        (
            "bridge_rank",
            "--current",
            state.current,
            "--hold",
            "-" if state.hold is None else state.hold,
            "--preview",
            "".join(state.preview),
            "--bag-index",
            str(state.next_queue_bag_index),
            "--mask",
            str(initial_mask),
            "--max-locks",
            str(pc_max_locks),
            "--max-lines",
            str(pc_max_lines),
            "--tail-limit",
            str(tail_limit),
            "--candidate-limit",
            str(pc_candidate_limit),
            "--max-states",
            str(pc_max_states),
            "--signatures",
            signatures,
            "--soft-drop",
            str(int(include_soft_drop)),
            "--bridge-locks",
            str(max_bridge_locks),
            "--bridge-beam",
            str(bridge_beam_width),
            "--bridge-candidate-limit",
            str(bridge_candidate_limit),
            "--bridge-check-limit",
            str(bridge_check_limit),
            "--bridge-check-min-depth",
            str(bridge_check_min_depth),
            "--bridge-tail-length",
            str(unseen_length),
            "--bridge-first-candidate-limit",
            str(first_candidate_limit),
        )
    )
    completed = subprocess.run(
        command,
        cwd=_rust_core_dir(),
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(completed.stdout)
    results: list[RustPcBridgeCoverageCandidate] = []
    for item in data.get("candidates", ()):
        if not isinstance(item, dict):
            continue
        step = _solve_lock_from_data(item)
        replayed = _replay_rust_locks(
            visible,
            (step,),
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=include_soft_drop,
            require_all_clear=False,
        )
        if replayed is None:
            continue
        _after, locks = replayed
        if not locks:
            continue
        results.append(
            RustPcBridgeCoverageCandidate(
                lock=locks[0],
                consistent_tails=consistent_tails,
                tested_tails=int(item["tested"]),
                solved_tails=int(item["solved"]),
                average_bridge_locks=float(item["avg_bridge_locks"]),
                average_pc_locks=float(item["avg_pc_locks"]),
                checked_states=int(item["checked"]),
                expanded_states=int(item["expanded"]),
            )
        )
    results.sort(
        key=lambda result: (
            -result.solved_tails,
            result.average_bridge_locks + result.average_pc_locks,
            result.lock.kappa,
            result.lock.frames,
            _bridge_compat_rank(result.lock.board),
            result.lock.input_sequence,
        )
    )
    return tuple(results)


def rank_rust_belief_pc_locks(
    board: Board,
    *,
    unseen_length: int = 5,
    decision_depth: int = 3,
    continuation_limit: int | None = 16,
    tail_prefix: str = "",
    candidate_limit: int = 16,
    branch_limit: int = 4,
    node_limit: int = 0,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
    max_locks: int = 10,
    max_lines: int = 4,
    max_states: int = 500,
    signatures: str = "any",
    include_soft_drop: bool = False,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    use_cargo: bool = True,
    timeout_seconds: float | None = None,
) -> tuple[RustBeliefPcCandidate, ...]:
    """Rank first locks by sampled adaptive Rust mask-PC policy coverage."""
    if (
        unseen_length < 0
        or decision_depth <= 0
        or continuation_limit == 0
        or any(piece not in "IJLOSTZ" for piece in tail_prefix)
        or candidate_limit <= 0
        or branch_limit <= 0
        or node_limit < 0
        or max_locks <= 0
        or max_lines <= 0
        or max_states <= 0
    ):
        return ()
    state = visible_blitz_state(board, preview_pieces=preview_pieces)
    if state.current is None or not state.preview:
        return ()
    visible = visible_player_board(board, preview_pieces=preview_pieces)
    consistent_tails = possible_unseen_sequence_count(state, unseen_length)
    tail_limit = consistent_tails if continuation_limit is None else continuation_limit
    if tail_limit <= 0:
        return ()
    initial_mask = _bottom_region_mask(board, max_lines)
    if initial_mask is None:
        return ()

    command = _rust_pc_command(use_cargo=use_cargo)
    command.extend(
        (
            "belief_rank",
            "--current",
            state.current,
            "--hold",
            "-" if state.hold is None else state.hold,
            "--preview",
            "".join(state.preview),
            "--bag-index",
            str(state.next_queue_bag_index),
            "--mask",
            str(initial_mask),
            "--max-locks",
            str(max_locks),
            "--max-lines",
            str(max_lines),
            "--tail-limit",
            str(tail_limit),
            "--candidate-limit",
            str(candidate_limit),
            "--branch-limit",
            str(branch_limit),
            "--max-states",
            str(max_states),
            "--signatures",
            signatures,
            "--soft-drop",
            str(int(include_soft_drop)),
            "--belief-depth",
            str(decision_depth),
            "--belief-tail-length",
            str(unseen_length),
            "--belief-tail-prefix",
            tail_prefix,
            "--belief-node-limit",
            str(node_limit),
        )
    )
    completed = subprocess.run(
        command,
        cwd=_rust_core_dir(),
        check=True,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    data = json.loads(completed.stdout)
    results: list[RustBeliefPcCandidate] = []
    for item in data.get("candidates", ()):
        if not isinstance(item, dict):
            continue
        step = _solve_lock_from_data(item)
        replayed = _replay_rust_locks(
            visible,
            (step,),
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=include_soft_drop,
            require_all_clear=False,
        )
        if replayed is None:
            continue
        _after, locks = replayed
        if not locks:
            continue
        results.append(
            RustBeliefPcCandidate(
                lock=locks[0],
                consistent_tails=consistent_tails,
                tested_tails=int(item["tested"]),
                solved_tails=int(item["solved"]),
                groups=int(item["groups"]),
                nodes=int(item["nodes"]),
                terminal_checks=int(item["terminal_checks"]),
                exhausted=bool(item.get("exhausted", False)),
            )
        )
    results.sort(
        key=lambda result: (
            -result.solved_tails,
            result.groups,
            result.terminal_checks,
            result.nodes,
            result.lock.kappa,
            result.lock.frames,
            _bridge_compat_rank(result.lock.board),
            result.lock.input_sequence,
        )
    )
    return tuple(results)


def choose_rust_pc_lock(
    board: Board,
    *,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
    max_locks: int = 15,
    max_lines: int = 6,
    tail_limit: int = 60,
    candidate_limit: int = 32,
    max_states: int = 5_000,
    signatures: str = DEFAULT_RUST_PC_SIGNATURES,
    min_probability: float = 0.0,
    allow_exhausted: bool = True,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    use_cargo: bool = True,
) -> RustPcLockChoice | None:
    """Choose a reachable Rust-ranked PC opener for the current visible boundary."""
    state = visible_blitz_state(board, preview_pieces=preview_pieces)
    if state.current is None or not state.preview:
        return None
    try:
        ranked = rank_rust_pc_boundary(
            current=state.current,
            hold=state.hold,
            preview="".join(state.preview),
            bag_index=state.next_queue_bag_index,
            max_locks=max_locks,
            max_lines=max_lines,
            tail_limit=tail_limit,
            candidate_limit=candidate_limit,
            max_states=max_states,
            signatures=signatures,
            use_cargo=use_cargo,
        )
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None

    visible = visible_player_board(board, preview_pieces=preview_pieces)
    for candidate in ranked.candidates:
        if candidate.probability < min_probability:
            continue
        if candidate.exhausted and not allow_exhausted:
            continue
        if candidate.used_hold and not allow_hold:
            continue
        lock = _candidate_lock(
            visible,
            candidate,
            allow_hold=allow_hold,
            handling=handling,
        )
        if lock is not None:
            return RustPcLockChoice(lock=lock, candidate=candidate)
    return None


def choose_rust_pc_continuation_lock(
    board: Board,
    *,
    remaining_signature: tuple[int, ...],
    remaining_locks: int,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
    tail_limit: int = 60,
    candidate_limit: int = 32,
    max_states: int = 5_000,
    min_probability: float = 0.0,
    allow_exhausted: bool = True,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    use_cargo: bool = True,
) -> RustPcLockChoice | None:
    """Choose the next Rust-ranked lock while pursuing an active PC signature."""
    if not remaining_signature or remaining_locks <= 0:
        return None
    state = visible_blitz_state(board, preview_pieces=preview_pieces)
    if state.current is None or not state.preview:
        return None
    region_lines = sum(remaining_signature)
    initial_mask = _bottom_region_mask(board, region_lines)
    if initial_mask is None:
        return None
    try:
        ranked = rank_rust_pc_boundary(
            current=state.current,
            hold=state.hold,
            preview="".join(state.preview),
            bag_index=state.next_queue_bag_index,
            initial_mask=initial_mask,
            max_locks=remaining_locks,
            max_lines=region_lines,
            tail_limit=tail_limit,
            candidate_limit=candidate_limit,
            max_states=max_states,
            signatures=_signature_text(remaining_signature),
            use_cargo=use_cargo,
        )
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None

    visible = visible_player_board(board, preview_pieces=preview_pieces)
    for candidate in ranked.candidates:
        if candidate.probability < min_probability:
            continue
        if candidate.exhausted and not allow_exhausted:
            continue
        if candidate.used_hold and not allow_hold:
            continue
        lock = _candidate_lock(
            visible,
            candidate,
            allow_hold=allow_hold,
            handling=handling,
        )
        if lock is not None:
            return RustPcLockChoice(lock=lock, candidate=candidate)
    return None


def solve_rust_pc_chain(
    board: Board,
    *,
    max_pcs: int = 20,
    max_total_locks: int = 700,
    preview_pieces: int = 16,
    max_locks: int = 15,
    max_lines: int = 6,
    tail_limit: int = 1,
    candidate_limit: int = 32,
    branch_limit: int = 8,
    max_states: int = 5_000,
    signatures: str = DEFAULT_RUST_PC_SIGNATURES,
    include_soft_drop: bool = False,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    use_cargo: bool = True,
    root_initial_mask: int | None = None,
) -> RustPcChainResult:
    """Chain exact Rust witness PCs from a boundary.

    By default the board must be empty (every PC starts and ends all-clear). Pass
    ``root_initial_mask`` to start the *first* PC from a non-empty board whose
    occupied cells all lie in the bottom ``max_lines`` region (e.g. a committed
    opener already placed): the first PC then completes that partial region, and
    every subsequent PC chains from the resulting empty board exactly as usual.
    """
    if max_pcs <= 0 or max_total_locks <= 0:
        return RustPcChainResult((), clone_board(board), BlitzScoreState(), "budget")
    memo: dict[tuple[tuple, int, int], _RustPcChainSearch] = {}

    def search(
        current: Board,
        remaining_pcs: int,
        remaining_locks: int,
        is_root: bool = False,
    ) -> _RustPcChainSearch:
        if remaining_pcs <= 0:
            return _RustPcChainSearch(
                0,
                0,
                0,
                0,
                (),
                clone_board(current),
                "max_pcs",
            )
        if remaining_locks <= 0:
            return _RustPcChainSearch(
                0,
                0,
                0,
                0,
                (),
                clone_board(current),
                "max_total_locks",
            )
        if current.current is None:
            return _RustPcChainSearch(
                0,
                0,
                0,
                0,
                (),
                clone_board(current),
                "queue_exhausted",
            )
        partial_root = is_root and root_initial_mask is not None
        if partial_root:
            node_mask = root_initial_mask
        else:
            if not _board_empty(current):
                return _RustPcChainSearch(
                    0,
                    0,
                    0,
                    0,
                    (),
                    clone_board(current),
                    "nonempty_board",
                )
            node_mask = 0
        # The boundary key ignores the grid, so a non-empty partial root could
        # collide with a later empty node; never memoize the root.
        use_memo = not partial_root
        key = (_chain_boundary_key(current, preview_pieces), remaining_pcs, remaining_locks)
        if use_memo:
            cached = memo.get(key)
            if cached is not None:
                return cached

        state = visible_blitz_state(current, preview_pieces=preview_pieces)
        if state.current is None or not state.preview:
            result = _RustPcChainSearch(
                0,
                0,
                0,
                0,
                (),
                clone_board(current),
                "queue_exhausted",
            )
            if use_memo:
                memo[key] = result
            return result
        try:
            solved = solve_rust_pc_boundary(
                current=state.current,
                hold=state.hold,
                preview="".join(state.preview),
                bag_index=state.next_queue_bag_index,
                initial_mask=node_mask,
                max_locks=min(max_locks, remaining_locks),
                max_lines=max_lines,
                tail_limit=tail_limit,
                candidate_limit=candidate_limit,
                max_states=max_states,
                signatures=signatures,
                include_soft_drop=include_soft_drop,
                use_cargo=use_cargo,
            )
        except (OSError, subprocess.CalledProcessError, ValueError):
            result = _RustPcChainSearch(
                0,
                0,
                0,
                0,
                (),
                clone_board(current),
                "solve_failed",
            )
            if use_memo:
                memo[key] = result
            return result

        best: _RustPcChainSearch | None = None
        accepted = 0
        for plan in solved.plans:
            if plan.goal_locks > remaining_locks:
                continue
            replayed = _replay_rust_pc_plan(
                current,
                plan,
                allow_hold=allow_hold,
                handling=handling,
                include_soft_drop=include_soft_drop,
            )
            if replayed is None:
                continue
            after, locks = replayed
            if not locks or not locks[-1].board.lock_metadata[-1].all_clear:
                continue
            accepted += 1
            child = search(
                after,
                remaining_pcs - 1,
                remaining_locks - len(locks),
            )
            candidate = _RustPcChainSearch(
                pcs=1 + child.pcs,
                lines=plan.goal_lines + child.lines,
                frames=sum(lock.frames for lock in locks) + child.frames,
                kappa=sum(lock.kappa for lock in locks) + child.kappa,
                items=((plan, locks),) + child.items,
                final_board=child.final_board,
                stopped_reason=child.stopped_reason,
            )
            if best is None or _chain_search_key(candidate) > _chain_search_key(best):
                best = candidate
            if branch_limit > 0 and accepted >= branch_limit:
                break

        if best is None:
            best = _RustPcChainSearch(
                0,
                0,
                0,
                0,
                (),
                clone_board(current),
                "no_pc",
            )
        if use_memo:
            memo[key] = best
        return best

    best = search(clone_board(board), max_pcs, max_total_locks, is_root=True)
    score_state = BlitzScoreState()
    steps: list[RustPcChainStep] = []
    lock_index = 0
    final_board = clone_board(board)
    for pc_index, (plan, locks) in enumerate(best.items, start=1):
        score_before = score_state.score
        start_lock = lock_index
        for lock in locks:
            score_state, _scored = score_lock_metadata(
                score_state,
                lock.board.lock_metadata[-1],
                frames=lock.frames,
            )
            lock_index += 1
        final_board = locks[-1].board
        steps.append(
            RustPcChainStep(
                pc_index=pc_index,
                start_lock=start_lock,
                plan=plan,
                locks=locks,
                score_delta=score_state.score - score_before,
                score_after=score_state.score,
                level_after=score_state.level,
                lines_after=score_state.total_lines,
            )
        )
    return RustPcChainResult(
        steps=tuple(steps),
        final_board=final_board,
        score_state=score_state,
        stopped_reason=best.stopped_reason,
    )


def solve_rust_pc_chain_escalating(
    board: Board,
    *,
    max_pcs: int = 20,
    max_total_locks: int = 700,
    preview_pieces: int = 16,
    base_max_lines: int = 4,
    base_max_locks: int = 10,
    escalate_max_lines: int = 6,
    escalate_max_locks: int = 15,
    tail_limit: int = 1,
    candidate_limit: int = 32,
    branch_limit: int = 8,
    max_states: int = 5_000,
    signatures: str = "any",
    include_soft_drop: bool = False,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    use_cargo: bool = True,
    root_initial_mask: int | None = None,
) -> RustPcChainResult:
    """Chain PCs with on-demand height escalation.

    Profiling showed a taller-region (6-line) PC solve costs ~2.5x per node in
    setup even though its recursive search is cheap, so paying it at every node
    is wasteful: the deep-chaining majority of boundaries reach the cap on cheap
    4-line PCs alone. This runs the fast base height (4-line) first and only
    escalates to the taller height (6-line, which still allows 4-line PCs at
    every node, so it finds mixed-height rescues) when the base chain dead-ends
    short of the cap (``stopped_reason == "no_pc"``). Equivalent in depth to
    running the taller height throughout, but skips its cost on non-dead-ends.
    """
    base = solve_rust_pc_chain(
        board,
        max_pcs=max_pcs,
        max_total_locks=max_total_locks,
        preview_pieces=preview_pieces,
        max_locks=base_max_locks,
        max_lines=base_max_lines,
        tail_limit=tail_limit,
        candidate_limit=candidate_limit,
        branch_limit=branch_limit,
        max_states=max_states,
        signatures=signatures,
        include_soft_drop=include_soft_drop,
        allow_hold=allow_hold,
        handling=handling,
        use_cargo=use_cargo,
        root_initial_mask=root_initial_mask,
    )
    # Only a genuine PC dead-end short of the cap is potentially rescued by a
    # taller PC; budget/queue stops are not.
    if base.all_clears >= max_pcs or base.stopped_reason != "no_pc":
        return base
    escalated = solve_rust_pc_chain(
        board,
        max_pcs=max_pcs,
        max_total_locks=max_total_locks,
        preview_pieces=preview_pieces,
        max_locks=escalate_max_locks,
        max_lines=escalate_max_lines,
        tail_limit=tail_limit,
        candidate_limit=candidate_limit,
        branch_limit=branch_limit,
        max_states=max_states,
        signatures=signatures,
        include_soft_drop=include_soft_drop,
        allow_hold=allow_hold,
        handling=handling,
        use_cargo=use_cargo,
        root_initial_mask=root_initial_mask,
    )
    return escalated if escalated.all_clears > base.all_clears else base


def search_rust_pc_bridge(
    board: Board,
    *,
    max_bridge_locks: int = 4,
    bridge_beam_width: int = 40,
    bridge_candidate_limit: int = 12,
    bridge_check_limit: int = 24,
    preview_pieces: int = 32,
    pc_max_locks: int = 20,
    pc_max_lines: int = 8,
    pc_tail_limit: int = 1,
    pc_candidate_limit: int = 12,
    pc_max_states: int = 2_000,
    signatures: str = "any",
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    bridge_include_soft_drop: bool = False,
    pc_include_soft_drop: bool = False,
    use_cargo: bool = True,
) -> RustPcBridgeResult | None:
    """Find a short non-PC bridge that re-enters an exact Rust PC completion."""
    if max_bridge_locks < 0:
        raise ValueError("max_bridge_locks must be non-negative")
    if bridge_beam_width <= 0 or bridge_candidate_limit <= 0 or bridge_check_limit <= 0:
        return None
    frontier = (
        _RustPcBridgeState(
            board=clone_board(board),
            score_state=BlitzScoreState(),
            locks=(),
            kappa=0,
            frames=0,
        ),
    )
    seen: set[tuple] = set()
    for depth in range(max_bridge_locks + 1):
        checked = 0
        for state in frontier:
            result = _try_rust_pc_from_bridge_state(
                state,
                preview_pieces=preview_pieces,
                pc_max_locks=pc_max_locks,
                pc_max_lines=pc_max_lines,
                pc_tail_limit=pc_tail_limit,
                pc_candidate_limit=pc_candidate_limit,
                pc_max_states=pc_max_states,
                signatures=signatures,
                allow_hold=allow_hold,
                handling=handling,
                pc_include_soft_drop=pc_include_soft_drop,
                use_cargo=use_cargo,
            )
            checked += 1
            if result is not None:
                return result
            if checked >= bridge_check_limit:
                break
        if depth >= max_bridge_locks:
            break
        candidates: list[_RustPcBridgeState] = []
        for state in frontier:
            for lock in _ranked_bridge_locks(
                state,
                allow_hold=allow_hold,
                handling=handling,
                include_soft_drop=bridge_include_soft_drop,
                limit=bridge_candidate_limit,
            ):
                if lock.board.lock_metadata[-1].all_clear:
                    continue
                if _bottom_region_mask(lock.board, pc_max_lines) is None:
                    continue
                score_state, _scored = score_lock_metadata(
                    state.score_state,
                    lock.board.lock_metadata[-1],
                    frames=lock.frames,
                )
                next_state = _RustPcBridgeState(
                    board=lock.board,
                    score_state=score_state,
                    locks=state.locks + (lock,),
                    kappa=state.kappa + lock.kappa,
                    frames=state.frames + lock.frames,
                )
                key = _bridge_state_key(next_state.board, preview_pieces)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(next_state)
        candidates.sort(key=lambda item: _bridge_state_rank(item, pc_max_lines, pc_max_locks))
        frontier = tuple(candidates[:bridge_beam_width])
        if not frontier:
            return None
    return None


def build_sampled_rust_pc_policy(
    *,
    observation_limit: int,
    rng_seed: int = 1,
    seed_count: int = 100,
    queue_len: int = 200,
    no_szo: bool = False,
    hold_mode: str = "all",
    max_locks: int = 15,
    max_lines: int = 6,
    tail_limit: int = 60,
    candidate_limit: int = 32,
    max_states: int = 5_000,
    signatures: str = DEFAULT_RUST_PC_SIGNATURES,
    min_probability: float = 0.25,
    allow_exhausted: bool = False,
    verify_legal: bool = True,
    verification_tail_limit: int = 8,
    verification_nodes: int = 5_000,
    verification_states: int = 2_000,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> RustPcPolicyBuildReport:
    """Build a sampled visible-boundary policy using the Rust PC ranker."""
    observations = sampled_empty_boundary_observations(
        observation_limit=observation_limit,
        rng_seed=rng_seed,
        seed_count=seed_count,
        queue_len=queue_len,
        no_szo=no_szo,
        hold_mode=hold_mode,
    )
    entries: list[BlitzPolicyEntry] = []
    ranked_observations = 0
    rank_failures = 0
    filtered = 0
    legal_failures = 0
    unrealizable = 0
    for observation in observations:
        try:
            ranked = rank_rust_pc_boundary(
                current=observation.current or "",
                hold=observation.hold,
                preview="".join(observation.preview),
                bag_index=observation.next_queue_bag_index,
                max_locks=max_locks,
                max_lines=max_lines,
                tail_limit=tail_limit,
                candidate_limit=candidate_limit,
                max_states=max_states,
                signatures=signatures,
            )
        except (OSError, subprocess.CalledProcessError, ValueError):
            rank_failures += 1
            continue
        ranked_observations += 1
        attempt = _policy_entry_from_ranked_observation(
            observation,
            ranked,
            allow_hold=allow_hold,
            handling=handling,
            min_probability=min_probability,
            allow_exhausted=allow_exhausted,
            verify_legal=verify_legal,
            verification_tail_limit=verification_tail_limit,
            verification_nodes=verification_nodes,
            verification_states=verification_states,
        )
        filtered += attempt.filtered
        legal_failures += attempt.legal_failures
        unrealizable += attempt.unrealizable
        if attempt.entry is None:
            continue
        entries.append(attempt.entry)
    return RustPcPolicyBuildReport(
        policy=BlitzPolicy(tuple(entries)),
        observations=len(observations),
        ranked_observations=ranked_observations,
        entries=len(entries),
        rank_failures=rank_failures,
        filtered_candidates=filtered,
        legal_failures=legal_failures,
        unrealizable_candidates=unrealizable,
    )


def sampled_empty_boundary_observations(
    *,
    observation_limit: int,
    rng_seed: int = 1,
    seed_count: int = 100,
    queue_len: int = 200,
    no_szo: bool = False,
    hold_mode: str = "all",
) -> tuple[PcRouteObservation, ...]:
    if observation_limit < 0:
        raise ValueError("observation_limit must be non-negative")
    if seed_count < 0:
        raise ValueError("seed_count must be non-negative")
    if queue_len < 6:
        raise ValueError("queue_len must be at least 6")
    hold_values = _hold_values(hold_mode)
    rng = random.Random(rng_seed)
    observations: list[PcRouteObservation] = []
    seen: set[PcRouteObservation] = set()
    for _ in range(seed_count):
        seed = rng.randrange(1, 2_147_483_647)
        queue = generate_sequence(seed, queue_len, no_szo=no_szo)
        for offset in range(0, max(0, len(queue) - 5)):
            current = queue[offset]
            preview = tuple(queue[offset + 1:offset + 6])
            if len(preview) < 5:
                continue
            next_bag_index = (offset + 1) % 7
            for hold in hold_values:
                if hold == "current":
                    hold_value = current
                else:
                    hold_value = hold
                observation = PcRouteObservation(
                    current=current,
                    hold=hold_value,
                    preview=preview,
                    next_queue_bag_index=next_bag_index,
                )
                if observation in seen:
                    continue
                seen.add(observation)
                observations.append(observation)
                if len(observations) >= observation_limit:
                    return tuple(observations)
    return tuple(observations)


def _hold_values(mode: str) -> tuple[str | None, ...]:
    if mode == "none":
        return (None,)
    if mode == "current":
        return ("current",)
    if mode == "all":
        return (None, "I", "O", "T", "S", "Z", "J", "L")
    raise ValueError("hold_mode must be one of: none, current, all")


def _policy_entry_from_ranked_observation(
    observation: PcRouteObservation,
    ranked: RustPcRankResult,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
    min_probability: float,
    allow_exhausted: bool,
    verify_legal: bool,
    verification_tail_limit: int,
    verification_nodes: int,
    verification_states: int,
) -> _EntryBuildAttempt:
    board = _board_from_observation(observation)
    filtered = 0
    legal_failures = 0
    unrealizable = 0
    for candidate in ranked.candidates:
        if candidate.probability < min_probability:
            filtered += 1
            continue
        if candidate.exhausted and not allow_exhausted:
            filtered += 1
            continue
        lock = _candidate_lock(
            board,
            candidate,
            allow_hold=allow_hold,
            handling=handling,
        )
        if lock is None:
            unrealizable += 1
            continue
        if verify_legal and not _candidate_has_legal_recovery(
            observation,
            candidate,
            lock,
            tail_limit=verification_tail_limit,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=verification_nodes,
            max_seen=verification_states,
        ):
            legal_failures += 1
            continue
        return _EntryBuildAttempt(
            entry=BlitzPolicyEntry(
                observation=observation,
                action=BlitzPolicyAction(
                    piece=lock.piece,
                    rot=lock.final_rot,
                    row=lock.final_row,
                    col=lock.final_col,
                    inputs=lock.input_sequence,
                    source=(
                        f"rust-geometry-pc:{candidate.signature}:"
                        f"{candidate.successes}/{candidate.tested}"
                    ),
                    route_name=None,
                    guaranteed=False,
                ),
                lock_count=candidate.goal_locks,
                lines_cleared=candidate.goal_lines,
                start_bag_index=observation.next_queue_bag_index,
                recovery="pc",
            ),
            filtered=filtered,
            legal_failures=legal_failures,
            unrealizable=unrealizable,
        )
    return _EntryBuildAttempt(
        entry=None,
        filtered=filtered,
        legal_failures=legal_failures,
        unrealizable=unrealizable,
    )


def _candidate_has_legal_recovery(
    observation: PcRouteObservation,
    candidate: RustPcRankCandidate,
    first_lock,
    *,
    tail_limit: int,
    allow_hold: bool,
    handling: HandlingProfile,
    max_nodes: int,
    max_seen: int,
) -> bool:
    signature = _parse_signature(candidate.signature)
    if not signature:
        return False
    board = _board_from_observation(observation)
    state = visible_blitz_state(board)
    tail_length = max(0, candidate.goal_locks + 1 - len(board._queue))
    tails = sampled_possible_unseen_sequences(state, tail_length, tail_limit)
    if not tails:
        return False
    for tail in tails:
        full = _board_from_observation(observation)
        full._queue.extend(tail)
        after = replay_inputs(full, first_lock.input_sequence, handling=handling)
        if len(after.lock_metadata) != 1:
            return False
        metadata = after.lock_metadata[-1]
        remaining_signature = _signature_after_clear(signature, metadata.lines_cleared)
        if remaining_signature is None:
            return False
        if metadata.all_clear:
            if remaining_signature:
                return False
            continue
        if not remaining_signature:
            return False
        plan = solve_line_clear_sequence_pc(
            after,
            remaining_signature,
            max_locks=candidate.goal_locks - 1,
            allow_hold=allow_hold,
            handling=handling,
            max_nodes=max_nodes,
            max_seen=max_seen,
            include_soft_drop=False,
        )
        if plan is None:
            return False
    return True


def _replay_rust_pc_plan(
    board: Board,
    plan: RustPcSolvedPlan,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
    include_soft_drop: bool = False,
) -> tuple[Board, tuple[LegalLock, ...]] | None:
    return _replay_rust_locks(
        board,
        plan.locks,
        allow_hold=allow_hold,
        handling=handling,
        include_soft_drop=include_soft_drop,
        require_all_clear=True,
    )


def _replay_rust_locks(
    board: Board,
    steps: tuple[RustPcSolveLock, ...],
    *,
    allow_hold: bool,
    handling: HandlingProfile,
    include_soft_drop: bool = False,
    require_all_clear: bool = True,
) -> tuple[Board, tuple[LegalLock, ...]] | None:
    current = clone_board(board)
    locks: list[LegalLock] = []
    for step in steps:
        matches = [
            lock
            for lock in cached_legal_locks(
                current,
                allow_hold=allow_hold,
                handling=handling,
                include_soft_drop=include_soft_drop,
            )
            if lock.final_state == step.final_state
            and lock.used_hold == step.used_hold
            and lock.board.lock_metadata[-1].lines_cleared == step.lines_cleared
        ]
        matches.sort(key=lambda lock: (lock.kappa, lock.frames, lock.input_sequence))
        if not matches:
            return None
        chosen = matches[0]
        locks.append(chosen)
        current = chosen.board
    if require_all_clear and current.lock_metadata and not current.lock_metadata[-1].all_clear:
        return None
    return current, tuple(locks)


def _replay_visible_lock_on_full_board(
    board: Board,
    lock: LegalLock,
    *,
    handling: HandlingProfile,
) -> Board | None:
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
    return after


def _try_rust_pc_from_bridge_state(
    state: _RustPcBridgeState,
    *,
    preview_pieces: int,
    pc_max_locks: int,
    pc_max_lines: int,
    pc_tail_limit: int,
    pc_candidate_limit: int,
    pc_max_states: int,
    signatures: str,
    allow_hold: bool,
    handling: HandlingProfile,
    pc_include_soft_drop: bool,
    use_cargo: bool,
) -> RustPcBridgeResult | None:
    visible = visible_blitz_state(state.board, preview_pieces=preview_pieces)
    if visible.current is None or not visible.preview:
        return None
    for region_lines, mask, needed_locks in _pc_region_options(
        state.board,
        max_lines=pc_max_lines,
        max_locks=pc_max_locks,
    ):
        try:
            solved = solve_rust_pc_boundary(
                current=visible.current,
                hold=visible.hold,
                preview="".join(visible.preview),
                bag_index=visible.next_queue_bag_index,
                initial_mask=mask,
                max_locks=min(pc_max_locks, needed_locks),
                max_lines=region_lines,
                tail_limit=pc_tail_limit,
                candidate_limit=pc_candidate_limit,
                max_states=pc_max_states,
                signatures=signatures,
                include_soft_drop=pc_include_soft_drop,
                use_cargo=use_cargo,
            )
        except (OSError, subprocess.CalledProcessError, ValueError):
            continue
        for plan in solved.plans:
            replayed = _replay_rust_pc_plan(
                state.board,
                plan,
                allow_hold=allow_hold,
                handling=handling,
                include_soft_drop=pc_include_soft_drop,
            )
            if replayed is None:
                continue
            after, pc_locks = replayed
            if not pc_locks or not pc_locks[-1].board.lock_metadata[-1].all_clear:
                continue
            score_state = state.score_state
            for lock in pc_locks:
                score_state, _scored = score_lock_metadata(
                    score_state,
                    lock.board.lock_metadata[-1],
                    frames=lock.frames,
                )
            return RustPcBridgeResult(
                bridge_locks=state.locks,
                pc_plan=plan,
                pc_locks=pc_locks,
                region_lines=region_lines,
                final_board=after,
                score_state=score_state,
            )
    return None


def _ranked_bridge_locks(
    state: _RustPcBridgeState,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
    include_soft_drop: bool,
    limit: int,
) -> tuple[LegalLock, ...]:
    from .fast import _fast_blitz_lock_rank

    locks = cached_legal_locks(
        state.board,
        allow_hold=allow_hold,
        handling=handling,
        include_soft_drop=include_soft_drop,
    )
    ranked = sorted(
        locks,
        key=lambda lock: (
            _bridge_compat_rank(lock.board),
            _fast_blitz_lock_rank(state.board, lock, state.score_state),
            lock.kappa,
            lock.frames,
            lock.input_sequence,
        ),
    )
    return tuple(ranked[:limit])


def _pc_region_options(
    board: Board,
    *,
    max_lines: int,
    max_locks: int,
) -> tuple[tuple[int, int, int], ...]:
    options: list[tuple[int, int, int]] = []
    for region_lines in range(2, max_lines + 1):
        mask = _bottom_region_mask(board, region_lines)
        if mask is None:
            continue
        filled = mask.bit_count()
        cells = region_lines * BOARD_COLS
        if filled > cells:
            continue
        deficit = cells - filled
        if deficit % 4 != 0:
            continue
        needed_locks = deficit // 4
        if needed_locks <= 0 or needed_locks > max_locks:
            continue
        options.append((region_lines, mask, needed_locks))
    options.sort(key=lambda item: (item[2], item[0], item[1].bit_count()))
    return tuple(options)


def _bridge_compat_rank(board: Board) -> tuple[int, int, int]:
    options = _pc_region_options(board, max_lines=8, max_locks=20)
    features = _simple_stack_features(board)
    if options:
        return (0, options[0][2], features[0] + features[1] * 4)
    return (1, 99, features[0] + features[1] * 4)


def _simple_stack_features(board: Board) -> tuple[int, int, int]:
    holes = 0
    max_height = 0
    aggregate_height = 0
    for col in range(BOARD_COLS):
        first = None
        for row in range(40):
            if board.grid[row][col]:
                first = row
                break
        if first is None:
            continue
        height = 40 - first
        max_height = max(max_height, height)
        aggregate_height += height
        for row in range(first + 1, 40):
            if not board.grid[row][col]:
                holes += 1
    return holes, max_height, aggregate_height


def _bridge_state_rank(
    state: _RustPcBridgeState,
    pc_max_lines: int,
    pc_max_locks: int,
) -> tuple[int, int, int, int, int, tuple[tuple[str, int, int, int], ...]]:
    options = _pc_region_options(
        state.board,
        max_lines=pc_max_lines,
        max_locks=pc_max_locks,
    )
    holes, max_height, aggregate_height = _simple_stack_features(state.board)
    if options:
        option_rank = (0, options[0][2], options[0][0])
    else:
        option_rank = (1, 99, pc_max_lines + 1)
    locks = tuple(lock.final_state for lock in state.locks)
    return (
        option_rank[0],
        option_rank[1],
        holes,
        max_height,
        aggregate_height + state.kappa + state.frames,
        locks,
    )


def _bridge_state_key(board: Board, preview_pieces: int) -> tuple:
    current = None if board.current is None else board.current.piece
    return (
        tuple(tuple(row) for row in board.grid),
        current,
        board.hold,
        board.hold_used,
        board.pieces_dealt % 7,
        tuple(board._queue[:preview_pieces]),
    )


def _board_empty(board: Board) -> bool:
    return not any(cell for row in board.grid for cell in row)


def _chain_boundary_key(board: Board, preview_pieces: int) -> tuple:
    current = None if board.current is None else board.current.piece
    return (
        current,
        board.hold,
        board.pieces_dealt % 7,
        tuple(board._queue[:preview_pieces]),
    )


def _chain_search_key(result: _RustPcChainSearch) -> tuple[int, int, int, int]:
    return (result.pcs, result.lines, -result.frames, -result.kappa)


def _parse_signature(value: str) -> tuple[int, ...]:
    if value == "any" or not value:
        return ()
    return tuple(int(part) for part in value.split("+") if part)


def _signature_text(signature: tuple[int, ...]) -> str:
    return "+".join(str(value) for value in signature)


def _bottom_region_mask(board: Board, region_lines: int) -> int | None:
    if region_lines <= 0 or region_lines > 12:
        return None
    start_row = 40 - region_lines
    for row in range(start_row):
        if any(board.grid[row]):
            return None
    mask = 0
    for row in range(start_row, 40):
        local_row = row - start_row
        for col in range(BOARD_COLS):
            if board.grid[row][col]:
                mask |= 1 << (local_row * BOARD_COLS + col)
    return mask


def _signature_after_clear(
    signature: tuple[int, ...],
    lines_cleared: int,
) -> tuple[int, ...] | None:
    if lines_cleared <= 0:
        return signature
    if not signature or signature[0] != lines_cleared:
        return None
    return signature[1:]


def _candidate_lock(
    board: Board,
    candidate: RustPcRankCandidate,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
):
    matches = [
        lock
        for lock in cached_legal_locks(
            board,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=False,
        )
        if (
            lock.final_state == candidate.final_state
            and lock.used_hold == candidate.used_hold
        )
    ]
    matches.sort(key=lambda lock: (lock.kappa, lock.frames, lock.input_sequence))
    return matches[0] if matches else None


def _board_from_observation(observation: PcRouteObservation) -> Board:
    queue = []
    if observation.current is not None:
        queue.append(observation.current)
    queue.extend(observation.preview)
    board = Board(queue)
    board.hold = observation.hold
    board.pieces_dealt = observation.next_queue_bag_index
    return board


def _candidate_from_data(data: object) -> RustPcRankCandidate:
    if not isinstance(data, dict):
        raise ValueError("candidate must be a JSON object")
    return RustPcRankCandidate(
        piece=str(data["piece"]),
        rot=int(data["rot"]),
        row=int(data["row"]),
        col=int(data["col"]),
        used_hold=bool(data["hold"]),
        goal_locks=int(data["goal_locks"]),
        goal_lines=int(data["goal_lines"]),
        signature=str(data["signature"]),
        successes=int(data["successes"]),
        tested=int(data["tested"]),
        states=int(data["states"]),
        exhausted=bool(data["exhausted"]),
    )


def _solved_plan_from_data(data: object) -> RustPcSolvedPlan:
    if not isinstance(data, dict):
        raise ValueError("plan must be a JSON object")
    locks = data.get("locks")
    if not isinstance(locks, list):
        raise ValueError("plan locks must be a list")
    return RustPcSolvedPlan(
        goal_locks=int(data["goal_locks"]),
        goal_lines=int(data["goal_lines"]),
        signature=str(data["signature"]),
        tested=int(data["tested"]),
        states=int(data["states"]),
        exhausted=bool(data["exhausted"]),
        locks=tuple(_solve_lock_from_data(item) for item in locks),
    )


def _solve_lock_from_data(data: object) -> RustPcSolveLock:
    if not isinstance(data, dict):
        raise ValueError("lock must be a JSON object")
    return RustPcSolveLock(
        piece=str(data["piece"]),
        rot=int(data["rot"]),
        row=int(data["row"]),
        col=int(data["col"]),
        used_hold=bool(data["hold"]),
        lines_cleared=int(data["clear"]),
    )


def _rust_pc_command(*, use_cargo: bool) -> list[str]:
    executable = _rust_core_executable()
    if executable.exists():
        return [str(executable)]
    if use_cargo:
        return ["cargo", "run", "--release", "--quiet", "--"]
    raise FileNotFoundError(f"Rust PC core executable not found at {executable}")


def _rust_core_dir() -> Path:
    return Path(__file__).with_name("pc_core")


def _rust_core_executable() -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return _rust_core_dir() / "target" / "release" / f"blitz_pc_core{suffix}"
