from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock
from ..search import beam_search_40l_any
from .fast import choose_fast_blitz_lock
from .pc_solver import PerfectClearPlan
from .rust_core import (
    DEFAULT_RUST_PC_SIGNATURES,
    choose_rust_pc_bridge_lock,
    choose_rust_pc_continuation_lock,
    choose_rust_pc_lock,
)
from .visibility import VISIBLE_PREVIEW_PIECES, visible_blitz_state, visible_player_board


@dataclass(frozen=True)
class RecoveryLanding:
    """Cheap summary of the post-decision board, for stats and Phase 2."""

    hold: str | None
    bag_index: int


@dataclass(frozen=True)
class RecoveryDecision:
    lock: LegalLock
    source: str
    pc_plan: PerfectClearPlan | None
    landing: RecoveryLanding

    @property
    def inputs(self) -> tuple[str, ...]:
        return self.lock.input_sequence


@dataclass(frozen=True)
class RecoveryConfig:
    """Small, focused config for the recovery-setup policy.

    Deliberately ~12 fields, not the 60-field BlitzBotConfig soup.
    """

    preview_pieces: int = VISIBLE_PREVIEW_PIECES
    # PC budget (forwarded to the Rust PC primitives).
    pc_max_locks: int = 15
    pc_max_lines: int = 6
    pc_tail_limit: int = 60
    pc_candidate_limit: int = 32
    pc_max_states: int = 5_000
    pc_signatures: str = DEFAULT_RUST_PC_SIGNATURES
    pc_min_probability: float = 0.0
    pc_allow_exhausted: bool = True
    # Bridge budget.
    bridge_unseen_length: int = 5
    bridge_tail_limit: int | None = 16
    bridge_first_candidate_limit: int = 12
    bridge_max_locks: int = 3
    bridge_beam_width: int = 80
    bridge_candidate_limit: int = 24
    bridge_check_limit: int = 20
    bridge_check_min_depth: int = 1
    bridge_min_probability: float = 0.0
    # Fallback beam.
    fallback_depth: int = 1
    fallback_width: int = 40
    # Shared.
    allow_hold: bool = True
    handling: HandlingProfile = DEFAULT_HANDLING
    # Phase-2 seam: re-rank landings by value when set. Unused in Phase 1.
    value_fn: Callable[[RecoveryLanding], float] | None = None


# Hook type aliases. score_state is the BlitzScoreState | None at decision time.
PcHook = Callable[[object, object], "object | None"]
BridgeHook = Callable[[object], "object | None"]
FallbackHook = Callable[[object, object], "object | None"]
LandingFn = Callable[[object], RecoveryLanding]


class RecoveryPolicy:
    """Stateful recovery-setup policy: PC -> bridge -> safe stack.

    Hooks are injectable for testing; ``None`` means "use the real default",
    wired in :meth:`with_defaults`. PC-chain commitment state lives in the
    ``_CommitmentState`` closed over by the default hooks (reset on all-clear /
    empty board); the policy object itself is otherwise stateless.
    """

    def __init__(
        self,
        *,
        config: RecoveryConfig | None = None,
        pc_hook: PcHook | None = None,
        bridge_hook: BridgeHook | None = None,
        fallback_hook: FallbackHook | None = None,
        landing_fn: LandingFn | None = None,
    ) -> None:
        self.config = config or RecoveryConfig()
        self._pc_hook = pc_hook
        self._bridge_hook = bridge_hook
        self._fallback_hook = fallback_hook
        self._landing_fn = landing_fn or _default_landing

    @classmethod
    def with_defaults(cls, config: RecoveryConfig | None = None) -> "RecoveryPolicy":
        config = config or RecoveryConfig()
        state = _CommitmentState()
        return cls(
            config=config,
            pc_hook=lambda board, score_state: _default_pc_hook(board, config, state),
            bridge_hook=lambda board: _default_bridge_hook(board, config),
            fallback_hook=lambda board, score_state: _default_fallback_hook(
                board, config, score_state
            ),
            landing_fn=_default_landing,
        )

    def choose(self, board, *, score_state) -> RecoveryDecision | None:
        # 1. Attempt a PC (boundary or committed continuation).
        if self._pc_hook is not None:
            pc = self._pc_hook(board, score_state)
            if pc is not None:
                return self._decision(board, pc.lock, "pc", _pc_plan(pc))

        # 2. Else play one coverage-ranked bridge piece.
        if self._bridge_hook is not None:
            bridge = self._bridge_hook(board)
            if bridge is not None:
                source = f"bridge:{bridge.solved_tails}/{bridge.tested_tails}"
                return self._decision(board, bridge.lock, source, None)

        # 3. Else stack safely so we never top out.
        if self._fallback_hook is not None:
            lock = self._fallback_hook(board, score_state)
            if lock is not None:
                return self._decision(board, lock, "fallback", None)

        return None

    def _decision(self, board, lock, source, pc_plan) -> RecoveryDecision:
        # Summarize the landing (post-lock board) so the Phase-2 value_fn sees
        # the state the move produces. Fall back to the pre-decision board only
        # when the lock carries no board (test fakes).
        landing_board = getattr(lock, "board", None)
        if landing_board is None:
            landing_board = board
        return RecoveryDecision(
            lock=lock,
            source=source,
            pc_plan=pc_plan,
            landing=self._landing_fn(landing_board),
        )


def _pc_plan(pc):
    return getattr(pc, "pc_plan", None)


def _default_landing(board) -> RecoveryLanding:
    state = visible_blitz_state(board)
    return RecoveryLanding(hold=state.hold, bag_index=state.next_queue_bag_index)


@dataclass
class _CommitmentState:
    signature: tuple[int, ...] = ()
    max_locks: int = 0
    start_lock_count: int = 0
    active: bool = False


def _occupied_cell_count(board) -> int:
    from .pc_solver import occupied_cell_count

    return occupied_cell_count(visible_player_board(board))


def _default_pc_hook(board, config: RecoveryConfig, state: _CommitmentState):
    at_empty = _occupied_cell_count(board) == 0
    if at_empty:
        state.active = False
    # Continue an in-progress committed PC chain.
    if state.active:
        remaining = _remaining_target(board, state)
        if remaining is None:
            state.active = False
        else:
            remaining_signature, remaining_locks = remaining
            follow = choose_rust_pc_continuation_lock(
                board,
                remaining_signature=remaining_signature,
                remaining_locks=remaining_locks,
                preview_pieces=config.preview_pieces,
                tail_limit=config.pc_tail_limit,
                candidate_limit=config.pc_candidate_limit,
                max_states=config.pc_max_states,
                min_probability=config.pc_min_probability,
                allow_exhausted=config.pc_allow_exhausted,
                allow_hold=config.allow_hold,
                handling=config.handling,
            )
            if follow is not None:
                return follow
    if not at_empty:
        return None
    choice = choose_rust_pc_lock(
        board,
        preview_pieces=config.preview_pieces,
        max_locks=config.pc_max_locks,
        max_lines=config.pc_max_lines,
        tail_limit=config.pc_tail_limit,
        candidate_limit=config.pc_candidate_limit,
        max_states=config.pc_max_states,
        signatures=config.pc_signatures,
        min_probability=config.pc_min_probability,
        allow_exhausted=config.pc_allow_exhausted,
        allow_hold=config.allow_hold,
        handling=config.handling,
    )
    if choice is None:
        return None
    signature = _parse_signature(choice.candidate.signature)
    if signature:
        state.signature = signature
        state.max_locks = choice.candidate.goal_locks
        state.start_lock_count = len(board.lock_metadata)
        state.active = True
    return choice


def _default_bridge_hook(board, config: RecoveryConfig):
    return choose_rust_pc_bridge_lock(
        board,
        unseen_length=config.bridge_unseen_length,
        continuation_limit=config.bridge_tail_limit,
        first_candidate_limit=config.bridge_first_candidate_limit,
        min_probability=config.bridge_min_probability,
        max_bridge_locks=config.bridge_max_locks,
        bridge_beam_width=config.bridge_beam_width,
        bridge_candidate_limit=config.bridge_candidate_limit,
        bridge_check_limit=config.bridge_check_limit,
        bridge_check_min_depth=config.bridge_check_min_depth,
        preview_pieces=config.preview_pieces,
        pc_max_locks=config.pc_max_locks,
        pc_max_lines=config.pc_max_lines,
        pc_candidate_limit=config.pc_candidate_limit,
        pc_max_states=config.pc_max_states,
        signatures=config.pc_signatures,
        allow_hold=config.allow_hold,
        handling=config.handling,
    )


def _default_fallback_hook(board, config: RecoveryConfig, score_state):
    visible = visible_player_board(board, preview_pieces=config.preview_pieces)
    fast = choose_fast_blitz_lock(
        visible,
        score_state=score_state,
        allow_hold=config.allow_hold,
        handling=config.handling,
    )
    if fast is not None:
        return fast
    return beam_search_40l_any(
        visible,
        depth=config.fallback_depth,
        width=config.fallback_width,
        allow_hold=config.allow_hold,
        handling=config.handling,
    )


def _parse_signature(value: str) -> tuple[int, ...]:
    if not value or value == "any":
        return ()
    return tuple(int(part) for part in value.split("+") if part)


def _remaining_target(board, state: _CommitmentState):
    locks = board.lock_metadata[state.start_lock_count:]
    if len(locks) >= state.max_locks:
        return None
    signature_index = 0
    for metadata in locks:
        if metadata.lines_cleared <= 0:
            continue
        if (
            signature_index >= len(state.signature)
            or metadata.lines_cleared != state.signature[signature_index]
        ):
            return None
        signature_index += 1
    remaining_signature = state.signature[signature_index:]
    remaining_locks = state.max_locks - len(locks)
    if not remaining_signature or remaining_locks <= 0:
        return None
    return remaining_signature, remaining_locks
