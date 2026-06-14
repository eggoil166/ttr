from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock
from .pc_solver import PerfectClearPlan
from .rust_core import DEFAULT_RUST_PC_SIGNATURES
from .visibility import VISIBLE_PREVIEW_PIECES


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
