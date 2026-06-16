from __future__ import annotations

from dataclasses import dataclass, field

from ttr.board import Board

from ..blitz_score import BlitzScoreState, is_difficult_clear
from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock, cached_legal_locks
from .value_eval import ValueWeights, choose_well, clear_reward, state_value


@dataclass(frozen=True)
class ValueConfig:
    weights: ValueWeights = field(default_factory=ValueWeights)
    beam_depth: int = 3
    beam_width: int = 24
    dynamic_well: bool = True
    well_col: int = 9
    allow_hold: bool = True
    handling: HandlingProfile = DEFAULT_HANDLING


def _well_for(grid, config: ValueConfig) -> int:
    return choose_well(grid) if config.dynamic_well else config.well_col


def choose_value_lock(
    board: Board,
    *,
    score_state: BlitzScoreState | None,
    config: ValueConfig | None = None,
) -> LegalLock | None:
    """Receding-horizon beam ranking placements by clear reward + state value."""
    config = config or ValueConfig()
    weights = config.weights
    b2b0 = bool(score_state.b2b) if score_state is not None else False
    # Beam node: (board, first_lock, reward_sum, b2b)
    beam: list[tuple[Board, LegalLock | None, float, bool]] = [
        (board, None, 0.0, b2b0)
    ]
    for _ in range(config.beam_depth):
        candidates: list[tuple[float, Board, LegalLock, float, bool]] = []
        for b, first, reward_sum, b2b in beam:
            if b.current is None:
                continue
            for lock in cached_legal_locks(
                b, allow_hold=config.allow_hold, handling=config.handling
            ):
                metadata = lock.board.lock_metadata[-1]
                step_reward = clear_reward(
                    lock.lines_cleared,
                    metadata.spin_kind,
                    metadata.all_clear,
                    b2b_active=b2b,
                    weights=weights,
                )
                next_b2b = (
                    True
                    if is_difficult_clear(lock.lines_cleared, metadata.spin_kind)
                    else (b2b if lock.lines_cleared == 0 else False)
                )
                next_reward = reward_sum + step_reward
                well = _well_for(lock.new_grid, config)
                priority = next_reward + state_value(
                    lock.new_grid, weights=weights, well=well, b2b_active=next_b2b
                )
                candidates.append(
                    (priority, lock.board, first or lock, next_reward, next_b2b)
                )
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = [
            (b, first, reward_sum, b2b)
            for _p, b, first, reward_sum, b2b in candidates[: config.beam_width]
        ]
    return beam[0][1] if beam and beam[0][1] is not None else None
