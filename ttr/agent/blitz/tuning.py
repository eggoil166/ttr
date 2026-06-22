from __future__ import annotations

from dataclasses import dataclass

from .pc_feasibility import FeasibilityMode
from .recovery import RecoveryConfig
from .value_eval import ValueWeights
from .value_policy import ValueConfig


@dataclass(frozen=True)
class BlitzTuning:
    """Flat, gridsearch-friendly inventory of the impactful BLITZ knobs.

    ``to_recovery_config()`` assembles the nested ValueWeights/ValueConfig/
    RecoveryConfig so a sweep can vary one flat object.
    """

    # Value-eval weights (the impactful subset).
    tslot_ready: float = ValueWeights.tslot_ready
    back_to_back: float = ValueWeights.back_to_back
    pc_proximity: float = ValueWeights.pc_proximity
    clear2: float = ValueWeights.clear2
    clear3: float = ValueWeights.clear3
    well_depth: float = ValueWeights.well_depth
    # Beam controller.
    beam_depth: int = 3
    beam_width: int = 24
    # PC re-entry.
    pc_trigger_height: int = 6
    pc_reentry_bridge_locks: int = 2
    pc_reentry_max_states: int = 2_000
    pc_reentry_cooldown: int = 7
    pc_feasibility_mode: str = FeasibilityMode.PARITY_PIECECOUNT
    pc_reentry_min_coverage: float = 1.1  # re-entry screen OFF (see RecoveryConfig)
    pc_reentry_screen_tails: int = 24
    pc_reentry_max_lead: int = 4

    def to_recovery_config(self) -> RecoveryConfig:
        weights = ValueWeights(
            tslot_ready=self.tslot_ready,
            back_to_back=self.back_to_back,
            pc_proximity=self.pc_proximity,
            clear2=self.clear2,
            clear3=self.clear3,
            well_depth=self.well_depth,
        )
        value_config = ValueConfig(
            weights=weights, beam_depth=self.beam_depth, beam_width=self.beam_width
        )
        return RecoveryConfig(
            value_config=value_config,
            pc_trigger_height=self.pc_trigger_height,
            pc_reentry_bridge_locks=self.pc_reentry_bridge_locks,
            pc_reentry_max_states=self.pc_reentry_max_states,
            pc_reentry_cooldown=self.pc_reentry_cooldown,
            pc_feasibility_mode=self.pc_feasibility_mode,
            pc_reentry_min_coverage=self.pc_reentry_min_coverage,
            pc_reentry_screen_tails=self.pc_reentry_screen_tails,
            pc_reentry_max_lead=self.pc_reentry_max_lead,
        )
