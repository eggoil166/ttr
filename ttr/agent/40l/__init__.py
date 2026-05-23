"""40 LINES agent entry points.

This package exists as the filesystem-level `/agent/40l` split. Python import
statements cannot use `40l` as an identifier, so prefer `ttr.agent.forty_l`
from normal source code.
"""

from ..cost import (
    DEFAULT_HANDLING,
    WESTL_HANDLING,
    HandlingProfile,
    frame_cost,
    keypress_cost,
    replay_inputs,
)
from ..heuristic import DEFAULT_WEIGHTS, OPTIMIZED_40L_WEIGHTS, HeuristicWeights
from ..input_planner import LegalLock, cached_legal_locks, legal_locks
from ..search import astar_40l_quad, beam_search_40l_any, beam_search_baseline
from ..seed_play import SeedPlayConfig, build_seed_frames
from ..sprint import (
    PLAYER_PREVIEW_PIECES,
    SprintResult,
    SprintSession,
    apply_agent_lock,
    choose_agent_lock,
    visible_player_board,
)

__all__ = [
    "DEFAULT_HANDLING",
    "WESTL_HANDLING",
    "HandlingProfile",
    "frame_cost",
    "keypress_cost",
    "replay_inputs",
    "DEFAULT_WEIGHTS",
    "OPTIMIZED_40L_WEIGHTS",
    "HeuristicWeights",
    "LegalLock",
    "cached_legal_locks",
    "legal_locks",
    "astar_40l_quad",
    "beam_search_40l_any",
    "beam_search_baseline",
    "SeedPlayConfig",
    "build_seed_frames",
    "PLAYER_PREVIEW_PIECES",
    "SprintResult",
    "SprintSession",
    "apply_agent_lock",
    "choose_agent_lock",
    "visible_player_board",
]
