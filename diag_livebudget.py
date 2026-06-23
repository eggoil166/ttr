"""Why did the live screen commit 0 guaranteed re-entries? Re-rank the SAME
deterministically-harvested residues at the LIVE screen budget (24 tails / 2000
states / 2 bridge-locks) and compare to the known DIAG-budget coverage from
diag_probability.py (50 / 4000 / 3).

  - If ANY board reaches >=0.95 at LIVE budget -> the screen WORKS; the live 0
    commits were COOLDOWN STARVATION (only 16/89 boards screened).
  - If NONE at LIVE but the board had high DIAG coverage -> the live budget
    UNDER-MEASURES; richer budget makes the ~10min/call ranker even slower
    (screen-tuning is a dead end -> offline oracle needed).

    py -3 diag_livebudget.py 255808013

Run in background. Measures LIVE budget only (DIAG values are known), to halve
the ~10min/call ranker cost.
"""
import sys

from diag_resolve import harvest

from ttr.agent.blitz.recovery import (
    RecoveryConfig,
    _visible_grid,
    _grid_occupied,
)
from ttr.agent.heuristic import max_height
from ttr.agent.blitz.visibility import visible_blitz_state
from ttr.agent.blitz.rust_core import rank_rust_pc_bridge_locks

THRESHOLD = 0.95
# Known DIAG-budget (50 tails/4000 states/3 bridge-locks) best coverage per board,
# from diag_probability.py on seed 255808013 (same deterministic harvest).
DIAG_KNOWN = [0.00, 1.00, 0.44, 0.50, 0.00, 0.56, 0.46, 0.34]


def live_best_coverage(board):
    c = RecoveryConfig()  # live screen budget = _rank_reentry's kwargs
    cands = rank_rust_pc_bridge_locks(
        board,
        unseen_length=c.pc_reentry_unseen_length,
        continuation_limit=c.pc_reentry_screen_tails,
        first_candidate_limit=c.bridge_first_candidate_limit,
        max_bridge_locks=c.pc_reentry_bridge_locks,
        bridge_beam_width=c.bridge_beam_width,
        bridge_candidate_limit=c.bridge_candidate_limit,
        bridge_check_limit=c.bridge_check_limit,
        bridge_check_min_depth=c.bridge_check_min_depth,
        preview_pieces=c.preview_pieces,
        pc_max_locks=c.pc_max_locks,
        pc_max_lines=c.pc_max_lines,
        pc_candidate_limit=c.pc_candidate_limit,
        pc_max_states=c.pc_reentry_max_states,
        signatures=c.pc_signatures,
        allow_hold=c.allow_hold,
        handling=c.handling,
    )
    return cands[0].solved_probability if cands else 0.0


def main(argv):
    seed = int(argv[1]) if len(argv) > 1 else 255808013
    config = RecoveryConfig()
    print(f"seed={seed} harvesting gate-passing residues...")
    boards, scanned = harvest(seed, config)
    print(f"  scanned {scanned} pieces, captured {len(boards)} boards")
    print(f"  LIVE budget = 24 tails / 2000 states / 2 bridge-locks\n")
    live_hi = 0
    for i, b in enumerate(boards):
        grid = _visible_grid(b, config)
        occ, mh = _grid_occupied(grid), max_height(grid)
        vis = visible_blitz_state(b, preview_pieces=5)
        live = live_best_coverage(b)
        live_hi += live >= THRESHOLD
        diag = DIAG_KNOWN[i] if i < len(DIAG_KNOWN) else None
        diag_s = f"{diag:.2f}" if diag is not None else "?"
        print(
            f"board {i}: occ={occ} max_h={mh} hold={vis.hold} cur={vis.current} "
            f"preview={''.join(vis.preview[:5])}\n"
            f"    LIVE={live:.2f}{'  >=0.95' if live >= THRESHOLD else ''}   "
            f"(diag_known={diag_s})"
        )
        sys.stdout.flush()
    n = len(boards)
    print(f"\nSUMMARY: LIVE budget >=0.95: {live_hi}/{n}")
    if live_hi:
        print("  -> screen WORKS at live budget; 0 live commits = COOLDOWN STARVATION")
    else:
        print("  -> live budget commits NOTHING; under-measures vs diag "
              "(screen-tuning needs a slower ranker = dead end -> offline oracle)")


if __name__ == "__main__":
    main(sys.argv)
