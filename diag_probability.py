"""Measure the belief-PROBABILITY of the best optimistic re-entry plan on
gate-passing residues. Decides Option C (probabilistic re-entry) vs Option B
(value steering): if some residues have a high-coverage plan, committing is viable;
if all are phantom-low, steering is the only lever.

    py -3 diag_probability.py 255808013

Run in background (~30 min: re-harvests, then ranks plans over sampled tails).
"""
import sys

from diag_resolve import harvest  # cheap value-only harvest of gate-passing boards

from ttr.agent.blitz.recovery import (
    RecoveryConfig,
    _visible_grid,
    _grid_occupied,
    _available_pieces,
)
from ttr.agent.heuristic import max_height
from ttr.agent.blitz.visibility import visible_blitz_state
from ttr.agent.blitz.rust_core import rank_rust_pc_bridge_locks

UNSEEN_LENGTH = 5      # length of each sampled bag-consistent tail
CONTINUATION_LIMIT = 50  # number of tails sampled -> probability resolution
VIABLE = 0.6           # coverage threshold for "committable"


def main(argv):
    seed = int(argv[1]) if len(argv) > 1 else 255808013
    config = RecoveryConfig()
    print(f"seed={seed} harvesting gate-passing residues...")
    boards, scanned = harvest(seed, config)
    print(f"  scanned {scanned} pieces, captured {len(boards)} boards")
    print(f"  tails/board={CONTINUATION_LIMIT} unseen_len={UNSEEN_LENGTH} "
          f"viable>={VIABLE}\n")
    best_probs = []
    for i, b in enumerate(boards):
        grid = _visible_grid(b, config)
        occ, mh = _grid_occupied(grid), max_height(grid)
        vis = visible_blitz_state(b, preview_pieces=5)
        cands = rank_rust_pc_bridge_locks(
            b,
            unseen_length=UNSEEN_LENGTH,
            continuation_limit=CONTINUATION_LIMIT,
            first_candidate_limit=12,
            max_bridge_locks=3,
            bridge_beam_width=80,
            bridge_candidate_limit=24,
            bridge_check_limit=20,
            bridge_check_min_depth=1,
            preview_pieces=5,
            pc_max_locks=15,
            pc_max_lines=6,
            pc_candidate_limit=8,
            pc_max_states=4_000,
        )
        head = (
            f"board {i}: occ={occ} max_h={mh} hold={vis.hold} cur={vis.current} "
            f"preview={''.join(vis.preview[:5])}"
        )
        if not cands:
            print(head + "  -> NO candidates")
            best_probs.append(0.0)
            sys.stdout.flush()
            continue
        best = cands[0]
        viable = sum(1 for c in cands if c.solved_probability >= VIABLE)
        best_probs.append(best.solved_probability)
        print(
            head + f"\n    best_prob={best.solved_probability:.2f} "
            f"({best.solved_tails}/{best.tested_tails}) "
            f"consistent_tails={best.consistent_tails} "
            f"cands>={VIABLE}: {viable}/{len(cands)} "
            f"avg_bridge={best.average_bridge_locks:.1f} avg_pc={best.average_pc_locks:.1f}"
        )
        sys.stdout.flush()
    n = len(best_probs)
    hi = sum(1 for p in best_probs if p >= VIABLE)
    print(f"\nSUMMARY: {hi}/{n} residues have a best plan with coverage >= {VIABLE}")
    print(f"  best_probs sorted: {sorted((round(p,2) for p in best_probs), reverse=True)}")
    print(f"  mean best_prob: {sum(best_probs)/n:.2f}" if n else "  (no boards)")


if __name__ == "__main__":
    main(sys.argv)
