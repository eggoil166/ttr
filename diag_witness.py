"""Why did the pilot harvest 0 templates when diag_probability found a
coverage-1.0 residue? Test the WITNESS solve in isolation.

diag_probability already gave the GUARANTEE coverages at the harvest budget:
  board: 0    1    2    3    4    5    6    7
  cov:   0.00 1.00 0.44 0.50 0.00 0.56 0.46 0.34
So board 1 passes the >=0.95 guarantee. If the pilot kept 0, either the WITNESS
solve (solve_rust_pc_bridge at preview=11, big budget) fails on it, or board 1
isn't being encountered. This runs ONLY the witness solve on the same 8 harvested
residues and logs success/#locks -- much cheaper than re-running the ranker.

    py -3 diag_witness.py 255808013

Run in background.
"""
import sys

from diag_resolve import harvest

from ttr.agent.blitz.recovery import RecoveryConfig
from ttr.agent.blitz.rust_core import solve_rust_pc_bridge, DEFAULT_RUST_PC_SIGNATURES
from ttr.agent.blitz.pc_setup_library import canonical_key
from ttr.agent.heuristic import max_height
from ttr.agent.blitz.visibility import visible_blitz_state
from ttr.agent.placer import grid_from_board_grid
from ttr.agent.blitz.recovery import _visible_grid, _grid_occupied

WITNESS_PREVIEW = 11
WITNESS_KWARGS = dict(
    max_bridge_locks=4,
    bridge_beam_width=200,
    bridge_candidate_limit=48,
    bridge_check_limit=200,
    bridge_check_min_depth=0,
    pc_max_locks=15,
    pc_max_lines=6,
    pc_candidate_limit=32,
    pc_max_states=80_000,
    signatures=DEFAULT_RUST_PC_SIGNATURES,
)
KNOWN_COV = [0.00, 1.00, 0.44, 0.50, 0.00, 0.56, 0.46, 0.34]


def main(argv):
    seed = int(argv[1]) if len(argv) > 1 else 255808013
    config = RecoveryConfig()
    print(f"seed={seed} harvesting (cheap, no solving)...")
    boards, scanned = harvest(seed, config)
    print(f"  captured {len(boards)} boards; witness=solve_rust_pc_bridge "
          f"preview={WITNESS_PREVIEW}, pc_max_states=80000\n")
    for i, b in enumerate(boards):
        grid = _visible_grid(b, config)
        occ, mh = _grid_occupied(grid), max_height(grid)
        vis = visible_blitz_state(b, preview_pieces=5)
        key = canonical_key(b, region_lines=6)
        key_ok = key is not None
        result = solve_rust_pc_bridge(b, preview_pieces=WITNESS_PREVIEW, **WITNESS_KWARGS)
        cov = KNOWN_COV[i] if i < len(KNOWN_COV) else None
        cov_s = f"{cov:.2f}" if cov is not None else "?"
        if result is None:
            w = "WITNESS=None"
        else:
            w = f"WITNESS_OK locks={len(result.bridge_locks)}+{len(result.pc_locks)}"
        print(
            f"board {i}: occ={occ} max_h={mh} hold={vis.hold} cur={vis.current} "
            f"preview={''.join(vis.preview[:5])} key_ok={key_ok} "
            f"guar_cov={cov_s}  -> {w}"
        )
        sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv)
