"""Diagnose WHY solve_rust_pc_bridge returns None on gate-passing residues.

Harvests low/clean gate-passing boards from value-only play (cheap: no PC solves),
then re-runs the rust bridge PROBE across a budget x horizon matrix, capturing
`stopped_reason` so we can tell budget-exhaustion (root cause A) from
no-PC-exists-in-the-visible-window (root cause B/C).

    py -3 diag_resolve.py 255808013

Run in background.
"""
import sys

from ttr.board import Board
from ttr.prng import generate_sequence
from ttr.agent.blitz_score import BlitzScoreState, score_lock_metadata
from ttr.agent.cost import replay_inputs, DEFAULT_HANDLING

from ttr.agent.blitz.recovery import (
    RecoveryConfig,
    _board_is_pc_able,
    _default_fallback_hook,
    _occupied_cell_count,
    _visible_grid,
    _available_pieces,
    _grid_occupied,
)
from ttr.agent.heuristic import max_height
from ttr.agent.placer import grid_from_board_grid
from ttr.agent.blitz.visibility import visible_blitz_state
from ttr.agent.blitz.rust_core import (
    _run_rust_pc_bridge_probe,
    choose_rust_pc_bridge_lock,
    DEFAULT_RUST_PC_SIGNATURES,
)

HARVEST_TARGET = 8
HARVEST_MAX_PIECES = 400
HARVEST_STRIDE = 25  # min pieces between captures, to decorrelate the sample


def harvest(seed, config):
    """Advance value-only play; capture gate-passing non-empty boards, spread out."""
    board = Board(generate_sequence(seed, 1800))
    score_state = BlitzScoreState()
    captured = []
    last_capture = -HARVEST_STRIDE
    pieces = 0
    while board.current is not None and pieces < HARVEST_MAX_PIECES:
        if (
            _occupied_cell_count(board) > 0
            and pieces - last_capture >= HARVEST_STRIDE
            and _board_is_pc_able(board, config)
        ):
            captured.append(board)
            last_capture = pieces
            if len(captured) >= HARVEST_TARGET:
                break
        lock = _default_fallback_hook(board, config, score_state)
        if lock is None:
            break
        nb = replay_inputs(board, lock.input_sequence, handling=config.handling)
        if not nb.lock_history:
            break
        score_state, _ = score_lock_metadata(
            score_state, nb.lock_metadata[-1], frames=lock.frames
        )
        board = nb
        pieces += 1
    return captured, pieces


def probe(board, *, preview, bridge_locks, max_states, beam, cand, check, min_depth):
    p = _run_rust_pc_bridge_probe(
        board,
        max_bridge_locks=bridge_locks,
        bridge_beam_width=beam,
        bridge_candidate_limit=cand,
        bridge_check_limit=check,
        bridge_check_min_depth=min_depth,
        preview_pieces=preview,
        pc_max_locks=15,
        pc_max_lines=6,
        pc_tail_limit=1,
        pc_candidate_limit=32,
        pc_max_states=max_states,
        signatures=DEFAULT_RUST_PC_SIGNATURES,
        include_soft_drop=False,
        use_cargo=True,
    )
    if p is None:
        return "probe_none", None
    tag = "FOUND" if p.found else p.stopped_reason
    return tag, (p.checked, p.expanded, p.depth)


# (label, preview, bridge_locks, max_states, beam, cand, check, min_depth)
MATRIX = [
    ("base   ms2k/bl2/pv5", 5, 2, 2_000, 80, 24, 20, 1),
    ("budget ms20k/bl2/pv5", 5, 2, 20_000, 80, 24, 20, 1),
    ("budget ms80k/bl3/pv5", 5, 3, 80_000, 200, 48, 200, 0),
    ("HORIZON ms80k/bl4/pv11", 11, 4, 80_000, 200, 48, 200, 0),
]


def main(argv):
    seed = int(argv[1]) if len(argv) > 1 else 255808013
    config = RecoveryConfig()
    print(f"seed={seed} harvesting gate-passing residues...")
    boards, scanned = harvest(seed, config)
    print(f"  scanned {scanned} pieces, captured {len(boards)} gate-passing boards\n")
    for i, b in enumerate(boards):
        grid = _visible_grid(b, config)
        occ = _grid_occupied(grid)
        mh = max_height(grid)
        avail = _available_pieces(config)
        vis = visible_blitz_state(b, preview_pieces=5)
        print(
            f"board {i}: occ={occ} max_h={mh} avail={avail} "
            f"hold={vis.hold} cur={vis.current} preview={''.join(vis.preview[:5])}"
        )
        for label, pv, bl, ms, beam, cand, check, md in MATRIX:
            tag, stats = probe(
                b, preview=pv, bridge_locks=bl, max_states=ms,
                beam=beam, cand=cand, check=check, min_depth=md,
            )
            print(f"    {label:24s} -> {tag:14s} {stats}")
        # optimistic sampled-tail solver (realistic preview)
        opt = choose_rust_pc_bridge_lock(
            b, preview_pieces=5, unseen_length=5, pc_max_states=2_000
        )
        print(f"    {'optimistic sampled pv5':24s} -> "
              f"{'FOUND' if opt is not None else 'none'}")
        sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv)
