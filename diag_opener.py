"""Why does the HIGH-budget opener PC commit but never complete (pc_count 1->0)?

Wrap choose_rust_pc_lock (opener commit) and choose_rust_pc_continuation_lock
(per-piece follow) in the recovery module with logging, then step the REAL recovery
policy through the opening ~20 pieces at LOW budget (5000/32, completes) vs HIGH
budget (80000/64, regresses). Logs the committed (signature, goal_locks) and exactly
where the continuation returns None (the derail point).

    py -3 diag_opener.py 255808013

Run in background.
"""
import sys

import ttr.agent.blitz.recovery as rec
from ttr.board import Board
from ttr.prng import generate_sequence
from ttr.agent.blitz_score import BlitzScoreState, score_lock_metadata
from ttr.agent.cost import replay_inputs
from ttr.agent.blitz.recovery import RecoveryConfig, RecoveryPolicy

_real_opener = rec.choose_rust_pc_lock
_real_cont = rec.choose_rust_pc_continuation_lock


def _wrap():
    def opener(board, **kw):
        r = _real_opener(board, **kw)
        if r is None:
            print("    [opener] choose_rust_pc_lock -> None")
        else:
            print(
                f"    [opener] commit signature={r.candidate.signature!r} "
                f"goal_locks={r.candidate.goal_locks}"
            )
        sys.stdout.flush()
        return r

    def cont(board, *, remaining_signature, remaining_locks, **kw):
        r = _real_cont(
            board,
            remaining_signature=remaining_signature,
            remaining_locks=remaining_locks,
            **kw,
        )
        print(
            f"    [cont] remaining_sig={remaining_signature} "
            f"remaining_locks={remaining_locks} -> "
            f"{'lock' if r is not None else 'None (derail)'}"
        )
        sys.stdout.flush()
        return r

    rec.choose_rust_pc_lock = opener
    rec.choose_rust_pc_continuation_lock = cont


def run(seed, label, config, max_pieces=24):
    print(f"\n=== {label}: pc_max_states={config.pc_max_states} "
          f"pc_candidate_limit={config.pc_candidate_limit} ===")
    policy = RecoveryPolicy.with_defaults(config)
    board = Board(generate_sequence(seed, 1800))
    score_state = BlitzScoreState()
    st = policy._commitment_state
    pcs = 0
    for i in range(max_pieces):
        decision = policy.choose(board, score_state=score_state)
        if decision is None:
            print(f"  piece {i}: decision=None (stop)")
            break
        nb = replay_inputs(board, decision.lock.input_sequence, handling=config.handling)
        if not nb.lock_history:
            print(f"  piece {i}: no lock (stop)")
            break
        md = nb.lock_metadata[-1]
        score_state, _ = score_lock_metadata(score_state, md, frames=decision.lock.frames)
        ac = "ALL_CLEAR" if md.all_clear else ""
        print(
            f"  piece {i}: src={decision.source} cleared={md.lines_cleared} {ac} "
            f"| active={st.active} sig={st.signature} max_locks={st.max_locks} "
            f"start={st.start_lock_count}"
        )
        sys.stdout.flush()
        board = nb
        if md.all_clear:
            pcs += 1
            print(f"    -> PC #{pcs} completed at piece {i}")
    print(f"  result: {pcs} PC(s) in {max_pieces} pieces")


def main(argv):
    seed = int(argv[1]) if len(argv) > 1 else 255808013
    _wrap()
    run(seed, "LOW budget", RecoveryConfig(pc_reentry_min_coverage=1.1))
    run(
        seed, "HIGH budget",
        RecoveryConfig(pc_reentry_min_coverage=1.1, pc_max_states=80_000,
                       pc_candidate_limit=64),
    )


if __name__ == "__main__":
    main(sys.argv)
