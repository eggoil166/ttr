"""Exact behavioural fingerprint of the DEFAULT recovery policy.

    py -3 probe_default_regression.py                    # the baseline seeds
    py -3 probe_default_regression.py --pieces 200 12345 # ad hoc

A score is a coarse regression gate. One chaotic 800-piece game landing "near
845K" cannot distinguish "unchanged" from "changed by less than the noise", and
it costs ~25 minutes a seed. This prints the whole trajectory summary instead --
score, level, pieces, frames, PC count, streak and the per-source lock histogram
-- over a fixed prefix of play, so two revisions are compared field by field in
a couple of minutes.

Used to prove the committed-opener-route work did not move the default. The
procedure, which is the point of the script:

    py -3 probe_default_regression.py > after.txt
    git checkout <pre-change-rev> -- ttr/agent/blitz/patterns.py \
                                     ttr/agent/blitz/recovery.py
    py -3 probe_default_regression.py > before.txt
    git checkout HEAD -- ttr/agent/blitz/patterns.py ttr/agent/blitz/recovery.py
    diff before.txt after.txt        # must be empty

`ec9645d` (pre-plan) against `1c2f4f6` was empty in every field on all three
seeds at --pieces 80.

SEEDS is the pair the ~845K/785K recovery-harness baseline has been measured on
since the 2026-06-18 findability handoff. 550069346 is here only because the
2026-08-24 plan mistook it for the second of that pair -- it is a seed from an
unrelated Rust-fork study and has no published baseline. Keep all three: the
comparison is against the other revision, not against a remembered number, so a
seed with no baseline is still a perfectly good witness.

Deliberately NOT parameterised on RecoveryConfig. The whole question this
answers is whether the DEFAULT moved, and a flag inviting a non-default config
would let someone answer a different question with the same command.
"""
from __future__ import annotations

import sys

from ttr.agent.blitz.benchmark import evaluate_recovery_seed

SEEDS = (255808013, 686087737, 550069346)
# Long enough to exercise the gate, the screen and the fallback ranker; short
# enough to rerun on both revisions inside a coffee break. The full-game score
# is not the point -- reproducing the trajectory exactly is.
DEFAULT_PIECES = 80


def fingerprint(seed: int, *, pieces: int) -> str:
    ev = evaluate_recovery_seed(seed, max_pieces=pieces)
    return (
        f"seed={seed} score={ev.score} level={ev.level} "
        f"pieces={ev.pieces_placed} frames={ev.total_frames} "
        f"pc={ev.pc_count} streak={ev.longest_pc_streak} "
        f"sources={dict(ev.source_counts)}"
    )


def main(argv: list[str]) -> int:
    argv = list(argv[1:])
    pieces = DEFAULT_PIECES
    if "--pieces" in argv:
        i = argv.index("--pieces")
        if i + 1 >= len(argv):
            raise SystemExit("--pieces needs a value")
        pieces = int(argv[i + 1])
        del argv[i : i + 2]
    seeds = tuple(int(s) for s in argv) or SEEDS
    for seed in seeds:
        print(fingerprint(seed, pieces=pieces))
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
