"""Fingerprint the DEFAULT policy -- every library None -- field by field.

The chain's whole safety claim is that a config with no chain libraries plays
exactly as it did before the wiring. That is an assertion about behaviour, so
it is checked as one: three seeds, eighty pieces, and every number the
evaluation reports, compared against the file the same probe wrote before the
change.

Same three seeds and the same eighty pieces as the fingerprint taken across the
mask-key change (``scratch/default_regression_before.txt``), so the two are
directly comparable and a regression anywhere between them shows up here.

    py -3 scratch/probe_default_regression.py [out-path]


Comparing on Windows: this writes through a redirected stdout, which translates
LF to CRLF, while the committed fingerprint is LF (this repo is LF-only). A
plain `diff` then reports every line as changed when nothing has. Use
`diff --strip-trailing-cr`, or compare on a platform that does not translate.
"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ttr.agent.blitz.benchmark import evaluate_recovery_seed
from ttr.agent.blitz.recovery import RecoveryConfig

SEEDS = (255808013, 686087737, 550069346)


def main() -> int:
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    lines = []
    for seed in SEEDS:
        evaluation = evaluate_recovery_seed(
            seed, config=RecoveryConfig(), max_pieces=80
        )
        sources = dict(evaluation.source_counts)
        lines.append(
            f"seed={seed} score={evaluation.score} level={evaluation.level} "
            f"pieces={evaluation.pieces_placed} frames={evaluation.total_frames} "
            f"pc={evaluation.pc_count} streak={evaluation.longest_pc_streak} "
            f"sources={sources}"
        )
        print(lines[-1], flush=True)
    if out is not None:
        out.write_bytes("\n".join(lines).encode() + bytes([10]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
