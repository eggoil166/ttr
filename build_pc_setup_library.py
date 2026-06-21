"""Build the canonical PC-able setup library from real value-layer play.

    py -3 build_pc_setup_library.py 255808013            # pilot: 1 seed
    py -3 build_pc_setup_library.py 255808013 686087737  # more seeds

Multi-hour (the belief ranker is ~10 min/residue); run in the background. Saves
data/blitz/pc_setup_library.json and prints the recurrence analysis.
"""
import sys

from ttr.agent.blitz.recovery import RecoveryConfig
from ttr.agent.blitz.rust_core import DEFAULT_RUST_PC_SIGNATURES
from ttr.agent.blitz.pc_setup_library import (
    harvest_templates,
    save_library,
    analyze_recurrence,
)

LIBRARY_PATH = "data/blitz/pc_setup_library.json"
REGION_LINES = 6
COVERAGE_THRESHOLD = 0.95
WITNESS_PREVIEW = 11

# Guarantee budget: belief coverage at REALISTIC 5 preview over sampled tails.
RANK_KWARGS = dict(
    unseen_length=5,
    continuation_limit=50,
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
    signatures=DEFAULT_RUST_PC_SIGNATURES,
)

# Witness budget: concrete plan with OFFLINE lookahead (deep preview, big budget).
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


def _log(seed, pieces, t):
    print(
        f"  KEEP seed={seed} piece={pieces} mask_bits={bin(t.key.mask).count('1')} "
        f"hold={t.key.hold} phase={t.key.phase} cov={t.coverage:.2f} "
        f"witness_locks={len(t.witness_plan)}"
    )
    sys.stdout.flush()


def main(argv):
    seeds = [int(s) for s in argv[1:]] or [255808013]
    config = RecoveryConfig()
    print(f"building library from seeds={seeds} (region_lines={REGION_LINES})")
    sys.stdout.flush()
    templates = harvest_templates(
        seeds,
        config,
        region_lines=REGION_LINES,
        coverage_threshold=COVERAGE_THRESHOLD,
        rank_kwargs=RANK_KWARGS,
        witness_kwargs=WITNESS_KWARGS,
        witness_preview=WITNESS_PREVIEW,
        max_pieces=400,
        stride=25,
        target=None,  # no per-seed cap; harvest the whole game
        on_keep=_log,
    )
    save_library(templates, LIBRARY_PATH)
    stats = analyze_recurrence(templates)
    print(f"\nsaved {len(templates)} templates -> {LIBRARY_PATH}")
    print(f"  total_residues_kept: {stats.total_residues_kept}")
    print(f"  distinct_keys:       {stats.distinct_keys}")
    print(f"  max_occurrences:     {stats.max_occurrences}")
    print(f"  mean_occurrences:    {stats.mean_occurrences:.2f}")
    print(f"  coverage min/mean:   {stats.coverage_min:.2f} / {stats.coverage_mean:.2f}")


if __name__ == "__main__":
    main(sys.argv)
