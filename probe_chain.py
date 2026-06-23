"""Probe the post-PC CHAINING lever: raise the empty-board opener/continuation PC
budget so the bot chains PCs from controlled post-PC boundaries instead of stopping
after the opener.

chain_eval measured ~5.5-deep chains at candidate_limit=64 / max_states=80000; the
live recovery config uses 32 / 5000 (a ~16x gap), so the live chain may just be
budget-starved. The re-entry SCREEN is turned OFF (min_coverage=1.1) to isolate the
chaining lever and avoid the ~10min/call screen blowup.

Baseline (re-entry off, opener budget 5000/32): seed 255808013 -> 845,188 / pc_count=1.

    py -3 probe_chain.py 255808013

Run in background.
"""
import sys

from ttr.agent.blitz.benchmark import evaluate_recovery_seed
from ttr.agent.blitz.recovery import RecoveryConfig


def main(argv):
    seeds = [int(s) for s in argv[1:]] or [255808013]
    config = RecoveryConfig(
        pc_reentry_min_coverage=1.1,  # re-entry screen OFF (isolate chaining)
        pc_max_states=80_000,
        pc_candidate_limit=64,
    )
    print(
        "chaining probe: empty-board opener/continuation budget "
        "max_states=80000 candidate_limit=64, re-entry OFF"
    )
    sys.stdout.flush()
    for seed in seeds:
        ev = evaluate_recovery_seed(seed, config=config)
        print(
            f"seed={seed} score={ev.score:,} pc_count={ev.pc_count} "
            f"longest_streak={ev.longest_pc_streak} wall={ev.wall_seconds:.0f}s"
        )
        print(f"  sources: {dict(ev.source_counts)}")
        sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv)
