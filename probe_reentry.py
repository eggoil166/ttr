"""Probe horizon-aware guaranteed re-entry: score, recurrence, runtime.

    py -3 probe_reentry.py 255808013 686087737

Compare against the off-switch (min_coverage unreachable) to isolate the feature:
    py -3 probe_reentry.py off 255808013
Run in the background.
"""
import sys

from ttr.agent.blitz.benchmark import evaluate_recovery_seed
from ttr.agent.blitz.recovery import RecoveryConfig


def main(argv):
    args = argv[1:]
    off = bool(args) and args[0] == "off"
    if off:
        args = args[1:]
    seeds = [int(s) for s in args] or [255808013, 686087737]
    config = RecoveryConfig(pc_reentry_min_coverage=1.1) if off else RecoveryConfig()
    print(f"mode={'off' if off else 'guaranteed'} min_cov={config.pc_reentry_min_coverage}")
    for seed in seeds:
        ev = evaluate_recovery_seed(seed, config=config)
        print(
            f"seed={seed} score={ev.score:,} pc_count={ev.pc_count} "
            f"longest_streak={ev.longest_pc_streak} wall={ev.wall_seconds:.0f}s"
        )
        print(f"  sources: {dict(ev.source_counts)}")
        print(f"  funnel:  {dict(ev.pc_funnel)}")
        sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv)
