"""Probe the PC findability funnel on 1-2 seeds. Run in the background.

    py -3 probe_pc_funnel.py parity_piececount 255808013 686087737

Prints score / pc_count / longest_streak / source_counts / pc_funnel per seed so
we can read whether re-entry fires and where the funnel collapses.
"""
import sys

from ttr.agent.blitz.benchmark import evaluate_recovery_seed
from ttr.agent.blitz.recovery import RecoveryConfig


def main(argv):
    mode = argv[1] if len(argv) > 1 else "parity_piececount"
    seeds = [int(s) for s in argv[2:]] or [255808013, 686087737]
    config = RecoveryConfig(pc_feasibility_mode=mode)
    print(f"mode={mode}")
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
