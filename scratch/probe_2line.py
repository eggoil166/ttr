"""Coverage of a five-placement two-line PC from an empty board.

Five placements is 20 cells is exactly two rows, and five placements need only
``hold + current + preview[0:4]`` -- pieces that are certain at ANY bag phase.
So a two-line PC needs no stage-2 handoff and no bag deduction, unlike the
ten-placement opener. The question this answers is whether it is *solvable*
often enough to chain.

    py -3 scratch/probe_2line.py <samples-per-phase>
"""
import random
import sys
from collections import Counter

from ttr.agent.blitz.rust_core import solve_rust_pc_boundary

PIECES = "IJLOSTZ"
SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 40
MAX_LINES = int(sys.argv[2]) if len(sys.argv) > 2 else 2
MAX_LOCKS = (MAX_LINES * 5) // 2


def queue_from(rng, bags=4):
    out = []
    for _ in range(bags):
        bag = list(PIECES)
        rng.shuffle(bag)
        out.extend(bag)
    return out


def boundary(rng, phase, with_hold):
    """A (current, hold, preview) triple consistent with ``phase``."""
    q = queue_from(rng)
    # phase == index of the NEXT piece to be dealt, so current sits at phase-1.
    start = phase - 1 if phase >= 1 else 6
    current = q[start]
    preview = "".join(q[start + 1 : start + 6])
    hold = rng.choice(PIECES) if with_hold else None
    return current, hold, preview


def main():
    rng = random.Random(20260825)
    totals = Counter()
    for with_hold in (True, False):
        for phase in range(7):
            solved = 0
            for _ in range(SAMPLES):
                current, hold, preview = boundary(rng, phase, with_hold)
                result = solve_rust_pc_boundary(
                    current=current,
                    hold=hold,
                    preview=preview,
                    bag_index=phase,
                    initial_mask=0,
                    max_locks=MAX_LOCKS,
                    max_lines=MAX_LINES,
                    candidate_limit=64,
                    max_states=200_000,
                    signatures="any",
                    include_soft_drop=True,
                )
                solved += bool(result.plans)
            totals[(with_hold, phase)] = solved
            print(
                f"hold={'yes' if with_hold else 'no ':>3} phase={phase} "
                f"solved={solved}/{SAMPLES} = {solved / SAMPLES:.1%}",
                flush=True,
            )
    for with_hold in (True, False):
        total = sum(v for (h, _p), v in totals.items() if h == with_hold)
        print(
            f"hold={with_hold}: {total}/{SAMPLES * 7} = {total / (SAMPLES * 7):.1%}"
        )


if __name__ == "__main__":
    main()
