"""How many distinct residues can a three-placement bridge reach, per landing?

No solver: this is the bridge half of the chain rate, and it bounds how much a
single canonical residue can ever cover. Reports the total, the overhang-free
subset (which is what the stage-2 gate admits without raising
completion_trigger_max_covered), and how often a NAMED residue is among them.

    py -3 scratch/probe_bridge_supply.py [landings] [seed] [mask ...]
"""
import collections
import sys

from probe_three_stage import RecoveryConfig, bumpiness, flat_steps, opener_landing
from ttr.agent.blitz.patterns import _route_observation
from ttr.agent.blitz.recovery import _visible_grid
from ttr.agent.blitz.value_eval import covered_cells
from ttr.agent.input_planner import clear_legal_locks_cache

import random


def main():
    landings = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 31337)
    named = [int(value) for value in sys.argv[3:]] or [1073138892800, 995910221824]
    hits = collections.Counter()
    totals = []
    frees = []
    for index in range(landings):
        bag1, landing, _name = opener_landing(rng)
        observation = _route_observation(landing)
        every = flat_steps(landing, 3, 2)
        free = [
            key for key, value in every.items()
            if not covered_cells(_visible_grid(value[0], RecoveryConfig()))
        ]
        masks = {mask for mask, _hold in free}
        totals.append(len(every))
        frees.append(len(free))
        for mask in named:
            hits[mask] += mask in masks
        print(f"[{index + 1}/{landings}] bag1={bag1} hold={observation.hold} "
              f"bridges={len(every)} overhang-free={len(free)} "
              f"distinct-free-masks={len(masks)} "
              f"named-hit={[mask in masks for mask in named]}", flush=True)
        clear_legal_locks_cache()
    print(f"\nbridges per landing: mean {sum(totals)/len(totals):.0f}, "
          f"overhang-free mean {sum(frees)/len(frees):.0f}")
    for mask in named:
        print(f"  residue {mask} reachable on {hits[mask]}/{landings} landings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
