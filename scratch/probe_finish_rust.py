"""Universal completability of one chain residue, through the Rust solver.

The cell-assignment shortcut does not apply to a finish that clears lines
(``probe_cell_model.py``), so the only honest way to measure whether a fresh
bag finishes a twelve-cell residue is to solve it. Each solve is 40-130s, so
this samples rather than sweeps.

    py -3 scratch/probe_finish_rust.py <mask> [samples] [seed]
"""
import collections
import itertools
import random
import sys
import time

from ttr.agent.blitz.rust_core import _replay_rust_locks, solve_rust_pc_boundary
from ttr.agent.blitz.route_exec import board_is_empty, replay_route, target_from_lock
from ttr.agent.blitz.patterns import PcRoute, _route_observation
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.cli import _board_from_blitz_rust_boundary

PIECES = "IJLOSTZ"
REGION = 4


def main():
    mask = int(sys.argv[1])
    samples = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 909)
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    solved = 0
    replayed = 0
    per_hold = collections.Counter()
    tried = collections.Counter()
    started = time.time()
    for index in range(samples):
        held = PIECES[index % 7]
        bag3 = rng.choice(orders)
        tried[held] += 1
        board = _board_from_blitz_rust_boundary(
            bag3[0], held, bag3[1:7] + "IJLOSTZ", 1, initial_mask=mask, mask_lines=REGION
        )
        result = solve_rust_pc_boundary(
            current=bag3[0], hold=held, preview=bag3[1:7], bag_index=1,
            initial_mask=mask, max_locks=7, max_lines=REGION,
            candidate_limit=12, max_states=12_000, signatures="any",
            include_soft_drop=True, use_cargo=False,
        )
        ok = False
        for plan in result.plans:
            bridged = _replay_rust_locks(
                board, plan.locks, allow_hold=True,
                handling=DEFAULT_HANDLING, include_soft_drop=True,
            )
            if bridged is None:
                continue
            final, locks = bridged
            if not board_is_empty(final):
                continue
            route = PcRoute(
                name=f"chain-finish-{held}-{bag3}",
                targets=tuple(target_from_lock(lock) for lock in locks),
                start_observation=_route_observation(board),
            )
            landed = replay_route(board, route)
            if landed is not None and board_is_empty(landed):
                ok = True
                break
        solved += bool(result.plans)
        replayed += ok
        per_hold[held] += ok
        clear_legal_locks_cache()
        print(f"[{index + 1}/{samples}] H'={held} bag3={bag3} "
              f"plans={len(result.plans)} replayed={ok} "
              f"{time.time() - started:.0f}s", flush=True)
    print(f"\nmask={mask} plans {solved}/{samples} replay-validated "
          f"{replayed}/{samples} = {replayed / samples:.3f}")
    for held in PIECES:
        print(f"  H'={held}: {per_hold[held]}/{tried[held]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
