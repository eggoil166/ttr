"""The chain's end-to-end rate through the WIRED runtime, not the library.

Every projection on this branch that was measured anywhere but through the
thing that actually plays has come back down. The library-level probe asked
PcTransitionLibrary directly; this runs whole games through RecoveryPolicy and
counts perfect clears, which is the only number that can be quoted as the
agent's.

Two arms over the same seeds:

    opener        opener_route_library + completion_route_library
    opener+chain  the same, plus chain_stage_a_library + stage_b_library

Same seeds, same config otherwise, so the difference is the chain and nothing
else. The unlibraried default path is checked separately and far more cheaply
by probe_default_regression.py, which compares every field against a
fingerprint taken before the change.

    py -3 scratch/probe_wired_chain.py [seeds] [max-pieces] [first-seed]
"""
from __future__ import annotations

import pathlib
import statistics
import sys
import time
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ttr.agent.blitz.benchmark import evaluate_recovery_seed
from ttr.agent.blitz.opener_routes import (
    load_leftover_route_libraries,
    load_opener_route_libraries,
)
from ttr.agent.blitz.recovery import RecoveryConfig


def main() -> int:
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    max_pieces = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 20260906
    setup, completion = load_opener_route_libraries()
    stage_a, stage_b = load_leftover_route_libraries()
    # No unlibraried arm here. It is 127 s a seed against 3 for the route-driven
    # ones -- the per-piece belief search is the thing a library replaces -- and
    # it would be 85 minutes to re-derive what probe_default_regression.py
    # settles field-for-field in five.
    arms = {
        "opener": {
            "opener_route_library": setup,
            "completion_route_library": completion,
        },
        "opener+chain": {
            "opener_route_library": setup,
            "completion_route_library": completion,
            "chain_stage_a_library": stage_a,
            "chain_stage_b_library": stage_b,
        },
    }
    totals: dict[str, Counter] = {name: Counter() for name in arms}
    per_seed: dict[str, list[int]] = {name: [] for name in arms}
    started = time.time()
    for index in range(seeds):
        seed = first + index
        for name, overrides in arms.items():
            evaluation = evaluate_recovery_seed(
                seed,
                config=RecoveryConfig(**overrides),
                max_pieces=max_pieces,
                frame_limit=2_000_000,
            )
            totals[name]["all_clears"] += evaluation.pc_count
            totals[name]["score"] += evaluation.score
            totals[name]["two_or_more"] += evaluation.pc_count >= 2
            per_seed[name].append(evaluation.pc_count)
        if index % 5 == 4:
            print(f"  {index + 1}/{seeds} seeds, {time.time() - started:.0f}s",
                  flush=True)
    print(f"\n{seeds} seeds, max_pieces {max_pieces}")
    print(f"{'arm':>13} {'PCs':>6} {'PCs/game':>9} {'>=2 PCs':>8} "
          f"{'score/game':>11}")
    for name in arms:
        total = totals[name]
        print(f"{name:>13} {total['all_clears']:>6} "
              f"{total['all_clears'] / seeds:>9.3f} "
              f"{total['two_or_more'] / seeds:>8.3f} "
              f"{total['score'] / seeds:>11.0f}")
    chain = totals["opener+chain"]["all_clears"] - totals["opener"]["all_clears"]
    print(f"\nchain's contribution: {chain} extra perfect clears over {seeds} "
          f"games = {chain / seeds:.3f} a game")
    both = sum(1 for a, b in zip(per_seed["opener"], per_seed["opener+chain"])
               if b < a)
    if both:
        print(f"WARNING: the chain LOST a perfect clear on {both} seeds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
