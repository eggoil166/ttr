"""How often does a second perfect clear complete, from the libraries alone?

Drives ``_default_pc_hook`` decision by decision from a fresh board with the
opener and chain libraries loaded and the live solver turned down to nothing,
so every placement it makes has to come out of a library. Counts all-clears.

    py -3 scratch/probe_chain_rate.py [seeds] [seed0] [--smoke]
"""
import collections
import itertools
import random
import sys

from ttr.agent.blitz.opener_routes import load_chained_route_libraries
from ttr.agent.blitz.recovery import RecoveryConfig, _CommitmentState, _default_pc_hook
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"
MAX_PIECES = 22


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    smoke = "--smoke" in sys.argv
    count = int(args[0]) if args else 60
    rng = random.Random(int(args[1]) if len(args) > 1 else 20260829)
    if smoke:
        setup, completion = load_chained_route_libraries(
            bridge_path="data/blitz/pco_chain_bridge_routes.smoke.json",
            finish_path="data/blitz/pco_chain_finish_routes.smoke.json",
        )
    else:
        setup, completion = load_chained_route_libraries()
    print(f"stage 1 {len(setup.routes)} routes, stage 2 {len(completion.routes)}",
          flush=True)
    config = RecoveryConfig(
        pc_max_locks=1, pc_max_lines=1, pc_tail_limit=1,
        pc_candidate_limit=1, pc_max_states=1,
        opener_route_library=setup, completion_route_library=completion,
    )
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    tally = collections.Counter()
    stages = collections.Counter()
    funnels = collections.Counter()
    for index in range(count):
        board = Board(list("".join(rng.choice(orders) for _ in range(5))))
        state = _CommitmentState()
        clears = 0
        for _ in range(MAX_PIECES):
            decision = _default_pc_hook(board, config, state)
            if decision is None:
                break
            board = decision.lock.board
            if board.lock_metadata and board.lock_metadata[-1].all_clear:
                clears += 1
        tally[clears] += 1
        # The commit count is the chain's own funnel, and a cleaner one than
        # the route counters: 2 is the opener alone, 3 is a bridge that found
        # no setup, 4 is a setup that found no completion, 5 is the whole
        # chain. Nothing else distinguishes those.
        stages[state.funnel.route_commit] += 1
        for key, value in state.funnel.items():
            funnels[key] += value
        if index % 20 == 19:
            clear_legal_locks_cache()
            print(f"  {index + 1}/{count}: {dict(sorted(tally.items()))}", flush=True)
    total = sum(tally.values())
    ones = sum(count for clears, count in tally.items() if clears >= 1)
    twos = sum(count for clears, count in tally.items() if clears >= 2)
    print(f"\nseeds {total}")
    print(f"  >=1 PC: {ones}/{total} = {ones / total:.4f}")
    print(f"  >=2 PC: {twos}/{total} = {twos / total:.4f}")
    if ones:
        print(f"  chain rate given an opener PC: {twos / ones:.4f}")
    print(f"  distribution: {dict(sorted(tally.items()))}")
    labels = {0: "no opener setup", 1: "no opener completion", 2: "no bridge",
              3: "no chain setup", 4: "no chain completion", 5: "full chain"}
    print("  commits: " + ", ".join(
        f"{count} {labels.get(commits, commits)}"
        for commits, count in sorted(stages.items())))
    print(f"  funnel: { {k: v for k, v in sorted(funnels.items()) if v} }")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
