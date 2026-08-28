"""Probe the PC findability funnel on 1-2 seeds. Run in the background.

    py -3 probe_pc_funnel.py parity_piececount 255808013 686087737
    py -3 probe_pc_funnel.py --routes parity_piececount 255808013
    py -3 probe_pc_funnel.py --routes --max-pieces 12 --seeds 400 parity_piececount

Prints score / pc_count / longest_streak / source_counts / pc_funnel per seed so
we can read whether re-entry fires and where the funnel collapses.

``--routes`` loads the committed PCO opener/completion libraries into the config.
The JSON is ~18 MB, so it is loaded once and shared across every seed. The same
libraries are reachable from the shipped CLI as
``py -3 main.py --blitz-recovery-benchmark N --blitz-opener-routes``; this probe
exists for the funnel read-out, not because it is the only way in.

``--max-pieces N`` truncates each game after N locks, isolating the OPENER from
the rest of the game so the funnel counts one bag rather than a whole blitz.
**Use 12.** The opener is exactly ten locks -- six stage-1 setup then four
stage-2 completion -- and ``route_complete`` is charged on the decision AFTER the
board goes empty, so twelve is the smallest window that observes the whole
thing. Truncation is faithful: ``evaluate_recovery_seed`` tests the limit at the
top of its loop, before ``policy.choose``, and nothing in the policy sees it, so
decisions 1..N are the ones a full game makes. Verified at N=25, where the route
counters do not move on either a completing seed or a stage-2-gap seed.

``--seeds K`` sweeps K deterministic pseudo-random seeds instead of the listed
ones and prints a per-seed line plus an aggregate summary.

``--shards N --shard I`` takes every Nth seed of that list starting at I, so N
processes cover it between them. The list is built once from a fixed RNG seed,
so the shards partition the same population and their logs concatenate.

DO NOT SWEEP SEQUENTIAL SEEDS. ``sweep_seeds`` draws uniformly over the 31-bit
seed space for a reason: the TETR.IO PRNG seeded with small consecutive integers
is badly non-uniform over bag-1 orderings. Seeds 1..2000 produce only **611
distinct** first bags out of 5040, and they are the wrong 611 -- they
over-represent the orderings the rigid PCO cell assignment happens to cover.
Measured stage-1 coverage of the committed opener library:

    sequential 1..2000            49.45%
    sequential 10**6..10**6+2000  42.90%
    uniform, rng seed 20260825    39.75%
    uniform, rng seed 1           39.90%
    uniform, rng seed 99          40.30%
    uniform, rng seed 12345       39.35%
    exhaustive ground truth       38.41%

Those six rows were measured against the library as it stood before stage 1
searched for the residue shape rather than one cell assignment. The ground
truth is now **43.49%** and the four uniform draws were not repeated; the
point they make -- that ``range(N)`` over-reports and uniform draws do not --
is a property of the seed source and does not depend on which library is
loaded.

``range(N)`` is the obvious thing to reach for and it over-reports this opener
by about eleven points. Four independent uniform draws agree with each other and
with the ground truth; the sequential ones do not.
"""
import random
import sys
from collections import Counter

from ttr.agent.blitz.benchmark import evaluate_recovery_seed
from ttr.agent.blitz.recovery import RecoveryConfig
from ttr.agent.input_planner import clear_legal_locks_cache

SWEEP_RNG_SEED = 20260825


def route_libraries():
    """The committed PCO libraries, loaded once.

    Delegates to the package loader rather than reaching into the generator for
    the paths. ``--blitz-opener-routes`` on the CLI goes through the same
    function, so this probe and the production switch cannot end up loading
    different files.
    """
    from ttr.agent.blitz.opener_routes import load_opener_route_libraries

    return load_opener_route_libraries()


def sweep_seeds(count):
    rng = random.Random(SWEEP_RNG_SEED)
    return [rng.randrange(1, 2**31 - 1) for _ in range(count)]


def _pop(argv, flag):
    if flag in argv:
        argv.remove(flag)
        return True
    return False


def _pop_value(argv, flag, cast):
    if flag not in argv:
        return None
    i = argv.index(flag)
    if i + 1 >= len(argv):
        # A trailing flag would otherwise die on an IndexError deep in argv
        # slicing, several hours into a detached sweep whose log says nothing.
        raise SystemExit(f"{flag} needs a value")
    value = cast(argv[i + 1])
    del argv[i : i + 2]
    return value


def main(argv):
    argv = list(argv[1:])
    use_routes = _pop(argv, "--routes")
    max_pieces = _pop_value(argv, "--max-pieces", int)
    sweep = _pop_value(argv, "--seeds", int)
    shards = _pop_value(argv, "--shards", int)
    shard = _pop_value(argv, "--shard", int)

    mode = argv[0] if argv else "parity_piececount"
    seeds = [int(s) for s in argv[1:]] or [255808013, 686087737]
    if sweep is not None:
        seeds = sweep_seeds(sweep)
        if shards is not None:
            seeds = seeds[shard::shards]

    kwargs = {}
    if max_pieces is not None:
        kwargs["max_pieces"] = max_pieces

    opener_library = completion_library = None
    if use_routes:
        opener_library, completion_library = route_libraries()
    config = RecoveryConfig(
        pc_feasibility_mode=mode,
        opener_route_library=opener_library,
        completion_route_library=completion_library,
    )
    print(
        f"mode={mode} routes={use_routes} max_pieces={max_pieces} "
        f"seeds={len(seeds)} shard={shard}/{shards}"
    )
    sys.stdout.flush()

    totals = Counter()
    committed = completed = cleared = 0
    for index, seed in enumerate(seeds, 1):
        ev = evaluate_recovery_seed(seed, config=config, **kwargs)
        funnel = dict(ev.pc_funnel)
        print(
            f"seed={seed} score={ev.score:,} pc_count={ev.pc_count} "
            f"longest_streak={ev.longest_pc_streak} wall={ev.wall_seconds:.0f}s"
        )
        print(f"  sources: {dict(ev.source_counts)}")
        print(f"  funnel:  {funnel}")
        sys.stdout.flush()
        totals.update(funnel)
        committed += int(funnel.get("route_commit", 0) > 0)
        completed += int(funnel.get("route_complete", 0) > 0)
        cleared += int(ev.pc_count > 0)
        # _LEGAL_LOCKS_CACHE grows past 2 GB on a long sweep, and several
        # shards run at once, so drop it often rather than cheaply.
        if index % 5 == 0:
            clear_legal_locks_cache()

    n = len(seeds)
    if n > 1:
        print()
        print(f"=== {n} seeds ===")
        print(f"summed funnel: {dict(sorted(totals.items()))}")
        # The gate, not a caveat. A defective route -- unkeyed, or with no
        # targets -- is dropped before either miss bucket is charged, so a
        # malformed library makes every coverage rate below read a FALSE ZERO,
        # which is worse than reading high. Refuse to print the rates at all
        # rather than print numbers a reader would reasonably trust.
        defective = totals.get("route_miss_defective", 0)
        if defective:
            print()
            print(f"!! route_miss_defective = {defective}: the library is malformed.")
            print("!! No coverage rate is computable from this run. Rates suppressed.")
            print("!! Note the count is (defective entries) x (lookups that saw them),")
            print("!! so it is a yes/no signal -- one bad entry can score in the dozens.")
            return 1
        print(f"seeds with route_commit>0:   {committed}/{n} = {committed / n:.1%}")
        print(f"seeds with route_complete>0: {completed}/{n} = {completed / n:.1%}")
        print(f"seeds with pc_count>0:       {cleared}/{n} = {cleared / n:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
