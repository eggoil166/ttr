"""opener_pc_rate, computed from the committed libraries through the runtime index.

Not read from the coverage metadata: the metadata is written by the sweep that
built the libraries, and the point of this is to check that a change to how
routes are SELECTED has not moved what the agent achieves.

The rate is exact, not sampled. Stage 1 commits the first route in file order
under the empty board's key -- every route in that group was built for that
exact bag, so its first target always resolves -- and the residue that route
leaves converts at the stage-2 rate of its own (mask, withheld piece). So

    rate = sum over the 5040 bag-1 orderings of
           stage2_rate(residue mask, withheld piece) / 5040

Both halves are read straight out of ``PcTransitionLibrary``'s own index, and a
sample is put through ``_commit_library_route`` itself to show that "first in
file order" is really what commits.

    py -3 scratch/measure_opener_rate.py [runtime-sample]
"""
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from backfill_route_masks import simulate
from ttr.agent.blitz.patterns import (
    PcTransitionLibrary,
    load_pc_routes_json,
    transition_key,
)
from ttr.agent.blitz.recovery import RecoveryConfig, _CommitmentState, _commit_library_route
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"
SETUP = "data/blitz/pco_setup_routes.json"
COMPLETION = "data/blitz/pco_completion_routes.json"
COVERAGE = "data/blitz/pco_route_coverage.json"
BAG2_FILLER = "IJLOSTZ"


def withheld(route):
    """The bag-1 letter the setup route never places, and therefore holds."""
    observation = route.start_observation
    bag = {observation.current, *observation.preview}
    bag |= {piece for piece in PIECES if piece not in bag}
    placed = {target.piece for target in route.targets}
    missing = sorted(bag - placed)
    if len(missing) != 1:
        raise ValueError(f"{route.name}: {len(missing)} unplaced pieces")
    return missing[0]


def main():
    sample = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    setups = load_pc_routes_json(SETUP)
    completions = load_pc_routes_json(COMPLETION)

    # Stage 2: which (residue, withheld piece) answers which bag-2 keys.
    answered = defaultdict(set)
    for route in completions:
        answered[(route.start_mask, route.start_observation.hold)].add(
            transition_key(route.start_observation)
        )

    # Stage 1: the first route under each empty-board key is the committed one.
    committed = {}
    for route in setups:
        key = transition_key(route.start_observation)
        if key not in committed:
            committed[key] = route

    families = Counter()
    for route in committed.values():
        families[(simulate(0, route.targets), withheld(route))] += 1

    # Summed per family, in the coverage file's own combination order, because
    # the comparison is bit-for-bit and floating-point addition is not
    # associative: the same quantity summed over 4292 individual orderings
    # comes out as 0.61994614512475, which is the same number and a different
    # float. The exact value is printed as a fraction alongside, which is the
    # order-independent statement.
    coverage = json.loads(Path(COVERAGE).read_text(encoding="utf-8"))
    order = [
        (coverage["stage1"][name]["residue_mask"], held)
        for name, held in (tuple(pair) for pair in coverage["combinations"])
    ]
    # A family may legitimately commit nothing: two combinations whose
    # stage-1 coverage is identical are ordered, and the second never wins a
    # key. That is not a defect in the coverage file, it is dead weight in the
    # library, so it is reported rather than asserted away.
    idle = [family for family in order if family not in families]
    if idle:
        print(f"  families that commit nothing: {idle}")
    assert set(families) <= set(order), (sorted(order), sorted(families))
    rate = sum(
        families[family] * (len(answered[family]) / 5040) for family in order
    ) / 5040
    exact = Fraction(
        sum(families[family] * len(answered[family]) for family in order),
        5040 * 5040,
    )

    print(f"stage 1: {len(committed)}/5040 orderings keyed "
          f"({len(committed) / 5040:.10f})")
    for family in order:
        print(f"  residue {family[0]} hold {family[1]}: {families[family]} "
              f"orderings, stage-2 {len(answered[family])}/5040 = "
              f"{len(answered[family]) / 5040:.6f}")
    print(f"opener_pc_rate = {rate!r}   exact {exact} = {float(exact)!r}")
    recorded = coverage["opener_pc_rate"]
    print(f"coverage file  = {recorded!r}   identical: {rate == recorded}")
    if rate != recorded:
        raise SystemExit("opener_pc_rate moved")

    # The runtime really does commit the first route in file order, and the
    # mask filter really does keep it.
    config = RecoveryConfig(pc_max_locks=1, pc_max_lines=1, pc_tail_limit=1,
                            pc_candidate_limit=1, pc_max_states=1)
    library = PcTransitionLibrary(setups)
    keys = list(committed)
    step = max(1, len(keys) // sample)
    checked = 0
    for key in keys[::step][:sample]:
        expected = committed[key]
        observation = expected.start_observation
        bag = [observation.current, *observation.preview]
        bag += [piece for piece in PIECES if piece not in bag]
        state = _CommitmentState()
        board = Board(bag + list(BAG2_FILLER))
        emitted, gap = _commit_library_route(board, state, config, library)
        assert emitted is not None and not gap, expected.name
        assert state.route.name == expected.name, (state.route.name, expected.name)
        checked += 1
        clear_legal_locks_cache()
    print(f"runtime agreed on {checked} sampled orderings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
