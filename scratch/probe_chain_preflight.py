"""Build one chain by hand and drive it through the runtime, end to end.

The generator's sweep is hours; this is the same three stages built for a single
real opener landing, so the plumbing -- stage-1 commit at bag phase 5, stage-2
commit at the half, stage-2 commit again at the whole residue, all selected by
mask and preview prefix -- is proved before the sweep is trusted.

    py -3 scratch/probe_chain_preflight.py [tries]
"""
import collections
import itertools
import random
import sys

from build_chain_routes import (
    _COMPLETION_HOLDS,
    _COMPLETION_PREVIEW_DEPTH,
    _STAGE_LOCKS,
    boundary_phases,
    build_stage_route,
    cells_to_mask,
    multiset_tilings,
    parts,
    region_cells,
)
from ttr.agent.blitz.patterns import (
    MIRRORED_PCO_HOLD_I,
    STANDARD_PCO_HOLD_I,
    PcRoute,
    PcRouteObservation,
    PcTransitionLibrary,
    _route_observation,
    load_pc_routes_json,
    route_board_mask,
)
from ttr.agent.blitz.recovery import (
    RecoveryConfig,
    _CommitmentState,
    _default_pc_hook,
)
from ttr.agent.blitz.route_exec import board_is_empty, replay_route
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import Board

PIECES = "IJLOSTZ"
SETUP_PATH = "data/blitz/pco_setup_routes.json"
COMPLETION_PATH = "data/blitz/pco_completion_routes.json"


def opener_landing(rng, setups, completions):
    """Replay the committed opener to its post-PC empty board."""
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    while True:
        setup = rng.choice(setups)
        bag1 = setup.name.rsplit("-", 1)[-1]
        rest = "".join(rng.choice(orders) for _ in range(4))
        start = Board(list(bag1 + rest))
        residue = replay_route(start, setup)
        if residue is None:
            continue
        for completion in completions.routes_for_board(residue):
            landed = replay_route(residue, completion)
            if landed is not None and board_is_empty(landed):
                return bag1 + rest, landed


def main():
    tries = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rng = random.Random(20260829)
    setups = load_pc_routes_json(SETUP_PATH)
    opener_completions = load_pc_routes_json(COMPLETION_PATH)
    completion_lib = PcTransitionLibrary(opener_completions)
    by_key = {}
    for route in opener_completions:
        observation = route.start_observation
        by_key[(
            route.start_mask, observation.hold, observation.current,
            observation.preview[:_COMPLETION_PREVIEW_DEPTH],
        )] = route

    shapes = {
        "standard": region_cells(STANDARD_PCO_HOLD_I),
        "mirrored": region_cells(MIRRORED_PCO_HOLD_I),
    }
    misses = collections.Counter()
    for attempt in range(tries):
        queue, landing = opener_landing(rng, setups, completion_lib)
        observation = _route_observation(landing)
        print(f"[{attempt + 1}] landing hold={observation.hold} "
              f"current={observation.current} "
              f"preview={''.join(observation.preview)} "
              f"phase={observation.next_queue_bag_index}", flush=True)
        for shape, residue in shapes.items():
            for half in parts(residue):
                built = build_stage_route(
                    landing, half, multiset_tilings(half, _STAGE_LOCKS),
                    filled=frozenset(), name=f"chain-bridge-{shape}5-x-"
                                             f"{cells_to_mask(half)}",
                )
                if built is None:
                    misses["bridge"] += 1
                    continue
                bridge, left = built
                misses["bridge_ok"] += 1
                bridge = PcRoute(f"{bridge.name}-{left}", bridge.targets,
                                 bridge.start_observation, bridge.start_mask,
                                 bridge.preview_depth)
                boundary = replay_route(landing, bridge)
                rest = residue - half
                built = build_stage_route(
                    boundary, rest, multiset_tilings(rest, _STAGE_LOCKS),
                    filled=half,
                    name=f"chain-setup-{shape}1-{cells_to_mask(half)}-x",
                    require_hold=_COMPLETION_HOLDS,
                )
                if built is None:
                    misses["setup"] += 1
                    continue
                setup, held = built
                misses["setup_ok"] += 1
                staged = replay_route(boundary, setup)
                stage2 = _route_observation(staged)
                key = (route_board_mask(staged), held, stage2.current,
                       stage2.preview[:_COMPLETION_PREVIEW_DEPTH])
                source = by_key.get(key)
                if source is None:
                    misses["completion"] += 1
                    continue
                misses["completion_ok"] += 1
                completion = PcRoute(
                    f"chain-completion-4-{key[0]}-{held}",
                    source.targets,
                    PcRouteObservation(stage2.current, held, stage2.preview, 4),
                    key[0], _COMPLETION_PREVIEW_DEPTH,
                )
                config = RecoveryConfig(
                    pc_max_locks=1, pc_max_lines=1, pc_tail_limit=1,
                    pc_candidate_limit=1, pc_max_states=1,
                    opener_route_library=PcTransitionLibrary(
                        tuple(setups) + (bridge,)
                    ),
                    completion_route_library=PcTransitionLibrary(
                        tuple(opener_completions) + (setup, completion)
                    ),
                )
                state = _CommitmentState()
                board = Board(list(queue))
                clears, sources = [], []
                for _ in range(20):
                    decision = _default_pc_hook(board, config, state)
                    if decision is None:
                        break
                    sources.append(decision.source)
                    board = decision.lock.board
                    if board.lock_metadata and board.lock_metadata[-1].all_clear:
                        clears.append(len(board.lock_history))
                print(f"    {shape} half={cells_to_mask(half)} left={left} "
                      f"held={held}: clears at {clears}, "
                      f"{len(sources)} decisions, "
                      f"funnel={ {k: v for k, v in state.funnel.items() if v} }",
                      flush=True)
                if len(clears) >= 2:
                    print("    SECOND PC COMPLETED THROUGH THE RUNTIME")
                    return 0
        clear_legal_locks_cache()
        print(f"    running: {dict(sorted(misses.items()))}", flush=True)
    print(f"no chain built in the landings tried: {dict(sorted(misses.items()))}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
