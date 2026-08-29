"""Three library commits at one landing: does the runtime hand off twice?

The opener already proves stage 1 -> stage 2. The chain needs stage 2 to fire
AGAIN, at the second boundary, on a board the first stage-2 route left. Nothing
before the mask key could express that -- require_all_clear rejected any route
that did not empty the board by itself -- so it is worth proving directly
rather than waiting for a rare real landing to exercise it.

Searches synthetic landings, which is the same board the opener leaves as far
as the libraries are concerned: bag phase 5, empty, a piece in hold.

    py -3 scratch/probe_chain_plumbing.py
"""
import itertools
import sys

from build_chain_routes import (
    _COMPLETION_PREVIEW_DEPTH,
    _HOLD_PREFERENCE,
    _STAGE_LOCKS,
    _stage_board,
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
from ttr.agent.blitz.recovery import RecoveryConfig, _CommitmentState, _default_pc_hook
from ttr.agent.blitz.route_exec import board_is_empty, replay_route
from ttr.agent.input_planner import clear_legal_locks_cache

PIECES = "IJLOSTZ"
LANDING = 5


def main():
    boundary_one, boundary_two = boundary_phases(LANDING)
    by_key = {}
    for route in load_pc_routes_json("data/blitz/pco_completion_routes.json"):
        observation = route.start_observation
        by_key[(
            route.start_mask, observation.hold, observation.current,
            observation.preview[:_COMPLETION_PREVIEW_DEPTH],
        )] = route
    shapes = {
        "standard": region_cells(STANDARD_PCO_HOLD_I),
        "mirrored": region_cells(MIRRORED_PCO_HOLD_I),
    }
    tried = 0
    for hold, tail in ((h, t) for h in PIECES
                       for t in itertools.permutations(PIECES, 3)):
        for shape, residue in shapes.items():
            for half in parts(residue):
                bag3 = "".join(p for p in PIECES if p not in tail) + "".join(tail)
                landing = _stage_board(
                    tail[0], hold, "".join(tail[1:]) + bag3, LANDING, 0
                )
                built = build_stage_route(
                    landing, half, multiset_tilings(half, _STAGE_LOCKS),
                    filled=frozenset(), name="chain-bridge",
                )
                tried += 1
                if built is None:
                    continue
                bridge, _left = built
                boundary = replay_route(landing, bridge)
                rest = residue - half
                built = build_stage_route(
                    boundary, rest, multiset_tilings(rest, _STAGE_LOCKS),
                    filled=half, name="chain-setup",
                    require_hold=_HOLD_PREFERENCE,
                )
                if built is None:
                    continue
                setup, held = built
                staged = replay_route(boundary, setup)
                stage2 = _route_observation(staged)
                source = by_key.get((
                    route_board_mask(staged), held, stage2.current,
                    stage2.preview[:_COMPLETION_PREVIEW_DEPTH],
                ))
                if source is None:
                    continue
                completion = PcRoute(
                    "chain-completion", source.targets,
                    PcRouteObservation(stage2.current, held, stage2.preview,
                                       boundary_two),
                    route_board_mask(staged), _COMPLETION_PREVIEW_DEPTH,
                )
                config = RecoveryConfig(
                    pc_max_locks=1, pc_max_lines=1, pc_tail_limit=1,
                    pc_candidate_limit=1, pc_max_states=1,
                    opener_route_library=PcTransitionLibrary((bridge,)),
                    completion_route_library=PcTransitionLibrary(
                        (setup, completion)
                    ),
                )
                state = _CommitmentState()
                board = landing
                sources = []
                for _ in range(10):
                    decision = _default_pc_hook(board, config, state)
                    if decision is None:
                        break
                    sources.append(decision.source)
                    board = decision.lock.board
                print(f"landing hold={hold} tail={''.join(tail)} {shape} "
                      f"half={cells_to_mask(half)} held={held}")
                print(f"  {len(sources)} decisions {sorted(set(sources))} "
                      f"empty={board_is_empty(board)}")
                print(f"  funnel: "
                      f"{ {k: v for k, v in state.funnel.items() if v} }")
                print(f"  tried {tried} (bridge, half) pairs to get here")
                return 0 if board_is_empty(board) else 1
        if tried % 200 == 0:
            clear_legal_locks_cache()
            print(f"  {tried} pairs tried", flush=True)
    print("no chain found")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
