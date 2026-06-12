# build_family_graph.py
"""Build the (hold,phase) family graph from a BLITZ boundary and report the loop.

Usage: py -3 build_family_graph.py [boundary] [theta] [max_fine_nodes] [max_rounds] [tail_samples] [max_states]
Writes graph.json and prints the closed recurrent set.
"""
from __future__ import annotations

import sys
import time

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.blitz.family_graph import (
    EdgeBudget, ExploreCaps, closed_set, explore, fine_node_from_board, graph_to_json,
)


def main(argv: list[str]) -> int:
    boundary = argv[0] if argv else "T,-,OSILZ,1"
    theta = float(argv[1]) if len(argv) > 1 else 1.0
    max_fine_nodes = int(argv[2]) if len(argv) > 2 else 40
    max_rounds = int(argv[3]) if len(argv) > 3 else 6
    tail_samples = int(argv[4]) if len(argv) > 4 else 80
    max_states = int(argv[5]) if len(argv) > 5 else 40_000

    current, hold, preview, bag_index = _parse_blitz_rust_boundary(boundary)
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    seed = fine_node_from_board(board)
    if seed is None:
        print(f"boundary {boundary!r} has no current piece", file=sys.stderr)
        return 1

    budget = EdgeBudget(top_k=3, unseen_length=12, tail_samples=tail_samples,
                        max_states=max_states, branch_limit=12, candidate_limit=64)
    caps = ExploreCaps(max_fine_nodes=max_fine_nodes, max_rounds=max_rounds)

    t0 = time.perf_counter()
    edges = explore(seed, budget=budget, caps=caps)
    with open("graph.json", "w", encoding="utf-8") as fh:
        fh.write(graph_to_json(edges))

    print(f"\nboundary={boundary} theta={theta} explored_coarse_nodes={len(edges)} "
          f"sec={time.perf_counter()-t0:.0f}")
    print("nodes and best-edge coverage:")
    for node in sorted(edges, key=lambda n: (str(n[0]), n[1])):
        best = max(edges[node], key=lambda e: e.coverage)
        landings = ", ".join(f"{b}:{c}" for b, c in best.landing)
        print(f"  {node}: best_cov={best.coverage:.3f} exact={best.exact} -> {landings}")

    loop = closed_set(edges, theta=theta)
    print(f"\nclosed recurrent set @ theta={theta}: "
          f"{sorted(loop, key=lambda n: (str(n[0]), n[1]))}")
    if loop:
        print(f"LOOP EXISTS: {len(loop)} nodes sustain infinite PC play at coverage >= {theta}")
    else:
        print("NO closed loop at this theta; try a lower theta or widen the horizon (height 8).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
