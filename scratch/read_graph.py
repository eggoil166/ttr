"""Summarise graph_run2.json: nodes, landings, closed set at several thetas."""
import json
import sys
from collections import Counter

from ttr.agent.blitz.family_graph import closed_set, graph_from_json

path = sys.argv[1] if len(sys.argv) > 1 else "graph_run2.json"
edges = graph_from_json(open(path).read())

print(f"{path}: {len(edges)} coarse source nodes, "
      f"{sum(len(v) for v in edges.values())} edges")
print()
landing_phases = Counter()
for node, node_edges in sorted(edges.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
    best = max(e.coverage for e in node_edges)
    targets = sorted({t for e in node_edges for t, _c in e.landing})
    for t in targets:
        landing_phases[(node[1], t[1])] += 1
    print(
        f"node hold={node[0]!s:>4} phase={node[1]} "
        f"edges={len(node_edges)} best_coverage={best:.2f} "
        f"landing_phases={sorted({t[1] for t in targets})}"
    )
print()
print("source_phase -> landing_phase transitions seen:",
      sorted(landing_phases.items()))
print()
for theta in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0):
    survivors = closed_set(edges, theta=theta)
    print(f"theta={theta:.2f} closed set: {len(survivors)} nodes "
          f"{sorted(survivors, key=lambda n: (str(n[0]), n[1]))}")
