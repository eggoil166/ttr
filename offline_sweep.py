"""Offline theta sweep over the saved family graph: where does a closed loop exist?"""
import sys
from ttr.agent.blitz.family_graph import graph_from_json, closed_set

edges = graph_from_json(open("graph_run2.json").read())
nodes = sorted(edges, key=lambda n: (n[1], str(n[0])))
print(f"graph: {len(nodes)} coarse nodes, {sum(len(v) for v in edges.values())} edges")

# best coverage per node (max over its edges)
best = {n: max(e.coverage for e in edges[n]) for n in nodes}
print("\nweakest nodes (best-edge coverage):")
for n in sorted(nodes, key=lambda n: best[n])[:12]:
    print(f"   {n}: {best[n]:.3f}")

print("\ntheta sweep (greatest-fixpoint closed recurrent set):")
for theta in [1.0, 0.95, 0.90, 0.80, 0.70, 0.62, 0.60, 0.58, 0.55, 0.52, 0.51, 0.50, 0.45, 0.0]:
    S = closed_set(edges, theta=theta)
    members = sorted(S, key=lambda n: (n[1], str(n[0])))
    show = "" if len(S) > 14 else f"  {members}"
    print(f"  theta={theta:4.2f}: |S|={len(S):2d}{show}")

# Why does it collapse? Among the STRONG nodes (best-edge cov >= 0.9), does any
# node have an edge whose EVERY landing stays inside the strong set?
STRONG_T = 0.90
strong = {n for n in nodes if best[n] >= STRONG_T}
print(f"\nstrong nodes (best-edge cov >= {STRONG_T}): {len(strong)} of {len(nodes)}")
self_contained = 0
for n in strong:
    for e in edges[n]:
        if e.coverage + 1e-9 >= STRONG_T and all(t in strong for t, _ in e.landing):
            self_contained += 1
            break
print(f"strong nodes with a >= {STRONG_T} edge landing ENTIRELY within the strong set: {self_contained}")
print("(0 means: even the high-coverage nodes inevitably scatter into weak nodes -> no guaranteed loop)")
