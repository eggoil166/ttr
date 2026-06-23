"""Cheap structural 'A': is the guaranteed-loop collapse avoidable by opener choice?

For each bag phase, show which holds give strong vs weak nodes, and which holds
are actually REACHABLE as landings into that phase. If every phase has strong
holds AND they are reachable, more openers (steering to them) might close a loop.
If some phase's reachable holds are all weak, no opener choice can save it.
"""
from collections import defaultdict
from ttr.agent.blitz.family_graph import graph_from_json

edges = graph_from_json(open("graph_run2.json").read())
nodes = list(edges)
best = {n: max(e.coverage for e in edges[n]) for n in nodes}
STRONG = 0.90

# reachable landing holds per phase (union over all edges)
reach = defaultdict(set)
for n in nodes:
    for e in edges[n]:
        for (h, p), _c in e.landing:
            reach[p].add(h)

print(f"{'phase':5} {'strong holds (cov>=.9)':28} {'weak holds (<.9)':28} reachable-as-landing")
for p in range(7):
    sk = lambda h: (h is None, h or "")
    strong = [str(h) for h in sorted((h for (h, q) in nodes if q == p and best[(h, q)] >= STRONG), key=sk)]
    weak = [f"{h}:{best[(h,q)]:.2f}" for (h, q) in sorted(((h, q) for (h, q) in nodes if q == p and best[(h, q)] < STRONG), key=lambda x: sk(x[0]))]
    reachable = sorted((x for x in reach[p] if x is not None))
    strong_reachable = [h for h in reachable if best.get((h, p), 0) >= STRONG]
    print(f"  {p}   {','.join(strong) or '-':26}  {','.join(weak) or '-':26}  "
          f"reach={','.join(reachable)}  strong&reach={','.join(strong_reachable)}")

# Per node: best opener's fraction of landing mass that stays in STRONG nodes.
print("\nfor each node, best opener's landing-mass fraction into strong nodes:")
import statistics
fracs = []
for n in nodes:
    bestfrac = 0.0
    for e in edges[n]:
        tot = sum(c for _, c in e.landing)
        if tot == 0:
            continue
        strong_mass = sum(c for (h, p), c in e.landing if best.get((h, p), 0) >= STRONG)
        bestfrac = max(bestfrac, strong_mass / tot)
    fracs.append((bestfrac, n))
fracs.sort(key=lambda x: x[0])
print(f"  median best-strong-mass-fraction across nodes: {statistics.median(f for f,_ in fracs):.2f}")
print(f"  nodes whose BEST opener still lands >50% into weak nodes: "
      f"{sum(1 for f,_ in fracs if f < 0.5)}/{len(fracs)}")
print("  worst 8 (node: best fraction of landing mass reaching a strong node):")
for f, n in fracs[:8]:
    print(f"     {n}: {f:.2f}")
