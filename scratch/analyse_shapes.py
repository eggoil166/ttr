"""How many sixteen-cell shapes would a per-leftover library need?

Reads the reachable-residue sets probe_four_six_cost collects and asks the
question that decides the cost: do different leftover classes reach the same
shapes, or does each need its own? A greedy cover answers it directly.

Every count here is a LOWER bound on reachability -- the probe caps its frontier
at the flattest 300 states per level -- and therefore an OPTIMISTIC bound on
sharing, since the flattest shapes are the ones most likely to be common. If
sharing looks poor on this data it is worse in reality.
"""
import collections
import json
import pathlib
import sys


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "scratch/foursix_masks.json"
    rows = json.loads(pathlib.Path(path).read_bytes().decode())
    print(f"{len(rows)} landings")
    sizes = [len(r["masks"]) for r in rows]
    print(f"  reachable 16-cell residues per landing: "
          f"min {min(sizes)}, median {sorted(sizes)[len(sizes) // 2]}, "
          f"max {max(sizes)}")
    universe = set().union(*(set(r["masks"]) for r in rows))
    print(f"  distinct residues across all landings: {len(universe)}")

    reach = collections.defaultdict(set)
    for index, row in enumerate(rows):
        for mask in row["masks"]:
            reach[mask].add(index)
    ranked = sorted(reach.items(), key=lambda kv: -len(kv[1]))
    print(f"  best single shape is reachable from "
          f"{len(ranked[0][1])}/{len(rows)} landings")

    # Re-ranked every round. Sorting once by TOTAL coverage and walking the
    # list is not a greedy cover: the second entry can have zero marginal gain
    # against what the first already took, and the walk then stops with most of
    # the set uncovered.
    remaining = {index for index, row in enumerate(rows) if row["masks"]}
    unreachable = len(rows) - len(remaining)
    chosen = 0
    while remaining:
        mask, gain = max(
            ((m, len(s & remaining)) for m, s in reach.items()),
            key=lambda item: item[1],
        )
        if not gain:
            break
        chosen += 1
        remaining -= reach[mask]
        if chosen <= 8 or not remaining:
            print(f"    +shape {mask}: {gain} more, {len(remaining)} left")
    served = len(rows) - unreachable - len(remaining)
    print(f"  {chosen} shapes reach {served}/{len(rows)} landings "
          f"({unreachable} reached no supported residue at all)")

    by_leftover = collections.defaultdict(set)
    for row in rows:
        by_leftover["".join(sorted(row["leftovers"]))].update(row["masks"])
    print(f"  distinct leftover multisets seen: {len(by_leftover)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
