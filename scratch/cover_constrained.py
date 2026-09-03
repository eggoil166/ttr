"""The coverage curve for the CONSTRAINED walk: how many shapes, and where it plateaus.

Part 10 answered this on an unconstrained frontier and overstated reach by
fourteen points. This reads the constrained reach sets and reports two things:

  * the greedy cover curve -- landings covered against shapes chosen, so the
    plateau is visible rather than inferred from one number;
  * how much each new shape is worth once conversion is folded in, since a
    shape that covers three more landings at 0.5 is worth less than one that
    covers two at 1.0.

Every reach count is a LOWER bound: the frontier is capped at the cleanest 400
states per level, so the real cover is at least this good.
"""
import collections
import json
import pathlib
import sys

MEASURED = {
    1083389575680: 1.000, 1083372929536: 0.920, 1035024073216: 0.880,
    1083372864256: 0.800, 1083389641216: 0.800, 33318517763: 0.800,
    1083388837904: 0.800, 1083389444608: 0.760, 1066192568416: 0.600,
    1083372961792: 0.480, 136431291392: 0.440,
}
# Shapes the screen has not measured yet. Assumed at the mean of what it has,
# and flagged: a curve drawn on an assumption is a plan, not a result.
ASSUMED = 0.78


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "scratch/constrained_reach.json"
    rows = json.loads(pathlib.Path(path).read_bytes().decode())
    print(f"{len(rows)} landings, "
          f"{sum(1 for r in rows if not r['shapes'])} reaching nothing")
    reach = collections.defaultdict(set)
    for index, row in enumerate(rows):
        for shape in row["shapes"]:
            reach[shape].add(index)
    print(f"{len(reach)} distinct shapes reachable at all")
    shared = sorted(reach.items(), key=lambda kv: -len(kv[1]))[:5]
    print("most widely reachable: "
          + ", ".join(f"{m} ({len(s)}/{len(rows)})" for m, s in shared))

    remaining = {i for i, row in enumerate(rows) if row["shapes"]}
    total = len(rows)
    chosen = []
    value = 0.0
    print("\ncoverage curve, greedy on (new landings x conversion):")
    while remaining:
        best, gain = None, 0.0
        for shape, seen in reach.items():
            rate = MEASURED.get(shape, ASSUMED)
            worth = len(seen & remaining) * rate
            if worth > gain:
                best, gain = shape, worth
        if best is None:
            break
        new = len(reach[best] & remaining)
        remaining -= reach[best]
        chosen.append(best)
        value += gain
        flag = "" if best in MEASURED else "  (conversion assumed)"
        print(f"  {len(chosen):2d} shapes: +{new:2d} landings, "
              f"covered {total - len(remaining):2d}/{total} = "
              f"{(total - len(remaining)) / total:.3f}, "
              f"expected {value / total:.3f} of landings{flag}")
        if len(chosen) >= 20:
            break
    print(f"\nplateau: {len(chosen)} shapes cover "
          f"{total - len(remaining)}/{total}")
    print(f"expected second PC: {value / total:.3f} of landings, "
          f"{value / total * 0.690618858654573:.3f} of games")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
