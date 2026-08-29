"""Did adding the block leave the six existing families alone, and what moved?

Four checks, in the order they were asked for:

  1. the anchor, old beside new -- it must rise;
  2. the six existing families, 0 dropped / 0 changed / 0 added;
  3. the value order and what is now at stake on a contested ordering;
  4. that the T preference survived the sweep.

Setup routes and completion routes are checked differently on purpose. Stage 1
is untouched by the T preference, so its routes must be byte-identical.
Stage 2 is exactly what the preference changes, so its COVERAGE must be
identical -- the same orderings solving -- while individual targets may differ,
and a route whose targets moved should now leave a T more often.

    py -3 scratch/verify_block_sweep.py
"""
import hashlib
import json
import pathlib
from collections import Counter

from build_opener_routes import completion_leftover
from ttr.agent.blitz.patterns import load_pc_routes_json, pc_route_to_data

SETUP = "data/blitz/pco_setup_routes.json"
COMPLETION = "data/blitz/pco_completion_routes.json"
COVERAGE = "data/blitz/pco_route_coverage.json"
OLD_ANCHOR = 0.6199461451247166
NEW_FAMILIES = {"block", "blockMirror"}


def digest(route) -> str:
    return hashlib.md5(
        json.dumps(pc_route_to_data(route), sort_keys=True).encode()
    ).hexdigest()


def family(route) -> str:
    return route.name.split("-")[2]


def main():
    before = json.loads(
        pathlib.Path("scratch/library_before.json").read_bytes().decode()
    )
    coverage = json.loads(pathlib.Path(COVERAGE).read_bytes().decode())
    combos = [tuple(pair) for pair in coverage["combinations"]]

    print("=== 1. the anchor ===")
    new = coverage["opener_pc_rate"]
    print(f"  old {OLD_ANCHOR!r}")
    print(f"  new {new!r}")
    print(f"  {'ROSE' if new > OLD_ANCHOR else 'FELL -- STOP'} by "
          f"{(new - OLD_ANCHOR) * 100:+.4f} points")
    print(f"  stage 1 combined: "
          f"{coverage['stage1']['combined']['orderings_keyable']}/5040 = "
          f"{coverage['stage1']['combined']['keyable_rate']:.6f} "
          f"(was 4292/5040 = 0.851587)")
    attributed = {
        name: coverage["stage1"][name]["orderings_attributed"]
        for name, _held in combos
    }
    print(f"  attributed: {attributed}")

    print("\n=== 2. the six existing families ===")
    for label, path in (("setup", SETUP), ("completion", COMPLETION)):
        routes = load_pc_routes_json(path)
        now = {r.name: digest(r) for r in routes if family(r) not in NEW_FAMILIES}
        was = before[label]
        dropped = set(was) - set(now)
        added = set(now) - set(was)
        changed = {n for n in set(was) & set(now) if was[n] != now[n]}
        print(f"  {label}: {len(was)} before, {len(now)} after (excluding the "
              f"new families)")
        print(f"    dropped {len(dropped)}  added {len(added)}  "
              f"changed {len(changed)}")
        if label == "setup" and (dropped or added or changed):
            print("    ^ stage 1 is untouched by the preference; any of these "
                  "is a defect")
        if label == "completion" and changed:
            print("    ^ expected: the T preference chooses a different plan "
                  "where one leaves a T")
        new_routes = [r for r in routes if family(r) in NEW_FAMILIES]
        print(f"    new families contribute {len(new_routes)} routes")

    print("\n=== 3. value order and the stake ===")
    rate = {name: coverage["stage2"][name]["orderings_rate"] for name, _h in combos}
    print(f"  stage-2 rates in emission order: "
          f"{[(n, round(rate[n], 4)) for n, _h in combos]}")
    ordered = [rate[n] for n, _h in combos]
    print(f"  descending: {ordered == sorted(ordered, reverse=True)}")
    covered = {}
    for route in load_pc_routes_json(SETUP):
        covered.setdefault(route.name.rsplit("-", 1)[-1], []).append(family(route))
    order = [n for n, _h in combos]
    contested = []
    for bag, names in covered.items():
        ranked = sorted(names, key=order.index)
        if len(ranked) > 1:
            contested.append(rate[ranked[0]] - rate[ranked[1]])
    print(f"  contested orderings: {len(contested)} (was 1904)")
    if contested:
        stake = Counter(round(value, 4) for value in contested)
        print(f"  stake per contested ordering, points: "
              f"{ {round(k * 100, 2): v for k, v in sorted(stake.items(), reverse=True)} }")
        print(f"  mean stake {sum(contested) / len(contested) * 100:.2f} points")

    print("\n=== 4. did the T preference survive ===")
    holds = Counter()
    for route in load_pc_routes_json(COMPLETION):
        observation = route.start_observation
        piece = completion_leftover(
            observation.hold,
            observation.current + "".join(observation.preview[:3]),
            route.targets,
        )
        if piece:
            holds[piece] += 1
    total = sum(holds.values())
    print(f"  landing hold implied by the library ({total} routes):")
    for piece, count in holds.most_common():
        print(f"    {piece}: {count}/{total} = {count / total:.4f}")
    print(f"  T was 744/20184 = 0.0369 before the sweep")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
