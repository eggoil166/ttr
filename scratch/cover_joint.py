"""The coverage curve, priced: measured reach x measured conversion.

Two inputs, both measured rather than assumed:

  * ``reach_out_*.json`` -- for each shape, the leftover keys stage A can
    actually build it from. Exact over the whole 1470-key space, at the bar
    ``sweep_stage_a`` emits at, so it already excludes routes dropped for a
    preview depth they cannot honour.
  * ``conv_out_*.json`` -- stage-B conversion, 25 bag-3 orderings at the
    sweep's own solver budget.

The runtime tries shapes in descending conversion and commits the first that
resolves, so a key reached by several shapes converts at the BEST of them, not
at the marginal one. The value of a set is therefore

    sum over landings of  max { conversion(s) : s reaches this landing's key }

and the greedy step adds whichever shape raises that sum most -- which is not
the same as covering the most new keys, and is the step where a 0.000 shape
that reaches widely correctly earns nothing.

Every stage-A route also fails for exactly one bag3[0] letter -- the one it
holds at its closing swap -- so a shape reached at depth 2 converts on only
six of seven bags. That factor is applied here rather than left implicit.

    py -3 scratch/cover_joint.py [landings-json] [emitted|built|emitted-depth2]
"""
from __future__ import annotations

import collections
import glob
import json
import pathlib
import sys

OPENER_PC_RATE = 0.690618858654573
# Applied only to the depth-2 reading. Every stage-A route ends on a swap, and
# at depth 2 the swap is unresolvable when bag3[0]
# shares a letter with the piece being swapped out: the swap then produces an
# identical placement, cached_legal_locks deduplicates it, and no lock comes
# back with used_hold set. Each route holds exactly one letter at that point,
# so exactly one of the seven equally likely bag3[0] values breaks it.
DEPTH2_SURVIVAL = 6 / 7


def load(pattern: str) -> dict:
    out = {}
    for path in glob.glob(pattern):
        out.update(json.loads(pathlib.Path(path).read_bytes().decode()))
    return out


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "scratch/landings_current.json"
    landings = json.loads(pathlib.Path(path).read_bytes().decode())
    weight = collections.Counter(row["key"] for row in landings)
    total = sum(weight.values())
    # Rows written before the matrix recorded both are a bare list, which is
    # the depth-2 emitted set; newer rows carry "built" as well. Reading the
    # older shape as emitted-only keeps the curve a LOWER bound rather than
    # silently mixing two definitions of reach.
    # reach_out_* was swept while stage A still declared depth 2, so its rows
    # are what a depth-2 library ships. built_out_* was swept after the fix and
    # its rows are what a depth-3 one ships; where both have a shape the later
    # one wins, which is why it is loaded second.
    field = sys.argv[2] if len(sys.argv) > 2 else "emitted"
    reach = {}
    for pattern in ("scratch/reach_out_*.json", "scratch/built_out_*.json"):
        if pattern.startswith("scratch/built") and field == "emitted-depth2":
            continue
        for key, value in load(pattern).items():
            if isinstance(value, dict):
                reach[int(key)] = set(value.get(field) or value["emitted"])
            else:
                reach[int(key)] = set(value)
    conversion = {int(k): v["rate"]
                  for k, v in load("scratch/conv_out_*.json").items()}
    shapes = sorted(set(reach) & set(conversion),
                    key=lambda m: -conversion[m])
    print(f"{total} landings, {len(weight)} distinct keys; "
          f"{len(shapes)} shapes with both reach and conversion measured\n")
    print(f"{'shape':>15} {'conv':>6} {'keys':>6} {'landings':>9} {'value':>7}")
    for mask in shapes:
        hit = sum(w for k, w in weight.items() if k in reach[mask])
        print(f"{mask:>15} {conversion[mask]:6.3f} {len(reach[mask]):6d} "
              f"{hit / total:9.3f} {hit / total * conversion[mask]:7.3f}")

    best: dict[str, float] = collections.defaultdict(float)
    chosen: list[int] = []
    print("\ncurve, greedy on the gain in expected second PCs:")
    print(f"{'n':>3} {'shape':>15} {'conv':>6} {'covered':>8} {'expected':>9} "
          f"{'of games':>9}")
    while len(chosen) < 16:
        pick, gain = None, 0.0
        for mask in shapes:
            if mask in chosen:
                continue
            worth = sum(w * max(0.0, conversion[mask] - best[k])
                        for k, w in weight.items() if k in reach[mask])
            if worth > gain:
                pick, gain = mask, worth
        if pick is None:
            break
        for key in reach[pick]:
            if conversion[pick] > best[key]:
                best[key] = conversion[pick]
        chosen.append(pick)
        covered = sum(w for k, w in weight.items() if best[k] > 0) / total
        expected = sum(w * best[k] for k, w in weight.items()) / total
        survival = DEPTH2_SURVIVAL if field == "emitted-depth2" else 1.0
        print(f"{len(chosen):3d} {pick:>15} {conversion[pick]:6.3f} "
              f"{covered:8.3f} {expected:9.3f} "
              f"{expected * survival * OPENER_PC_RATE:9.3f}")
    print(f"\nemission order (descending conversion): "
          f"{sorted(chosen, key=lambda m: -conversion[m])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
