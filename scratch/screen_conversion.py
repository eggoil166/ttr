"""Measure stage-B conversion for a shortlist of shapes, then re-pick the set.

Tiling count is a screen and not a ranking: it separated 51 from 200+, but both
200+ shapes then measured 0.775 and 0.950. So it shortlists and this measures.

The cover is then a JOINT optimisation -- greedy on (landings newly covered) x
(measured conversion) -- because the two axes disagree by 40 points. The most
reachable shape converts 0.550; a less reachable one converts 0.950. Picking on
reachability alone is what the first cover did, and it would have spent 84 hours
buying 0.55.

    py -3 scratch/screen_conversion.py [samples] [shortlist]
"""
import collections
import itertools
import json
import pathlib
import random
import statistics
import sys
import time

from screen_stage_b_shapes import covered, render, tilings, _FULL_MASK
from ttr.agent.blitz.patterns import _route_observation
from ttr.agent.blitz.route_exec import board_is_empty
from ttr.agent.blitz.rust_core import _replay_rust_locks, solve_rust_pc_boundary
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.cli import _board_from_blitz_rust_boundary

PIECES = "IJLOSTZ"
REGION = 4
BOUNDARY_PHASE = 2
CACHE = pathlib.Path("scratch/conversion_by_shape.json")


def conversion(mask: int, orders, samples: int):
    """Stage-B conversion for one residue, at the cheap budget.

    Returns the rate and the MEDIAN solve time. Never the mean: this machine
    suspends between sessions and a single suspended solve moved one mean from
    10.0s to 131.4s. An 81-minute solve is a suspend, and it is invisible
    unless the max is inspected.
    """
    solved = 0
    times = []
    for bag3 in orders[:samples]:
        board = _board_from_blitz_rust_boundary(
            bag3[1], bag3[0], bag3[2:] + PIECES, BOUNDARY_PHASE,
            initial_mask=mask, mask_lines=REGION,
        )
        clock = time.time()
        result = solve_rust_pc_boundary(
            current=bag3[1], hold=bag3[0], preview=bag3[2:],
            bag_index=_route_observation(board).next_queue_bag_index,
            initial_mask=mask, max_locks=6, max_lines=REGION,
            candidate_limit=12, max_states=12_000,
            signatures="any", include_soft_drop=True, use_cargo=False,
        )
        times.append(time.time() - clock)
        for plan in result.plans:
            bridged = _replay_rust_locks(
                board, plan.locks, allow_hold=True,
                handling=DEFAULT_HANDLING, include_soft_drop=True,
            )
            if bridged is not None and board_is_empty(bridged[0]):
                solved += 1
                break
        clear_legal_locks_cache()
    return solved, len(times), statistics.median(times), max(times)


def main():
    samples = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    shortlist = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    rows = json.loads(
        pathlib.Path("scratch/foursix_masks.json").read_bytes().decode()
    )
    reach = collections.defaultdict(set)
    for index, row in enumerate(rows):
        for mask in row["masks"]:
            reach[mask].add(index)
    candidates = [
        (tilings(_FULL_MASK & ~mask), len(seen), mask)
        for mask, seen in reach.items()
        if bin(mask).count("1") == 16 and not covered(mask)
    ]
    candidates.sort(reverse=True)
    picked = [c[2] for c in candidates[:shortlist]]
    # Keep the cover's own pick in the shortlist even if the screen ranks it
    # low: it is the shape the 0.550 baseline came from and the comparison is
    # the point.
    for _t, _h, mask in sorted(candidates, key=lambda c: (-c[1], -c[0]))[:3]:
        if mask not in picked:
            picked.append(mask)

    measured = {}
    if CACHE.exists():
        measured = {int(k): v for k, v in
                    json.loads(CACHE.read_bytes().decode()).items()}
    rng = random.Random(20260904)
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    rng.shuffle(orders)
    for mask in picked:
        if str(mask) in {str(k) for k in measured}:
            continue
        solved, n, median, worst = conversion(mask, orders, samples)
        measured[mask] = {
            "solved": solved, "tested": n, "rate": solved / n,
            "median_s": round(median, 1), "max_s": round(worst, 1),
            "reach": len(reach[mask]),
        }
        CACHE.write_bytes(
            json.dumps({str(k): v for k, v in measured.items()}).encode()
            + bytes([10])
        )
        print(f"mask {mask}: {solved}/{n} = {solved / n:.3f}, "
              f"median {median:.1f}s, max {worst:.1f}s, "
              f"reach {len(reach[mask])}/{len(rows)}", flush=True)

    print("\njoint cover, greedy on (new landings x measured conversion):")
    remaining = {i for i, row in enumerate(rows) if row["masks"]}
    chosen = []
    while remaining:
        best = max(
            measured,
            key=lambda m: len(reach[m] & remaining) * measured[m]["rate"],
        )
        gain = len(reach[best] & remaining)
        if not gain:
            break
        chosen.append(best)
        remaining -= reach[best]
        print(f"  +{best}: {gain} landings at {measured[best]['rate']:.3f}, "
              f"{len(remaining)} left")
    served = len(rows) - len(remaining)
    weighted = sum(
        len(reach[m] & set(range(len(rows)))) * measured[m]["rate"]
        for m in chosen
    )
    print(f"  {len(chosen)} shapes cover {served}/{len(rows)} landings")
    if chosen:
        print(f"  mean conversion of the chosen set: "
              f"{sum(measured[m]['rate'] for m in chosen) / len(chosen):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
