"""Localize the 6-row vs 4-row solve blowup: tree size vs per-node cost.

For several concrete queues from the OSILZ boundary, solve a 4-row PC
(max_lines=4, max_locks=10) and a 6-row PC (max_lines=6, max_locks=15) from the
same empty board, and compare wall time and node counts (plan.states). If the
node ratio ~ the time ratio, the blowup is search-tree size (need better
ordering/pruning). If time ratio >> node ratio, it's per-node cost (placement
gen / clear over a taller region).
"""
from __future__ import annotations

import random
import time

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.blitz.rust_core import solve_rust_pc_boundary

BAG = "IJLOSTZ"


def sample_tail(rng, missing, *, bags):
    out = [missing]
    for _ in range(bags):
        b = list(BAG); rng.shuffle(b); out.append("".join(b))
    return "".join(out)


# Force a TRUE N-line search: only signatures summing to N, so the cheap
# 4-line goal can't shortcut the 6-line measurement.
SIG4 = "4,2+2,1+3,3+1,1+1+2,2+1+1,1+2+1,2+2"
SIG6 = "6,2+4,4+2,3+3,2+2+2,1+5,5+1,1+1+4,4+1+1,2+1+1+2,2+2+1+1,1+2+3,3+2+1,1+1+2+2"


def run(current, hold, preview, bag_index, *, max_lines, max_locks, signatures):
    t0 = time.perf_counter()
    r = solve_rust_pc_boundary(
        current=current, hold="-" if hold is None else hold, preview=preview,
        bag_index=bag_index, initial_mask=0, max_locks=max_locks, max_lines=max_lines,
        tail_limit=1, candidate_limit=64, max_states=300_000, signatures=signatures,
    )
    dt = time.perf_counter() - t0
    if r.plans:
        p = max(r.plans, key=lambda q: q.states)  # heaviest context
        found = True
        states = sum(q.states for q in r.plans)
        exhausted = any(q.exhausted for q in r.plans)
        sig = r.plans[0].signature
    else:
        found, states, exhausted, sig = False, 0, False, "-"
    return dt, found, states, exhausted, sig


def main():
    rng = random.Random(99)
    current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
    # Long concrete preview so both heights have enough queue (15 locks for 6-row).
    print(f"{'q':>2} {'4row_s':>8} {'4row_nodes':>11} {'4found':>6}   "
          f"{'6row_s':>8} {'6row_nodes':>11} {'6found':>6}   {'t_x':>5} {'n_x':>5}")
    tot4 = tot6 = n4 = n6 = 0.0
    for q in range(1, 7):
        tail = sample_tail(rng, "J", bags=10)
        full_preview = preview + tail  # ~70 pieces ahead
        d4, f4, s4, e4, sig4 = run(current, hold, full_preview, bag_index, max_lines=4, max_locks=10, signatures=SIG4)
        d6, f6, s6, e6, sig6 = run(current, hold, full_preview, bag_index, max_lines=6, max_locks=15, signatures=SIG6)
        tot4 += d4; tot6 += d6; n4 += s4; n6 += s6
        tx = d6 / d4 if d4 else 0
        nx = s6 / s4 if s4 else 0
        print(f"{q:>2} {d4:8.2f} {s4:11d} {str(f4):>6}   "
              f"{d6:8.2f} {s6:11d} {str(f6):>6}   {tx:5.1f} {nx:5.1f}"
              f"  e4={int(e4)} e6={int(e6)}")
    print(f"\nTOTAL time: 4row={tot4:.2f}s 6row={tot6:.2f}s  time_x={tot6/tot4 if tot4 else 0:.1f}")
    print(f"TOTAL nodes: 4row={int(n4)} 6row={int(n6)}  node_x={n6/n4 if n4 else 0:.1f}")
    print("\nIf time_x ~ node_x -> tree-size explosion (fix: ordering/pruning).")
    print("If time_x >> node_x -> per-node cost (fix: placement gen / clear for tall region).")


if __name__ == "__main__":
    main()
