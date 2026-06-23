"""Thermally-controlled A/B benchmark of two PC-solver binaries.

Runs the same solve cases on baseline vs optimized exes, interleaved case-by-case
and alternating order each round, so both share thermal conditions. Reports the
median wall time per binary and the speedup. Also asserts identical stdout.
"""
from __future__ import annotations

import hashlib
import statistics
import subprocess
import sys
import time
from pathlib import Path

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.blitz import coverage as cov
from ttr.agent.blitz.rust_core import _rust_core_dir

REL = _rust_core_dir() / "target" / "release"
BASE = REL / "blitz_pc_core_instr_base.exe"
OPT = REL / "blitz_pc_core_instr_opt2.exe"
MAX_STATES = 30_000
ROUNDS = 4


def solve_args(*, current, hold, preview, bag_index, mask, max_locks):
    return [
        "solve", "--current", current, "--hold", "-" if hold is None else hold,
        "--preview", preview, "--bag-index", str(bag_index), "--mask", str(mask),
        "--max-locks", str(max_locks), "--max-lines", "4", "--tail-limit", "1",
        "--candidate-limit", "64", "--max-states", str(MAX_STATES),
        "--signatures", "any", "--soft-drop", "0",
    ]


def build_cases():
    current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    o = next(x for x in cov.enumerate_openers(board, region_lines=4) if x.key == ("O", 0, 0, True))
    cases = []
    for tail in ["JISZ", "JSIZ", "JTSZ", "JIJL", "JZTS"]:
        c, h, p, bi, mask = cov.opener_post_state(board, o, tail, region_lines=4)
        cases.append(("post_" + tail, solve_args(current=c, hold=h, preview=p, bag_index=bi, mask=mask, max_locks=9)))
    cases.append(("empty_JTSZ", solve_args(current=current, hold=hold, preview=preview + "JTSZ", bag_index=bag_index, mask=0, max_locks=10)))
    return cases


def run(exe, args):
    t0 = time.perf_counter()
    r = subprocess.run([str(exe), *args], cwd=_rust_core_dir(), check=True, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    nodes = ""
    for line in r.stderr.splitlines():
        if "[bench]" in line and "nodes=" in line:
            nodes = line.split("nodes=")[1].split()[0]
    return hashlib.sha256(r.stdout.encode()).hexdigest()[:12], dt, nodes


def main():
    cases = build_cases()
    base_times = {n: [] for n, _ in cases}
    opt_times = {n: [] for n, _ in cases}
    shas = {}
    for rnd in range(ROUNDS):
        for name, args in cases:
            order = [("base", BASE, base_times), ("opt", OPT, opt_times)]
            if rnd % 2:
                order.reverse()
            for tag, exe, store in order:
                sha, dt, nodes = run(exe, args)
                store[name].append(dt)
                shas.setdefault(name, {})[tag] = sha
                shas[name][tag + "_nodes"] = nodes
        print(f"round {rnd+1}/{ROUNDS} done", file=sys.stderr, flush=True)

    print(f"{'case':16s} {'base_med':>9} {'opt_med':>9} {'speedup':>8}  sha_ok")
    tb = to = 0.0
    allok = True
    for name, _ in cases:
        b = statistics.median(base_times[name])
        o = statistics.median(opt_times[name])
        tb += b; to += o
        ok = shas[name]["base"] == shas[name]["opt"]
        nodes_ok = shas[name].get("base_nodes") == shas[name].get("opt_nodes")
        allok &= ok
        print(f"{name:16s} {b:9.2f} {o:9.2f} {b/o if o else 0:8.2f}  {ok} nodes={shas[name].get('opt_nodes')} nok={nodes_ok}")
    print(f"{'TOTAL(median)':16s} {tb:9.2f} {to:9.2f} {tb/to if to else 0:8.2f}  {allok}")
    print("OUTPUTS IDENTICAL" if allok else "OUTPUT MISMATCH!")


if __name__ == "__main__":
    main()
