"""Regression + benchmark harness for the Rust PC solver.

Builds a fixed corpus of representative `solve` invocations (heavy no-PC cases
that exhaust the search, plus PC-found and from-empty cases), runs the release
binary on each, and records stdout (for correctness regression) and wall time.

  py -3 bench_solver.py save   # capture baseline -> bench_corpus.json
  py -3 bench_solver.py check  # re-run, assert identical stdout, report speedup
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.blitz import coverage as cov
from ttr.agent.blitz.rust_core import _rust_core_dir, _rust_pc_command

CORPUS = Path("bench_corpus.json")
BOUNDARY = "T,-,OSILZ,1"
# tails: 3 genuine no-PC-after-opener (heaviest), plus easy PC-able ones.
HARD = ["JISZ", "JSIZ", "JTSZ"]
EASY = ["JIJL", "JIJO", "JSZL", "JZTS"]


def solve_args(*, current, hold, preview, bag_index, mask, max_locks, max_states):
    return [
        "solve",
        "--current", current,
        "--hold", "-" if hold is None else hold,
        "--preview", preview,
        "--bag-index", str(bag_index),
        "--mask", str(mask),
        "--max-locks", str(max_locks),
        "--max-lines", "4",
        "--tail-limit", "1",
        "--candidate-limit", "64",
        "--max-states", str(max_states),
        "--signatures", "any",
        "--soft-drop", "0",
    ]


def build_corpus_cases():
    current, hold, preview, bag_index = _parse_blitz_rust_boundary(BOUNDARY)
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    openers = cov.enumerate_openers(board, region_lines=4)
    o_col0 = next(o for o in openers if o.key == ("O", 0, 0, True))
    cases = []
    # Heavy: post-opener no-PC tails at high budget (these exhaust the search).
    for tail in HARD:
        st = cov.opener_post_state(board, o_col0, tail, region_lines=4)
        c, h, p, bi, mask = st
        cases.append(("hard_postopener_" + tail, solve_args(
            current=c, hold=h, preview=p, bag_index=bi, mask=mask,
            max_locks=9, max_states=120_000)))
    # Medium: post-opener PC-able tails.
    for tail in EASY:
        st = cov.opener_post_state(board, o_col0, tail, region_lines=4)
        c, h, p, bi, mask = st
        cases.append(("easy_postopener_" + tail, solve_args(
            current=c, hold=h, preview=p, bag_index=bi, mask=mask,
            max_locks=9, max_states=120_000)))
    # From-empty full concrete queue (10-piece PC search).
    for tail in ["JIJL", "JTSZ"]:
        cases.append(("fromempty_" + tail, solve_args(
            current=current, hold=hold, preview=preview + tail, bag_index=bag_index,
            mask=0, max_locks=10, max_states=120_000)))
    return cases


def run_case(args):
    command = _rust_pc_command(use_cargo=False) + args
    t0 = time.perf_counter()
    completed = subprocess.run(
        command, cwd=_rust_core_dir(), check=True, capture_output=True, text=True
    )
    dt = time.perf_counter() - t0
    sha = hashlib.sha256(completed.stdout.encode()).hexdigest()[:16]
    return sha, dt


def main(argv):
    mode = argv[0] if argv else "check"
    cases = build_corpus_cases()
    results = {}
    total = 0.0
    for name, args in cases:
        sha, dt = run_case(args)
        results[name] = {"sha": sha, "wall": dt, "args": args}
        total += dt
        print(f"  {name:28s} sha={sha} wall={dt:7.2f}s")
    print(f"total wall={total:.2f}s")

    if mode == "save":
        CORPUS.write_text(json.dumps(results, indent=2))
        print(f"saved baseline -> {CORPUS}")
        return 0

    # check mode: compare against saved baseline.
    if not CORPUS.exists():
        print("no baseline; run `save` first")
        return 1
    base = json.loads(CORPUS.read_text())
    ok = True
    base_total = 0.0
    for name in results:
        b = base.get(name)
        if b is None:
            print(f"  NEW case {name} (no baseline)")
            continue
        base_total += b["wall"]
        if b["sha"] != results[name]["sha"]:
            ok = False
            print(f"  MISMATCH {name}: baseline {b['sha']} != now {results[name]['sha']}")
    speedup = base_total / total if total else 0.0
    print(f"baseline total={base_total:.2f}s  now={total:.2f}s  speedup={speedup:.2f}x")
    print("REGRESSION OK" if ok else "REGRESSION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
