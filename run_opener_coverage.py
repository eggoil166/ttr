"""Driver: find the best committed opener for one or more BLITZ boundaries.

Usage:
    py -3 run_opener_coverage.py BOUNDARY [BOUNDARY ...]

where BOUNDARY is CURRENT,HOLD,PREVIEW,BAG_INDEX (e.g. T,-,OSILZ,1).

Writes per-boundary results to opener_coverage_<label>.json and prints a ranked
table of exact opener coverage to stdout.
"""
from __future__ import annotations

import json
import sys

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.blitz import coverage as cov

UNSEEN_LENGTH = 4
REGION_LINES = 4
MAX_LOCKS = 9

# Known-good openers to always exact-verify regardless of screen rank.
ALWAYS = (
    ("O", 0, 0, True),   # hold -> O flush-left
    ("T", 0, 6, False),  # flat T col6 (covers the SZ-parity tails)
)


def run_boundary(text: str) -> dict:
    current, hold, preview, bag_index = _parse_blitz_rust_boundary(text)
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    label = text.replace(",", "_").replace("-", "x")
    ranking = cov.rank_openers(
        board,
        boundary_label=text,
        unseen_length=UNSEEN_LENGTH,
        region_lines=REGION_LINES,
        max_locks=MAX_LOCKS,
        prune_sample=40,
        prune_keep=10,
        full_keep=5,
        always_include=ALWAYS,
        log=True,
    )
    print(f"\n=== {text}  (tails={len(ranking.tails)}, {ranking.seconds:.0f}s) ===")
    print(f"{'rank':>4}  {'opener':<22}  {'covered':>10}  {'rate':>6}  {'exact':>5}  inputs")
    rows = []
    for i, c in enumerate(ranking.coverages, 1):
        print(f"{i:>4}  {c.opener.label():<22}  {c.covered:>4}/{c.tested:<5}  "
              f"{c.rate:>6.1%}  {str(c.exact):>5}  {' '.join(c.opener.inputs)}")
        rows.append({
            "rank": i,
            "opener": c.opener.label(),
            "key": list(c.opener.key),
            "inputs": list(c.opener.inputs),
            "covered": c.covered,
            "tested": c.tested,
            "rate": c.rate,
            "exact": c.exact,
            "exhausted_calls": c.exhausted_calls,
            "fail_tails": list(c.fail_tails),
        })
    out = {
        "boundary": text,
        "unseen_length": UNSEEN_LENGTH,
        "region_lines": REGION_LINES,
        "tails": list(ranking.tails),
        "seconds": ranking.seconds,
        "ranking": rows,
    }
    path = f"opener_coverage_{label}.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {path}")
    return out


def main(argv: list[str]) -> int:
    boundaries = argv or ["T,-,OSILZ,1"]
    for text in boundaries:
        run_boundary(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
