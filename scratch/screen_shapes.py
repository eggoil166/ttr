"""Measure stage-B conversion for a list of shapes, at the sweep's own budget.

Shapes are ranked on this and never on reach. The first cover on this branch
was picked by reachability and its chosen shape converted 0.440 where another
in the same shortlist converted 1.000, on the same solver budget -- so reach
decides which shapes are worth measuring and measurement decides which are
worth sweeping.

Reports the MEDIAN solve time with the max beside it. This machine suspends
between sessions; one shape reported a 131 s mean against a 4867 s max, and
excluding that single outlier the median was 10.0 s.

    py -3 scratch/screen_shapes.py <masks-json> <out-json> [samples] [seed]
"""
from __future__ import annotations

import itertools
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from screen_conversion import conversion

PIECES = "IJLOSTZ"


def main() -> int:
    masks = json.loads(pathlib.Path(sys.argv[1]).read_bytes().decode())
    out = pathlib.Path(sys.argv[2])
    samples = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 20260904
    rng = random.Random(seed)
    orders = ["".join(p) for p in itertools.permutations(PIECES)]
    rng.shuffle(orders)
    measured = (json.loads(out.read_bytes().decode())
                if out.exists() else {})
    for mask in masks:
        if str(mask) in measured:
            continue
        solved, tested, median, worst = conversion(mask, orders, samples)
        measured[str(mask)] = {
            "solved": solved, "tested": tested, "rate": solved / tested,
            "median_s": round(median, 1), "max_s": round(worst, 1),
        }
        out.write_bytes(json.dumps(measured).encode() + bytes([10]))
        print(f"{mask}: {solved}/{tested} = {solved / tested:.3f}, "
              f"median {median:.1f}s, max {worst:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
