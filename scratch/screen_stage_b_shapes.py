"""Pick the stage-B shape by conversion, not by reachability.

0.567 was one arbitrary residue. The opener's equivalent spans 46.19% to 88.57%
across shapes, and choosing well is what turned the 4x6 block from a marginal
combination into the best family in the library -- so the shape is worth
screening before 113 machine hours are spent on it.

Two cheap proxies, both computed here, and neither trusted on its own:
  * how many ways six tetrominoes tile the 24 free cells -- freedom for the
    finish, in the same sense the opener's completion tilings measure;
  * how many landings reach the shape at all, from the collected mask sets.

The screen ranks; probe_stage_b measures. A proxy that disagrees with the
measurement is the proxy's problem.

    py -3 scratch/screen_stage_b_shapes.py [report]
"""
import collections
import json
import pathlib
import sys
from functools import lru_cache

from tiling_count import placements

COLS = 10
ROWS = 4
FULL = frozenset((r, c) for r in range(ROWS) for c in range(COLS))
_PLACEMENTS = [
    sum(1 << (r * COLS + c) for r, c in shape)
    for piece in "IJLOSTZ"
    for shape in placements(piece, FULL)
]
_PLACEMENTS = sorted(set(_PLACEMENTS))
_FULL_MASK = (1 << (ROWS * COLS)) - 1


@lru_cache(maxsize=None)
def tilings(free: int, pieces: int = 6, cap: int = 200) -> int:
    """Ways to tile ``free`` with ``pieces`` tetrominoes, repeats allowed, capped.

    Exact cover from the lowest uncovered cell: whichever piece covers it must
    do so, so the walk cannot reach a covering twice and cannot revisit a mask
    through a different order.
    """
    total = 0

    def walk(uncovered: int, depth: int) -> None:
        nonlocal total
        if total >= cap:
            return
        if not uncovered:
            if depth == pieces:
                total += 1
            return
        if depth == pieces:
            return
        low = (uncovered & -uncovered).bit_length() - 1
        for pmask in _PLACEMENTS:
            if pmask >> low & 1 and not pmask & ~uncovered:
                walk(uncovered & ~pmask, depth + 1)

    walk(free, 0)
    return total


def covered(mask: int) -> int:
    total = 0
    for col in range(COLS):
        seen = False
        for row in range(ROWS):
            if mask >> (row * COLS + col) & 1:
                seen = True
            elif seen:
                total += 1
    return total


def render(mask: int) -> str:
    return "\n".join(
        "    " + "".join(
            "#" if mask >> (r * COLS + c) & 1 else "." for c in range(COLS))
        for r in range(ROWS)
    )


def main():
    report = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    rows = json.loads(
        pathlib.Path("scratch/foursix_masks.json").read_bytes().decode()
    )
    reach = collections.Counter()
    for row in rows:
        for mask in row["masks"]:
            reach[mask] += 1
    print(f"{len(reach)} distinct reachable 16-cell residues over "
          f"{len(rows)} landings")
    scored = []
    for mask, hits in reach.items():
        if bin(mask).count("1") != 16 or covered(mask):
            continue
        scored.append((tilings(_FULL_MASK & ~mask), hits, mask))
    scored.sort(reverse=True)
    print(f"{len(scored)} of them supported with 16 cells\n")
    print(f"top {report} by six-piece tilings of the free region:")
    for count, hits, mask in scored[:report]:
        print(f"  mask={mask} tilings>={count} reached by {hits}/{len(rows)}")
        print(render(mask))
    print("\nmost reachable, for comparison:")
    for count, hits, mask in sorted(scored, key=lambda s: (-s[1], -s[0]))[:4]:
        print(f"  mask={mask} tilings>={count} reached by {hits}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
