"""Shortlist the shapes worth measuring, on the multiset condition alone.

Stage A never clears a line, so its four placements are four real tetrominoes
tiling the sixteen cells: a landing can build a shape only if its four
leftovers are one of the shape's tiling multisets. That is exact, necessary,
and free to evaluate over the whole 82,414-shape universe -- which is what
makes it the right instrument for a SHORTLIST. It is not sufficient (order,
hold and the closing swap still have to work out), so nothing here is a
coverage claim; the reach matrix measures that on the shortlist.

Filtered first on whether the 24 free cells admit a six-tetromino tiling at
all. Skipping that filter is not a small mistake: the two shapes this cover
ranked first without it converted **0/25** each, because their free region
cannot be tiled by six tetrominoes and no bag-3 ordering repairs that. Reach
without a convertible complement buys nothing.

Deduplicated by column translation. A shape and its horizontal shift admit the
same tilings and reach the same keys to within wall effects, so keeping both
would spend the screening budget twice on one shape. The representative kept is
the one furthest right, which is where every shape the conversion screen liked
already sits.

    py -3 scratch/pick_candidates.py [landings-json] [count]
"""
from __future__ import annotations

import collections
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from shape_universe import (
    COLS,
    ROWS,
    build_universe,
    complement_tilings,
    multisets_of,
)

SHIPPED = (
    1083389575680, 1083372929536, 1035024073216, 1083372864256,
    1083389641216, 33318517763, 1083388837904,
)


def shift_right(mask: int) -> int | None:
    """The mask moved one column right, or None if it would fall off."""
    out = 0
    for row in range(ROWS):
        for col in range(COLS):
            if mask >> (row * COLS + col) & 1:
                if col == COLS - 1:
                    return None
                out |= 1 << (row * COLS + col + 1)
    return out


def rightmost(mask: int) -> int:
    while True:
        moved = shift_right(mask)
        if moved is None:
            return mask
        mask = moved


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "scratch/landings_current.json"
    want = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    floor = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    rows = json.loads(pathlib.Path(path).read_bytes().decode())
    weight = collections.Counter("".join(sorted(r["key"])) for r in rows)
    total = sum(weight.values())
    universe = build_universe()
    free = complement_tilings(universe)
    universe = {m: b for m, b in universe.items() if free[m] >= floor}
    print(f"{total} landings, {len(weight)} distinct leftover multisets, "
          f"{len(universe)} shapes whose free region admits >= {floor} "
          f"six-tetromino tilings")

    # One representative per translation class, the rightmost, scored by the
    # landing weight of the multisets it admits.
    best_of: dict[int, tuple[int, int]] = {}
    covers: dict[int, frozenset] = {}
    for mask, bits in universe.items():
        admitted = frozenset(m for m in multisets_of(bits) if m in weight)
        if not admitted:
            continue
        score = sum(weight[m] for m in admitted)
        canonical = rightmost(mask)
        if canonical not in best_of or score > best_of[canonical][0]:
            best_of[canonical] = (score, mask)
        covers[mask] = admitted
    print(f"{len(best_of)} translation classes admitting a sampled multiset")

    ranked = sorted(best_of.values(), key=lambda sm: -sm[0])
    chosen: list[int] = []
    remaining = set(weight)
    covered = 0
    print("\nupper-bound cover curve (necessary condition only):")
    while remaining and len(chosen) < want:
        pick, gain = None, 0
        for _score, mask in ranked:
            worth = sum(weight[m] for m in covers[mask] & remaining)
            if worth > gain:
                pick, gain = mask, worth
        if pick is None:
            break
        remaining -= covers[pick]
        covered += gain
        chosen.append(pick)
        print(f"  {len(chosen):2d}: +{gain:3d}  {covered}/{total} = "
              f"{covered / total:.4f}   {pick}")

    # Runners-up, so the reach matrix has alternatives when a greedy pick turns
    # out to convert badly or to realise little of its upper bound.
    extra = [mask for _score, mask in ranked if mask not in chosen][:want]
    candidates = list(dict.fromkeys(list(chosen) + list(SHIPPED) + extra))
    out = pathlib.Path("scratch/candidate_shapes.json")
    out.write_bytes(json.dumps(candidates).encode() + bytes([10]))
    print(f"\n{len(candidates)} candidates -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
