"""Why the exact-cover plan does not work for a line-clearing finish.

The opener's stage 1 can be searched as a cell assignment -- match each lock's
added cells against a tiling of the residue shape -- because it never clears a
line. A chain FINISH does clear: it fills the last of the four rows, and rows
clear the moment they complete, so the pieces placed after a clear do not sit
on tetromino-shaped sets of the ORIGINAL four-row region.

Run against ground truth: the committed PCO stage-2 routes, which are known to
perfect-clear. Their locks are translated back into region coordinates with the
clear-aware mapping (a model row is gone once its ten cells are filled, and the
survivors keep their order), and the result is printed. If cell assignment were
a valid model for a clearing route, every lock would come back as a connected
tetromino.

    py -3 scratch/probe_cell_model.py
"""
import sys

from chain_lib import REGION, board_rows, mask_model_cells, _lock_cells
from ttr.agent.blitz.patterns import load_pc_routes_json
from ttr.agent.blitz.route_exec import board_is_empty, replay_route, resolve_target
from ttr.board import CELLS
from ttr.cli import _board_from_blitz_rust_boundary

PCO_STANDARD_RESIDUE = 970545045379


def is_tetromino(cells) -> bool:
    """True when ``cells`` is some rotation of some piece, at any offset."""
    rows = [r for r, _ in cells]
    cols = [c for _, c in cells]
    normal = frozenset((r - min(rows), c - min(cols)) for r, c in cells)
    for piece, rotations in CELLS.items():
        for offsets in rotations.values():
            shape = frozenset(offsets)
            srows = [r for r, _ in shape]
            scols = [c for _, c in shape]
            if frozenset(
                (r - min(srows), c - min(scols)) for r, c in shape
            ) == normal:
                return True
    return False


def main():
    residue = mask_model_cells(PCO_STANDARD_RESIDUE)
    routes = [
        route for route in load_pc_routes_json("data/blitz/pco_completion_routes.json")
        if route.name.startswith("pco-completion-standard-")
    ][:20]
    broken = 0
    for route in routes:
        bag2 = route.name.rsplit("-", 1)[-1]
        board = _board_from_blitz_rust_boundary(
            bag2[0], "I", bag2[1:6], 1,
            initial_mask=PCO_STANDARD_RESIDUE, mask_lines=REGION,
        )
        assert board_is_empty(replay_route(board, route)), route.name
        filled = residue
        state = board
        shapes = []
        for target in route.targets:
            lock = resolve_target(state, target)
            inverse = {b: m for m, b in board_rows(filled).items()}
            cells = _lock_cells(lock, inverse)
            shapes.append((lock.piece, cells, is_tetromino(cells) if cells else False))
            filled |= cells
            state = lock.board
        bad = [s for s in shapes if not s[2]]
        broken += bool(bad)
        if bad:
            print(f"{route.name}: {len(bad)}/{len(shapes)} locks are NOT "
                  f"tetromino-shaped in region coordinates")
            for piece, cells, _ok in shapes:
                print(f"    {piece}: {sorted(cells)}")
    print()
    print(f"{broken}/{len(routes)} committed, replay-verified PC routes contain a "
          f"lock whose region cells are not a tetromino.")
    print("Exact cover of the residue complement therefore cannot enumerate them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
