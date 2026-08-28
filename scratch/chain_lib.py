"""Cell-assignment search for a chain PC, in region coordinates.

The opener's stage 1 can compare a lock's cells to a pattern directly because
it never clears a line. A chain FINISH does: it fills the last of the four
rows, and rows clear the moment they complete, so the board's coordinates move
underneath the assignment. The fix is to search in *model* coordinates -- the
four rows of the region as they were before anything cleared -- and translate.

Clears only ever remove a whole model row and never reorder the survivors, so
the translation is a counting argument:

    board_row(r) = 39 - #{uncleared model rows below r}

and a model row is cleared exactly when all ten of its cells have been filled,
which the search already knows. Nothing has to be simulated.
"""
from __future__ import annotations

from ttr.agent.blitz.patterns import PcRoute, _route_observation
from ttr.agent.blitz.route_exec import board_is_empty, target_from_lock
from ttr.agent.input_planner import cached_legal_locks
from ttr.board import BOARD_COLS, BOARD_ROWS, CELLS, Board

REGION = 4
MODEL_CELLS = frozenset((r, c) for r in range(REGION) for c in range(BOARD_COLS))


def cleared_rows(filled: frozenset) -> frozenset:
    """Model rows whose ten cells are all filled -- and so have cleared."""
    return frozenset(
        row for row in range(REGION)
        if all((row, col) in filled for col in range(BOARD_COLS))
    )


def board_rows(filled: frozenset) -> dict:
    """model row -> board row, given what has already cleared."""
    gone = cleared_rows(filled)
    alive = [row for row in range(REGION) if row not in gone]
    return {
        row: BOARD_ROWS - 1 - index
        for index, row in enumerate(reversed(alive))
    }


def lock_model_cells(lock, filled: frozenset):
    """The model cells ``lock`` fills, or None if it leaves the region."""
    inverse = {board: model for model, board in board_rows(filled).items()}
    cells = []
    for drow, dcol in CELLS[lock.piece][lock.final_rot]:
        row = lock.final_row + drow
        col = lock.final_col + dcol
        model = inverse.get(row)
        if model is None or not 0 <= col < BOARD_COLS:
            return None
        cells.append((model, col))
    return frozenset(cells)


def mask_model_cells(mask: int) -> frozenset:
    return frozenset(
        (row, col) for row in range(REGION) for col in range(BOARD_COLS)
        if mask >> (row * BOARD_COLS + col) & 1
    )


def model_cells_mask(cells) -> int:
    return sum(1 << (row * BOARD_COLS + col) for row, col in cells)


def build_region_route(
    board: Board,
    tilings,
    *,
    filled: frozenset,
    name: str,
    require_empty: bool,
    require_hold: str | None = None,
    stats: dict | None = None,
):
    """DFS a route that realises any of ``tilings`` on ``board``.

    ``tilings`` are tuples of ``(piece, model cells)`` items -- a list, not a
    dict, so a multiset using one letter twice is expressible. ``filled`` is
    what the region already carries.

    Branching factor two, as in ``build_opener_routes.build_setup_route``: only
    the current piece and the held one are placeable, and a landing is accepted
    only when some live tiling puts that piece on exactly those cells. Soft
    drops are enumerated because ``patterns._target_locks`` -- the resolver the
    runtime replays through -- enumerates them.

    Enumerating the legal locks of a state costs about 100 ms, so the walk is
    deduplicated on ``(filled, hold, current)``: two orders that reach the same
    region with the same buffer are the same subproblem, and without the memo
    the seven-deep walk re-enumerates the same states dozens of times.
    """
    if not tilings:
        return None
    observation = _route_observation(board)
    depth_total = len(tilings[0])
    item_index: dict = {}
    for index, tiling in enumerate(tilings):
        for item in tiling:
            item_index.setdefault(item, set()).add(index)
    item_index = {item: frozenset(rows) for item, rows in item_index.items()}
    all_live = frozenset(range(len(tilings)))
    dead: set = set()
    nodes = 0

    def walk(state, filled_now, live, depth):
        nonlocal nodes
        if depth == depth_total:
            if require_empty and not board_is_empty(state):
                return None
            if require_hold is not None and state.hold != require_hold:
                return None
            return ()
        signature = (filled_now, state.hold, state.current.piece if state.current else None, live)
        if signature in dead:
            return None
        nodes += 1
        inverse = {
            board_row: model
            for model, board_row in board_rows(filled_now).items()
        }
        ranked = []
        for order, lock in enumerate(
            cached_legal_locks(state, allow_hold=True, include_soft_drop=True)
        ):
            cells = _lock_cells(lock, inverse)
            if cells is None or cells & filled_now:
                continue
            narrowed = live & item_index.get((lock.piece, cells), frozenset())
            if not narrowed:
                continue
            ranked.append((min(narrowed), order, lock, cells, narrowed))
        ranked.sort(key=lambda item: item[:2])
        for _rank, _order, lock, cells, narrowed in ranked:
            tail = walk(lock.board, filled_now | cells, narrowed, depth + 1)
            if tail is not None:
                return (target_from_lock(lock),) + tail
        dead.add(signature)
        return None

    targets = walk(board, filled, all_live, 0)
    if stats is not None:
        stats["nodes"] = nodes
    if targets is None:
        return None
    return PcRoute(name=name, targets=targets, start_observation=observation)


def _lock_cells(lock, inverse):
    cells = []
    for drow, dcol in CELLS[lock.piece][lock.final_rot]:
        model = inverse.get(lock.final_row + drow)
        col = lock.final_col + dcol
        if model is None or not 0 <= col < BOARD_COLS:
            return None
        cells.append((model, col))
    return frozenset(cells)
