from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from time import monotonic

from ttr.board import BOARD_COLS, CELLS, Board

from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock, cached_legal_locks, legal_locks

FOUR_LINE_START_ROW = 36


@dataclass(frozen=True)
class PerfectClearPlan:
    locks: tuple[LegalLock, ...]

    @property
    def first_lock(self) -> LegalLock | None:
        return self.locks[0] if self.locks else None


def occupied_cell_count(board: Board) -> int:
    return sum(1 for row in board.grid for cell in row if cell)


def occupies_only_bottom_four(board: Board) -> bool:
    return all(not cell for row in board.grid[:FOUR_LINE_START_ROW] for cell in row)


def _bottom_four_empty_cells(board: Board) -> frozenset[tuple[int, int]]:
    return frozenset(
        (row, col)
        for row in range(FOUR_LINE_START_ROW, 40)
        for col in range(BOARD_COLS)
        if not board.grid[row][col]
    )


@lru_cache(maxsize=None)
def _bottom_four_piece_placements(piece: str) -> tuple[frozenset[tuple[int, int]], ...]:
    placements: set[frozenset[tuple[int, int]]] = set()
    for rot in range(4):
        for row in range(FOUR_LINE_START_ROW, 40):
            for col in range(BOARD_COLS):
                cells = frozenset((row + dr, col + dc) for dr, dc in CELLS[piece][rot])
                if all(
                    FOUR_LINE_START_ROW <= cell_row < 40 and 0 <= cell_col < BOARD_COLS
                    for cell_row, cell_col in cells
                ):
                    placements.add(cells)
    return tuple(placements)


@lru_cache(maxsize=None)
def _fill_bottom_four(
    missing: frozenset[tuple[int, int]],
    remaining_pieces: tuple[str, ...],
    needed: int,
) -> bool:
    if needed == 0:
        return not missing
    if len(remaining_pieces) < needed:
        return False
    first = min(missing)
    for index, piece in enumerate(remaining_pieces):
        if index and piece == remaining_pieces[index - 1]:
            continue
        after_piece = remaining_pieces[:index] + remaining_pieces[index + 1:]
        for cells in _bottom_four_piece_placements(piece):
            if first in cells and cells <= missing:
                if _fill_bottom_four(missing - cells, after_piece, needed - 1):
                    return True
    return False


def _pieces_available_before_locks(board: Board, placements_needed: int) -> tuple[str, ...]:
    """Return pieces that can be placed within the next `placements_needed` locks."""
    pieces: list[str] = []
    if board.current is not None:
        pieces.append(board.current.piece)
    if board.hold is not None:
        pieces.append(board.hold)
        queue_deals = max(0, placements_needed - 1)
    else:
        queue_deals = placements_needed
    pieces.extend(board._queue[:queue_deals])
    return tuple(pieces)


def _can_tile_bottom_four_with_reachable_pieces(board: Board, placements_needed: int) -> bool:
    """Relaxed exact-cover prune using only pieces reachable before the PC."""
    empty = _bottom_four_empty_cells(board)
    if len(empty) != placements_needed * 4:
        return False
    pieces = _pieces_available_before_locks(board, placements_needed)
    if len(pieces) < placements_needed:
        return False
    return _fill_bottom_four(empty, tuple(sorted(pieces)), placements_needed)


@lru_cache(maxsize=None)
def _bottom_two_piece_placements(piece: str) -> tuple[frozenset[tuple[int, int]], ...]:
    placements: set[frozenset[tuple[int, int]]] = set()
    for rot in range(4):
        for row in range(38, 40):
            for col in range(BOARD_COLS):
                cells = frozenset((row + dr, col + dc) for dr, dc in CELLS[piece][rot])
                if all(38 <= cell_row < 40 and 0 <= cell_col < BOARD_COLS for cell_row, cell_col in cells):
                    placements.add(cells)
    return tuple(placements)


def _occupies_only_bottom_two(board: Board) -> bool:
    return all(not cell for row in board.grid[:38] for cell in row)


def _can_tile_bottom_two_with_visible_pieces(board: Board, placements_needed: int) -> bool:
    empty = frozenset(
        (row, col)
        for row in range(38, 40)
        for col in range(BOARD_COLS)
        if not board.grid[row][col]
    )
    if len(empty) != placements_needed * 4:
        return False
    pieces = _pieces_available_before_locks(board, placements_needed)

    @lru_cache(maxsize=None)
    def fill(
        missing: frozenset[tuple[int, int]],
        remaining_pieces: tuple[str, ...],
        needed: int,
    ) -> bool:
        if needed == 0:
            return not missing
        if len(remaining_pieces) < needed:
            return False
        first = min(missing)
        for index, piece in enumerate(remaining_pieces):
            if index and piece == remaining_pieces[index - 1]:
                continue
            after_piece = remaining_pieces[:index] + remaining_pieces[index + 1:]
            for cells in _bottom_two_piece_placements(piece):
                if first in cells and cells <= missing and fill(missing - cells, after_piece, needed - 1):
                    return True
        return False

    return fill(empty, tuple(sorted(pieces)), placements_needed)


def _signature(board: Board, remaining_depth: int) -> tuple:
    current = None
    if board.current is not None:
        current = (
            board.current.piece,
            board.current.rot,
            board.current.row,
            board.current.col,
        )
    return (
        tuple(tuple(row) for row in board.grid),
        tuple(board._queue),
        board.hold,
        board.hold_used,
        current,
        board.pieces_dealt,
        remaining_depth,
    )


def _lock_order(lock: LegalLock) -> tuple[int, int, int, int, tuple[str, ...]]:
    metadata = lock.board.lock_metadata[-1]
    return (
        0 if metadata.all_clear else 1,
        -metadata.lines_cleared,
        lock.kappa,
        lock.frames,
        lock.input_sequence,
    )


def _search_locks(
    board: Board,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
    include_soft_drop: bool,
    cache_locks: bool,
) -> list[LegalLock]:
    if cache_locks:
        return cached_legal_locks(
            board,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=include_soft_drop,
        )
    return legal_locks(
        board,
        allow_hold=allow_hold,
        handling=handling,
        include_soft_drop=include_soft_drop,
    )


def _deadline_expired(deadline: float | None) -> bool:
    return deadline is not None and monotonic() >= deadline


def _bottom_four_board_mask(board: Board) -> int:
    mask = 0
    for row in range(FOUR_LINE_START_ROW, 40):
        for col in range(BOARD_COLS):
            if board.grid[row][col]:
                mask |= 1 << ((row - FOUR_LINE_START_ROW) * BOARD_COLS + col)
    return mask


def _mirror_bottom_four_mask(mask: int) -> int:
    mirrored = 0
    for row in range(4):
        for col in range(BOARD_COLS):
            bit = row * BOARD_COLS + col
            if mask & (1 << bit):
                mirrored |= 1 << (row * BOARD_COLS + (BOARD_COLS - 1 - col))
    return mirrored


def _normalized_bottom_four_board_mask(board: Board) -> int:
    mask = _bottom_four_board_mask(board)
    return min(mask, _mirror_bottom_four_mask(mask))


def _visible_lock_count(board: Board) -> int:
    return (
        (1 if board.current is not None else 0)
        + len(board._queue)
        + (1 if board.hold is not None else 0)
    )


def solve_visible_four_line_pc(
    board: Board,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 20_000,
    include_soft_drop: bool = True,
    cache_locks: bool = True,
    deadline: float | None = None,
) -> PerfectClearPlan | None:
    """Find a constructive four-line PC completion without intermediate clears."""
    filled = occupied_cell_count(board)
    if filled > 40 or filled % 4 != 0 or not occupies_only_bottom_four(board):
        return None
    remaining_depth = (40 - filled) // 4
    if remaining_depth <= 0:
        return None
    if remaining_depth > _visible_lock_count(board):
        return None
    if not _can_tile_bottom_four_with_reachable_pieces(board, remaining_depth):
        return None

    found: PerfectClearPlan | None = None
    nodes = 0
    seen: set[tuple] = set()

    def visit(
        current_board: Board,
        path: tuple[LegalLock, ...],
        depth: int,
    ) -> None:
        nonlocal found, nodes
        if found is not None or _deadline_expired(deadline):
            return
        if nodes >= max_nodes:
            return
        nodes += 1
        if depth <= 0 or current_board.current is None:
            return

        sig = _signature(current_board, depth)
        if sig in seen:
            return
        seen.add(sig)

        locks = _search_locks(
            current_board,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=include_soft_drop,
            cache_locks=cache_locks,
        )
        for lock in sorted(locks, key=_lock_order):
            if _deadline_expired(deadline):
                return
            metadata = lock.board.lock_metadata[-1]
            if metadata.all_clear:
                if metadata.lines_cleared != 4:
                    continue
                found = PerfectClearPlan(path + (lock,))
                return
            if metadata.lines_cleared != 0 or not occupies_only_bottom_four(lock.board):
                continue
            if not _can_tile_bottom_four_with_reachable_pieces(lock.board, depth - 1):
                continue
            visit(lock.board, path + (lock,), depth - 1)
            if found is not None:
                return

    visit(board, (), remaining_depth)
    return found


def solve_visible_pc_completion(
    board: Board,
    *,
    max_locks: int | None = None,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 20_000,
    include_soft_drop: bool = True,
    cache_locks: bool = True,
    deadline: float | None = None,
) -> PerfectClearPlan | None:
    """Find an all-clear completion from visible pieces, allowing line clears.

    This is used to finish an already-built PC setup. It does not choose setup
    moves before enough of the required completion is visible.
    """
    filled = occupied_cell_count(board)
    if filled == 0:
        return None
    visible_locks = _visible_lock_count(board)
    depth_limit = visible_locks if max_locks is None else min(max_locks, visible_locks)
    if depth_limit <= 0:
        return None
    if not any((filled + 4 * depth) % 10 == 0 for depth in range(1, depth_limit + 1)):
        return None
    found: PerfectClearPlan | None = None
    nodes = 0
    seen: set[tuple] = set()

    def can_reach_clear(current_board: Board, remaining: int) -> bool:
        cells = occupied_cell_count(current_board)
        return any(
            (cells + 4 * depth) % 10 == 0
            for depth in range(1, remaining + 1)
        )

    def visit(current_board: Board, path: tuple[LegalLock, ...], remaining: int) -> None:
        nonlocal found, nodes
        if (
            found is not None
            or remaining <= 0
            or nodes >= max_nodes
            or _deadline_expired(deadline)
        ):
            return
        nodes += 1
        sig = _signature(current_board, remaining)
        if sig in seen:
            return
        seen.add(sig)

        for lock in sorted(
            _search_locks(
                current_board,
                allow_hold=allow_hold,
                handling=handling,
                include_soft_drop=include_soft_drop,
                cache_locks=cache_locks,
            ),
            key=_lock_order,
        ):
            if _deadline_expired(deadline):
                return
            metadata = lock.board.lock_metadata[-1]
            if metadata.all_clear:
                found = PerfectClearPlan(path + (lock,))
                return
            if remaining > 1 and can_reach_clear(lock.board, remaining - 1):
                visit(lock.board, path + (lock,), remaining - 1)
                if found is not None:
                    return

    visit(board, (), depth_limit)
    return found


def solve_line_clear_sequence_pc(
    board: Board,
    line_clears: tuple[int, ...],
    *,
    surface_signature: tuple[int, ...] = (),
    max_locks: int,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 20_000,
    max_seen: int = 2_000,
    include_soft_drop: bool = False,
    deadline: float | None = None,
) -> PerfectClearPlan | None:
    """Find a PC whose nonzero line clears and optional surfaces match targets."""
    if not line_clears or max_locks <= 0 or max_nodes <= 0 or max_seen <= 0:
        return None
    cells = occupied_cell_count(board)
    target_cells = sum(line_clears) * BOARD_COLS
    if target_cells <= cells or (target_cells - cells) % 4 != 0:
        return None
    required_locks = (target_cells - cells) // 4
    if required_locks <= 0 or required_locks > max_locks:
        return None
    found: PerfectClearPlan | None = None
    nodes = 0
    seen: set[tuple] = set()

    def can_still_match(current_board: Board, remaining_locks: int, clear_index: int) -> bool:
        cells = occupied_cell_count(current_board)
        remaining_lines = sum(line_clears[clear_index:])
        return cells + 4 * remaining_locks == remaining_lines * BOARD_COLS

    def visit(
        current_board: Board,
        path: tuple[LegalLock, ...],
        remaining_locks: int,
        clear_index: int,
    ) -> None:
        nonlocal found, nodes
        if (
            found is not None
            or remaining_locks <= 0
            or nodes >= max_nodes
            or _deadline_expired(deadline)
        ):
            return
        nodes += 1
        sig = (_signature(current_board, remaining_locks), clear_index)
        if sig in seen:
            return
        if len(seen) >= max_seen:
            return
        seen.add(sig)

        for lock in sorted(
            legal_locks(
                current_board,
                allow_hold=allow_hold,
                handling=handling,
                include_soft_drop=include_soft_drop,
            ),
            key=_lock_order,
        ):
            if _deadline_expired(deadline):
                return
            metadata = lock.board.lock_metadata[-1]
            next_path = path + (lock,)
            if (
                surface_signature
                and len(next_path) <= len(surface_signature)
                and _normalized_bottom_four_board_mask(lock.board)
                != surface_signature[len(next_path) - 1]
            ):
                continue
            next_clear_index = clear_index
            if metadata.lines_cleared:
                if (
                    clear_index >= len(line_clears)
                    or metadata.lines_cleared != line_clears[clear_index]
                ):
                    continue
                next_clear_index += 1
            if remaining_locks == 1:
                if metadata.all_clear and next_clear_index == len(line_clears):
                    found = PerfectClearPlan(next_path)
                continue
            if metadata.all_clear or not can_still_match(
                lock.board,
                remaining_locks - 1,
                next_clear_index,
            ):
                continue
            visit(lock.board, next_path, remaining_locks - 1, next_clear_index)
            if found is not None:
                return

    visit(board, (), required_locks, 0)
    return found


def solve_visible_two_line_pc(
    board: Board,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    max_nodes: int = 5_000,
    include_soft_drop: bool = False,
    cache_locks: bool = True,
    deadline: float | None = None,
) -> PerfectClearPlan | None:
    """Find a constructive two-line PC using the visible horizon."""
    filled = occupied_cell_count(board)
    if filled > 20 or filled % 4 != 0 or not _occupies_only_bottom_two(board):
        return None
    remaining_depth = (20 - filled) // 4
    if remaining_depth <= 0:
        return None
    if remaining_depth > _visible_lock_count(board) or not _can_tile_bottom_two_with_visible_pieces(board, remaining_depth):
        return None

    found: PerfectClearPlan | None = None
    nodes = 0
    seen: set[tuple] = set()

    def visit(
        current_board: Board,
        path: tuple[LegalLock, ...],
        depth: int,
    ) -> None:
        nonlocal found, nodes
        if found is not None or nodes >= max_nodes or _deadline_expired(deadline):
            return
        nodes += 1
        if depth <= 0 or current_board.current is None:
            return
        sig = _signature(current_board, depth)
        if sig in seen:
            return
        seen.add(sig)

        for lock in _search_locks(
            current_board,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=include_soft_drop,
            cache_locks=cache_locks,
        ):
            if _deadline_expired(deadline):
                return
            metadata = lock.board.lock_metadata[-1]
            if metadata.all_clear:
                if metadata.lines_cleared != 2:
                    continue
                found = PerfectClearPlan(path + (lock,))
                return
            if metadata.lines_cleared or not _occupies_only_bottom_two(lock.board):
                continue
            if not _can_tile_bottom_two_with_visible_pieces(lock.board, depth - 1):
                continue
            visit(lock.board, path + (lock,), depth - 1)
            if found is not None:
                return

    visit(board, (), remaining_depth)
    return found
