"""tetr.io board simulator — SRS + 7-bag + replay engine.

Board coordinate system: row 0 = top of 40-row field, row 39 = bottom.
Rows 0-19 are the invisible buffer; rows 20-39 are the visible playfield.
Pieces spawn with their bounding box top at SPAWN_ROW (18), so their main
cells land at rows 19-20 (one row above or at the top of the visible area).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

# ---------------------------------------------------------------------------
# Piece data
# ---------------------------------------------------------------------------

BOARD_ROWS = 40
BOARD_COLS = 10
VISIBLE_ROW = 20   # first visible row
SPAWN_ROW = 18     # ceil(B - 2.04) when piece spawns
SPAWN_COL = 4      # ceil(width / 2) - 1

# Each piece has 4 rotation states (0=spawn, 1=CW, 2=180°, 3=CCW).
# Cells are (row, col) offsets from bounding-box top-left.
# I and O use a 4×4 box; J/L/S/T/Z use a 3×3 box.
CELLS: dict[str, dict[int, list[tuple[int, int]]]] = {
    'I': {
        0: [(0, -1), (0, 0), (0, 1), (0, 2)],
        1: [(-1, 1), (0, 1), (1, 1), (2, 1)],
        2: [(1, 2), (1, 1), (1, 0), (1, -1)],
        3: [(2, 0), (1, 0), (0, 0), (-1, 0)],
    },
    'O': {
        0: [(-1, 0), (-1, 1), (0, 0), (0, 1)],
        1: [(-1, 1), (0, 1), (-1, 0), (0, 0)],
        2: [(0, 1), (0, 0), (-1, 1), (-1, 0)],
        3: [(0, 0), (-1, 0), (0, 1), (-1, 1)],
    },
    'T': {
        0: [(-1, 0), (0, -1), (0, 0), (0, 1)],
        1: [(0, 1), (-1, 0), (0, 0), (1, 0)],
        2: [(1, 0), (0, 1), (0, 0), (0, -1)],
        3: [(0, -1), (1, 0), (0, 0), (-1, 0)],
    },
    'S': {
        0: [(-1, 0), (-1, 1), (0, -1), (0, 0)],
        1: [(0, 1), (1, 1), (-1, 0), (0, 0)],
        2: [(1, 0), (1, -1), (0, 1), (0, 0)],
        3: [(0, -1), (-1, -1), (1, 0), (0, 0)],
    },
    'Z': {
        0: [(-1, -1), (-1, 0), (0, 0), (0, 1)],
        1: [(-1, 1), (0, 1), (0, 0), (1, 0)],
        2: [(1, 1), (1, 0), (0, 0), (0, -1)],
        3: [(1, -1), (0, -1), (0, 0), (-1, 0)],
    },
    'J': {
        0: [(-1, -1), (0, -1), (0, 0), (0, 1)],
        1: [(-1, 1), (-1, 0), (0, 0), (1, 0)],
        2: [(1, 1), (0, 1), (0, 0), (0, -1)],
        3: [(1, -1), (1, 0), (0, 0), (-1, 0)],
    },
    'L': {
        0: [(-1, 1), (0, -1), (0, 0), (0, 1)],
        1: [(1, 1), (-1, 0), (0, 0), (1, 0)],
        2: [(1, -1), (0, 1), (0, 0), (0, -1)],
        3: [(-1, -1), (1, 0), (0, 0), (-1, 0)],
    },
}

# ---------------------------------------------------------------------------
# SRS+ kick tables (row_delta, col_delta), converted from TETR.IO's
# [x, y] kick offsets. TETR.IO's y coordinate increases downward, same as
# board rows, so row_delta = y and col_delta = x.
# ---------------------------------------------------------------------------

_JLSTZ_KICKS: dict[tuple[int, int], list[tuple[int, int]]] = {
    (0, 1): [(0,  0), (0, -1), (-1, -1), (2,  0), (2, -1)],
    (1, 0): [(0,  0), (0,  1), ( 1,  1), (-2, 0), (-2, 1)],
    (1, 2): [(0,  0), (0,  1), ( 1,  1), (-2, 0), (-2, 1)],
    (2, 1): [(0,  0), (0, -1), (-1, -1), (2,  0), (2, -1)],
    (2, 3): [(0,  0), (0,  1), (-1,  1), (2,  0), (2,  1)],
    (3, 2): [(0,  0), (0, -1), ( 1, -1), (-2, 0), (-2,-1)],
    (3, 0): [(0,  0), (0, -1), ( 1, -1), (-2, 0), (-2,-1)],
    (0, 3): [(0,  0), (0,  1), (-1,  1), (2,  0), (2,  1)],
    (0, 2): [(0,  0), (-1, 0), (-1, 1), (-1,-1), (0, 1), (0,-1)],
    (1, 3): [(0,  0), (0,  1), (-2, 1), (-1, 1), (-2, 0), (-1,0)],
    (2, 0): [(0,  0), (1,  0), (1, -1), (1,  1), (0,-1), (0, 1)],
    (3, 1): [(0,  0), (0, -1), (-2,-1), (-1,-1), (-2, 0), (-1,0)],
}

_I_KICKS: dict[tuple[int, int], list[tuple[int, int]]] = {
    (0, 1): [(0,  0), (0,  1), (0, -2), ( 1, -2), (-2,  1)],
    (1, 0): [(0,  0), (0, -1), (0,  2), ( 2, -1), (-1,  2)],
    (1, 2): [(0,  0), (0, -1), (0,  2), (-2, -1), ( 1,  2)],
    (2, 1): [(0,  0), (0, -2), (0,  1), (-1, -2), ( 2,  1)],
    (2, 3): [(0,  0), (0,  2), (0, -1), (-1,  2), ( 2, -1)],
    (3, 2): [(0,  0), (0,  1), (0, -2), (-2,  1), ( 1, -2)],
    (3, 0): [(0,  0), (0,  1), (0, -2), ( 2,  1), (-1, -2)],
    (0, 3): [(0,  0), (0, -1), (0,  2), ( 1,  2), (-2, -1)],
    (0, 2): [(0,  0), (-1, 0)],
    (1, 3): [(0,  0), (0,  1)],
    (2, 0): [(0,  0), (1,  0)],
    (3, 1): [(0,  0), (0, -1)],
}


def _get_kicks(piece: str, from_rot: int, to_rot: int) -> list[tuple[int, int]]:
    if piece == 'O':
        return [(0, 0)]
    table = _I_KICKS if piece == 'I' else _JLSTZ_KICKS
    return table.get((from_rot, to_rot), [(0, 0)])


# ---------------------------------------------------------------------------
# Board state
# ---------------------------------------------------------------------------

@dataclass
class PieceState:
    piece: str
    rot: int              # 0=spawn, 1=CW, 2=180, 3=CCW
    row: int              # bounding-box top row on the board
    col: int              # bounding-box left col on the board

    def cells(self) -> list[tuple[int, int]]:
        """Absolute board cell positions for this piece state."""
        return [(self.row + dr, self.col + dc)
                for dr, dc in CELLS[self.piece][self.rot]]


class SpinKind(Enum):
    NONE = "none"
    FULL = "full"
    MINI = "mini"


@dataclass(frozen=True)
class LockMetadata:
    piece: str
    rot: int
    row: int
    col: int
    lines_cleared: int
    hard_drop_cells: int
    soft_drop_cells: int
    all_clear: bool
    spin_kind: SpinKind
    last_rotation_delta: int | None
    last_rotation_kick_index: int | None
    last_rotation_kick: tuple[int, int] | None


class Board:
    """Full tetr.io board state.

    Feed pieces from the bag queue, process key actions one at a time,
    and track the locked grid + stats.
    """

    def __init__(self, piece_queue: list[str]) -> None:
        # grid[r][c] = '' for empty, piece letter for locked cell
        self.grid: list[list[str]] = [['' for _ in range(BOARD_COLS)]
                                       for _ in range(BOARD_ROWS)]
        self._queue: list[str] = list(piece_queue)
        self.hold: Optional[str] = None
        self.hold_used = False
        self.pieces_dealt = 0
        self.pieces_placed = 0
        self.lines_cleared = 0
        self.drop_score_points = 0
        self.lock_history: list[tuple[str, int, int, int, int]] = []
        self.lock_metadata: list[LockMetadata] = []
        self.current: Optional[PieceState] = None
        self._overlap_exempt: set[tuple[int, int]] = set()
        self._last_successful_action: str | None = None
        self._current_soft_drop_cells = 0
        self._current_hard_drop_cells = 0
        self._last_rotation_delta: int | None = None
        self._last_rotation_kick_index: int | None = None
        self._last_rotation_kick: tuple[int, int] | None = None
        self._spawn()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _spawn(self) -> bool:
        """Spawn next piece from queue.  Returns False if topout."""
        if not self._queue:
            return False
        piece = self._queue.pop(0)
        self.pieces_dealt += 1
        ps = PieceState(piece=piece, rot=0, row=SPAWN_ROW, col=SPAWN_COL)
        if not self._valid(ps):
            self.current = ps  # store anyway so callers can inspect
            self._overlap_exempt = {
                (r, c) for r, c in ps.cells()
                if 0 <= r < BOARD_ROWS and 0 <= c < BOARD_COLS and self.grid[r][c]
            }
            return False       # topout
        self.current = ps
        self._overlap_exempt = set()
        self.hold_used = False
        self._last_successful_action = None
        self._current_soft_drop_cells = 0
        self._current_hard_drop_cells = 0
        self._last_rotation_delta = None
        self._last_rotation_kick_index = None
        self._last_rotation_kick = None
        return True

    def _valid(self, ps: PieceState) -> bool:
        for r, c in ps.cells():
            if c < 0 or c >= BOARD_COLS:
                return False
            if r >= BOARD_ROWS:
                return False
            if r >= 0 and self.grid[r][c] and (r, c) not in self._overlap_exempt:
                return False
        return True

    def _drop_row(self, ps: PieceState) -> int:
        """Return the lowest valid row for the bounding box (hard-drop target)."""
        target = ps.row
        while True:
            test = PieceState(ps.piece, ps.rot, target + 1, ps.col)
            if self._valid(test):
                target += 1
            else:
                break
        return target

    def _lock(self) -> int:
        """Lock current piece onto the grid.  Returns lines cleared."""
        assert self.current is not None
        locked = self.current
        spin_kind = self._classify_spin(locked)
        for r, c in self.current.cells():
            if 0 <= r < BOARD_ROWS:
                self.grid[r][c] = self.current.piece
        self.pieces_placed += 1
        cleared = self._clear_lines()
        self.lines_cleared += cleared
        self.lock_history.append((locked.piece, locked.rot, locked.row, locked.col, cleared))
        all_clear = all(not cell for row in self.grid for cell in row)
        self.lock_metadata.append(LockMetadata(
            piece=locked.piece,
            rot=locked.rot,
            row=locked.row,
            col=locked.col,
            lines_cleared=cleared,
            hard_drop_cells=self._current_hard_drop_cells,
            soft_drop_cells=self._current_soft_drop_cells,
            all_clear=all_clear,
            spin_kind=spin_kind,
            last_rotation_delta=self._last_rotation_delta,
            last_rotation_kick_index=self._last_rotation_kick_index,
            last_rotation_kick=self._last_rotation_kick,
        ))
        return cleared

    def _clear_lines(self) -> int:
        full = [r for r in range(BOARD_ROWS) if all(self.grid[r])]
        for r in full:
            del self.grid[r]
            self.grid.insert(0, ['' for _ in range(BOARD_COLS)])
        return len(full)

    def _corner_occupied(self, row: int, col: int) -> bool:
        if col < 0 or col >= BOARD_COLS or row >= BOARD_ROWS:
            return True
        if row < 0:
            return False
        return bool(self.grid[row][col])

    def _classify_spin(self, ps: PieceState) -> SpinKind:
        if ps.piece != 'T' or self._last_successful_action != 'rotate':
            return SpinKind.NONE

        center_row = ps.row
        center_col = ps.col
        corners = (
            (center_row - 1, center_col - 1),
            (center_row - 1, center_col + 1),
            (center_row + 1, center_col - 1),
            (center_row + 1, center_col + 1),
        )
        occupied = sum(1 for row, col in corners if self._corner_occupied(row, col))
        if occupied < 3:
            return SpinKind.NONE

        front_corners_by_rot = {
            0: ((center_row - 1, center_col - 1), (center_row - 1, center_col + 1)),
            1: ((center_row - 1, center_col + 1), (center_row + 1, center_col + 1)),
            2: ((center_row + 1, center_col - 1), (center_row + 1, center_col + 1)),
            3: ((center_row - 1, center_col - 1), (center_row + 1, center_col - 1)),
        }
        front_occupied = sum(
            1 for row, col in front_corners_by_rot[ps.rot]
            if self._corner_occupied(row, col)
        )
        if front_occupied == 2:
            return SpinKind.FULL
        if self._last_rotation_delta == 2:
            return SpinKind.FULL
        if self._last_rotation_kick_index is not None and self._last_rotation_kick_index >= 4:
            return SpinKind.FULL
        return SpinKind.MINI

    # ------------------------------------------------------------------
    # Key actions — each returns True if the action succeeded
    # ------------------------------------------------------------------

    def move_left(self) -> bool:
        assert self.current is not None
        test = PieceState(self.current.piece, self.current.rot,
                          self.current.row, self.current.col - 1)
        if self._valid(test):
            self.current = test
            self._overlap_exempt &= set(test.cells())
            self._last_successful_action = 'move'
            return True
        return False

    def move_right(self) -> bool:
        assert self.current is not None
        test = PieceState(self.current.piece, self.current.rot,
                          self.current.row, self.current.col + 1)
        if self._valid(test):
            self.current = test
            self._overlap_exempt &= set(test.cells())
            self._last_successful_action = 'move'
            return True
        return False

    def rotate(self, delta: int) -> bool:
        """Rotate by delta ∈ {1, -1, 2}. Uses SRS kicks."""
        assert self.current is not None
        ps = self.current
        new_rot = (ps.rot + delta) % 4
        kicks = _get_kicks(ps.piece, ps.rot, new_rot)
        for kick_index, (dr, dc) in enumerate(kicks):
            test = PieceState(ps.piece, new_rot, ps.row + dr, ps.col + dc)
            if self._valid(test):
                self.current = test
                self._overlap_exempt &= set(test.cells())
                self._last_successful_action = 'rotate'
                self._last_rotation_delta = delta
                self._last_rotation_kick_index = kick_index
                self._last_rotation_kick = (dr, dc)
                return True
        return False

    def step_down(self) -> int:
        """Drop piece down one row if possible. Returns rows dropped."""
        assert self.current is not None
        test = PieceState(self.current.piece, self.current.rot,
                          self.current.row + 1, self.current.col)
        if self._valid(test):
            self.current = test
            self._overlap_exempt &= set(test.cells())
            return 1
        return 0

    def sonic_drop(self, sd_cell_adjust: int = 0) -> int:
        """Snap piece to the ghost row without locking. Returns rows dropped."""
        assert self.current is not None
        target = self._drop_row(self.current)
        dropped = target - self.current.row
        if dropped:
            self.current = PieceState(self.current.piece, self.current.rot,
                                      target, self.current.col)
            self._overlap_exempt &= set(self.current.cells())
            scored = max(0, dropped - sd_cell_adjust)
            self._current_soft_drop_cells += scored
            self.drop_score_points += scored
            self._last_successful_action = 'softDrop'
        return dropped

    def gravity_drop(self, max_cells: int | None = None) -> int:
        """Drop due to gravity without awarding drop points or changing spin state."""
        assert self.current is not None
        if max_cells is None:
            target = self._drop_row(self.current)
            dropped = target - self.current.row
            if dropped:
                self.current = PieceState(self.current.piece, self.current.rot,
                                          target, self.current.col)
                self._overlap_exempt &= set(self.current.cells())
            return dropped

        dropped = 0
        for _ in range(max(0, max_cells)):
            if not self.step_down():
                break
            dropped += 1
        return dropped

    def soft_drop(self) -> int:
        """Drop piece down one row. Returns rows dropped."""
        dropped = self.step_down()
        if dropped:
            self._current_soft_drop_cells += dropped
            self.drop_score_points += dropped
            self._last_successful_action = 'softDrop'
        return dropped

    def grounded(self) -> bool:
        """Return True if the current piece cannot fall farther."""
        assert self.current is not None
        test = PieceState(self.current.piece, self.current.rot,
                          self.current.row + 1, self.current.col)
        return not self._valid(test)

    def spawn_next(self) -> bool:
        """Spawn the next queued piece."""
        return self._spawn()

    def lock_current(self, spawn: bool = True) -> int:
        """Lock the active piece and spawn the next one.

        Returns lines cleared. Returns -1 on topout.
        """
        lines = self._lock()
        if not spawn:
            self.current = None
            return lines
        if not self._spawn():
            return -1
        return lines

    def hard_drop(self, spawn: bool = True, hd_cell_adjust: int = 0) -> int:
        """Snap to floor, lock, clear lines, spawn next.
        Returns lines cleared.  Returns -1 on topout."""
        assert self.current is not None
        target = self._drop_row(self.current)
        dropped = target - self.current.row
        self.current = PieceState(self.current.piece, self.current.rot,
                                  target, self.current.col)
        self._overlap_exempt &= set(self.current.cells())
        scored = max(0, dropped - hd_cell_adjust)
        self._current_hard_drop_cells += scored
        self.drop_score_points += scored * 2
        return self.lock_current(spawn=spawn)

    def do_hold(self) -> bool:
        """Hold current piece.  Returns False if hold already used this piece."""
        assert self.current is not None
        if self.hold_used:
            return False
        piece = self.current.piece
        if self.hold is None:
            self.hold = piece
            if not self._spawn():
                return False
        else:
            self.hold, piece = piece, self.hold
            self.current = PieceState(piece=piece, rot=0,
                                      row=SPAWN_ROW, col=SPAWN_COL)
            if not self._valid(self.current):
                return False
            self._last_successful_action = None
            self._current_soft_drop_cells = 0
            self._current_hard_drop_cells = 0
            self._last_rotation_delta = None
            self._last_rotation_kick_index = None
            self._last_rotation_kick = None
        self.hold_used = True
        return True

    def apply_key(self, key: str) -> None:
        """Apply a single keydown action by name."""
        if key == 'moveLeft':
            self.move_left()
        elif key == 'moveRight':
            self.move_right()
        elif key == 'rotateCW':
            self.rotate(1)
        elif key == 'rotateCCW':
            self.rotate(-1)
        elif key == 'rotate180':
            self.rotate(2)
        elif key == 'softDrop':
            self.soft_drop()
        elif key == 'hardDrop':
            self.hard_drop()
        elif key == 'hold':
            self.do_hold()

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def render(self, rows: int = 20) -> str:
        """Render the bottom `rows` visible rows as text."""
        start = BOARD_ROWS - rows
        ghost_cells: set[tuple[int, int]] = set()
        active_cells: set[tuple[int, int]] = set()
        if self.current:
            target = self._drop_row(self.current)
            ghost = PieceState(self.current.piece, self.current.rot,
                               target, self.current.col)
            ghost_cells = {(r, c) for r, c in ghost.cells() if r >= start}
            active_cells = {(r, c) for r, c in self.current.cells() if r >= start}

        lines = []
        for r in range(start, BOARD_ROWS):
            row_str = ''
            for c in range(BOARD_COLS):
                if (r, c) in active_cells:
                    row_str += self.current.piece  # type: ignore[union-attr]
                elif self.grid[r][c]:
                    row_str += self.grid[r][c]
                elif (r, c) in ghost_cells:
                    row_str += '.'
                else:
                    row_str += ' '
            lines.append(f'|{row_str}|')
        lines.append('+' + '-' * BOARD_COLS + '+')
        hold_str = f'hold={self.hold or "-"}'
        next_str = 'next=' + ''.join(self._queue[:5])
        lines.insert(0, f'{hold_str}  {next_str}')
        return '\n'.join(lines)
