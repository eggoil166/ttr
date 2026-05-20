from __future__ import annotations

from dataclasses import dataclass

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from .board import BOARD_COLS, BOARD_ROWS, Board
from .replay import KeyEvent, Replay, load_ttr, summary
from .simulator import FrameState, ReplayTimeline
from .agent.input_planner import LegalLock, cached_legal_locks
from .agent.search import beam_search_40l_any
from .agent.placer import cells_for


KEY_LABELS = {
    "moveLeft": "L",
    "moveRight": "R",
    "rotateCW": "CW",
    "rotateCCW": "CCW",
    "rotate180": "180",
    "softDrop": "SD",
    "hardDrop": "HD",
    "hold": "HOLD",
}

PIECE_STYLES = {
    "I": "bold #42d9f5",
    "O": "bold #f6d449",
    "T": "bold #a56bff",
    "S": "bold #59d66d",
    "Z": "bold #ef5b5b",
    "J": "bold #5f8df7",
    "L": "bold #f29a4a",
    "X": "bold #798194",
}

CELL_GLYPH = "██"
OPTIMAL_GLYPH = "▓▓"
EMPTY_GLYPH = ".."
ACTIVE_STYLE = "bold #f4f7fb"
OPTIMAL_STYLE = "bold #e7ff5a"
EMPTY_STYLE = "#303846"


@dataclass(frozen=True)
class OptimalHint:
    lock: LegalLock | None
    error: str | None = None


def _board_cache_key(board: Board) -> tuple:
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
        current,
        board.hold,
        board.hold_used,
        tuple(board._queue[:16]),
        board.lines_cleared,
        board.pieces_placed,
    )


def choose_optimal_lock(board: Board) -> OptimalHint:
    """Return the current best next lock for the TUI overlay.

    This is a receding-horizon hint, not a proof of global optimality. The
    primary policy is the current 40L any-clear beam search because it matches
    the project metric better than the stricter quad-only search on arbitrary
    replay boards. If the beam cannot produce a lock, fall back to the best
    immediate legal lock so the panel remains useful on unusual states.
    """
    if board.current is None:
        return OptimalHint(None)

    try:
        lock = beam_search_40l_any(board, depth=2, width=80)
        if lock is not None:
            return OptimalHint(lock)

        locks = cached_legal_locks(board)
        if not locks:
            return OptimalHint(None, "no legal locks")
        locks.sort(key=lambda item: (-item.lines_cleared, item.kappa, item.frames, item.final_state))
        return OptimalHint(locks[0])
    except Exception as exc:  # pragma: no cover - defensive UI boundary
        return OptimalHint(None, str(exc))


def format_input_sequence(inputs: tuple[str, ...], *, empty: str = "-") -> str:
    if not inputs:
        return empty
    return " ".join(KEY_LABELS.get(key, key) for key in inputs)


def recent_keydowns(replay: Replay, frame: int, limit: int = 10) -> tuple[KeyEvent, ...]:
    events = [
        event for event in replay.key_events
        if event.type == "keydown" and event.frame <= frame
    ]
    events.sort(key=lambda event: (event.frame, event.subframe))
    return tuple(reversed(events[-limit:]))


def format_recent_inputs(events: tuple[KeyEvent, ...]) -> str:
    if not events:
        return "-"
    return "\n".join(
        f"{event.frame:>5}.{event.subframe:g}  {KEY_LABELS.get(event.key, event.key)}"
        for event in events
    )


def render_board_with_optimal(board: Board, optimal: LegalLock | None, rows: int = 20) -> Text:
    start = max(0, BOARD_ROWS - rows)
    active_cells = set(board.current.cells()) if board.current is not None else set()
    optimal_cells = set()
    if optimal is not None:
        optimal_cells = {
            cell for cell in cells_for(
                optimal.piece,
                optimal.final_rot,
                optimal.final_row,
                optimal.final_col,
            )
            if start <= cell[0] < BOARD_ROWS
        }

    output = Text()
    for row_index, row in enumerate(range(start, BOARD_ROWS)):
        for col in range(BOARD_COLS):
            cell = (row, col)
            if cell in active_cells and board.current is not None:
                output.append(CELL_GLYPH, style=ACTIVE_STYLE)
            elif board.grid[row][col]:
                output.append(CELL_GLYPH, style=PIECE_STYLES.get(board.grid[row][col], PIECE_STYLES["X"]))
            elif cell in optimal_cells:
                output.append(OPTIMAL_GLYPH, style=OPTIMAL_STYLE)
            else:
                output.append(EMPTY_GLYPH, style=EMPTY_STYLE)
        if row_index != rows - 1:
            output.append("\n")

    return output


def format_optimal_panel(hint: OptimalHint) -> str:
    lock = hint.lock
    if lock is None:
        detail = hint.error or "unavailable"
        return f"Optimal\n{detail}"

    hold = " yes" if lock.used_hold else " no"
    return "\n".join((
        "Optimal",
        f"piece      {lock.piece}",
        f"placement  r={lock.final_rot} row={lock.final_row} col={lock.final_col}",
        f"clears     {lock.lines_cleared}",
        f"hold       {hold}",
        f"keys       {lock.kappa}",
        f"frames     {lock.frames}",
        "",
        "Inputs",
        format_input_sequence(lock.input_sequence),
    ))


def format_status_panel(
    replay: Replay,
    state: FrameState,
    current: str,
    visible_rows: int,
    requested_rows: int,
) -> str:
    return "\n".join((
        f"Player   {replay.username}",
        f"Time     {replay.final_time_ms / 1000:.3f}s",
        f"Inputs   {replay.inputs}",
        f"Seed     {replay.seed}",
        f"Hold     {state.board.hold or '-'}",
        f"Current  {current}",
        f"Rows     {visible_rows}/{requested_rows}",
    ))


def format_legend_panel() -> Text:
    legend = Text()
    legend.append("Active   ")
    legend.append(CELL_GLYPH, style=ACTIVE_STYLE)
    legend.append("   Optimal ")
    legend.append(OPTIMAL_GLYPH, style=OPTIMAL_STYLE)
    legend.append("\n")
    for piece in ("I", "O", "T", "S", "Z", "J", "L"):
        legend.append(f"{piece}        ")
        legend.append(CELL_GLYPH, style=PIECE_STYLES[piece])
        if piece in ("O", "S", "J"):
            legend.append("\n")
        else:
            legend.append("   ")
    return legend


class ReplayTui(App[None]):
    CSS = """
    Screen {
        background: #0d1117;
        color: #d8dee9;
        overflow: hidden;
    }

    #root {
        height: 100%;
        overflow: hidden;
    }

    #header {
        height: auto;
        padding: 0 1;
        background: #161b22;
        color: #f0f6fc;
        text-style: bold;
    }

    #body {
        height: 1fr;
        overflow: hidden;
        padding: 1;
    }

    #board-pane {
        width: 24;
        padding: 0;
        border: round #3fb950;
        background: #0f141b;
        overflow: hidden;
    }

    #side-pane {
        width: 1fr;
        overflow: hidden;
    }

    #top-panels {
        height: 9;
        overflow: hidden;
    }

    #bottom-panels {
        height: 1fr;
        overflow: hidden;
    }

    #status {
        width: 1fr;
        margin-left: 1;
        padding: 0 1;
        border: round #58a6ff;
        background: #0f141b;
    }

    #legend {
        width: 34;
        margin-left: 1;
        padding: 0 1;
        border: round #8957e5;
        background: #0f141b;
    }

    #inputs {
        width: 34;
        margin-left: 1;
        padding: 0 1;
        border: round #f2cc60;
        background: #0f141b;
    }

    #optimal {
        width: 1fr;
        margin-left: 1;
        padding: 0 1;
        border: round #e7ff5a;
        background: #0f141b;
    }

    #board {
        color: #e9edf5;
    }

    #footer {
        height: 1;
        padding: 0 1;
        background: #161b22;
        color: #8b949e;
    }
    """

    BINDINGS = [
        ("q", "quit", "Quit"),
        ("right", "next_frame", "Next frame"),
        ("left", "previous_frame", "Previous frame"),
        ("down", "next_lock", "Next lock"),
        ("up", "previous_lock", "Previous lock"),
        ("home", "start", "Start"),
        ("end", "end", "End"),
    ]

    def __init__(self, path: str, rows: int = 20) -> None:
        super().__init__()
        self.path = path
        self.requested_rows = max(1, min(rows, BOARD_ROWS))
        self.replay = load_ttr(path)
        self.timeline = ReplayTimeline(self.replay)
        self._optimal_cache: dict[tuple, OptimalHint] = {}

    def compose(self) -> ComposeResult:
        with Vertical(id="root"):
            yield Static("", id="header")
            with Horizontal(id="body"):
                with Vertical(id="board-pane"):
                    yield Static("", id="board")
                with Vertical(id="side-pane"):
                    with Horizontal(id="top-panels"):
                        yield Static("", id="status")
                        yield Static("", id="legend")
                    with Horizontal(id="bottom-panels"):
                        yield Static("", id="inputs")
                        yield Static("", id="optimal")
            yield Static(
                "Left/Right frame  Up/Down lock  Home/End jump  Q quit",
                id="footer",
            )

    def on_mount(self) -> None:
        self.query_one("#board-pane", Vertical).border_title = "Field"
        self.query_one("#status", Static).border_title = "Replay"
        self.query_one("#legend", Static).border_title = "Blocks"
        self.query_one("#inputs", Static).border_title = "Recent Inputs"
        self.query_one("#optimal", Static).border_title = "Optimal Next Lock"
        self._refresh()

    def on_resize(self) -> None:
        self._refresh()

    def action_next_frame(self) -> None:
        self.timeline.next_frame()
        self._refresh()

    def action_previous_frame(self) -> None:
        self.timeline.previous_frame()
        self._refresh()

    def action_next_lock(self) -> None:
        self.timeline.next_lock()
        self._refresh()

    def action_previous_lock(self) -> None:
        self.timeline.previous_lock()
        self._refresh()

    def action_start(self) -> None:
        self.timeline.start()
        self._refresh()

    def action_end(self) -> None:
        self.timeline.end()
        self._refresh()

    def _optimal_hint(self, state: FrameState) -> OptimalHint:
        key = _board_cache_key(state.board)
        hint = self._optimal_cache.get(key)
        if hint is None:
            hint = choose_optimal_lock(state.board)
            self._optimal_cache[key] = hint
        return hint

    def _refresh(self) -> None:
        state = self.timeline.current
        hint = self._optimal_hint(state)
        recent = recent_keydowns(self.replay, state.frame, 10)

        current = "-"
        if state.board.current is not None:
            piece = state.board.current
            current = f"{piece.piece} r={piece.rot} row={piece.row} col={piece.col}"

        rows = self._visible_rows()

        self.query_one("#header", Static).update(
            f"{self.replay.replay_id}  {self.replay.gamemode}  "
            f"frame {state.frame}/{self.replay.total_frames}  "
            f"pieces {state.board.pieces_placed}/{self.replay.pieces_placed}  "
            f"lines {state.board.lines_cleared}/{self.replay.lines_cleared}"
        )
        self.query_one("#status", Static).update(format_status_panel(self.replay, state, current, rows, self.requested_rows))
        self.query_one("#legend", Static).update(format_legend_panel())
        self.query_one("#board", Static).update(render_board_with_optimal(state.board, hint.lock, rows))
        self.query_one("#inputs", Static).update(format_recent_inputs(recent))
        self.query_one("#optimal", Static).update(format_optimal_panel(hint))

    def _visible_rows(self) -> int:
        # Header/footer consume two rows and the board renderer appends a floor
        # line. Keeping the board inside this budget preserves the old
        # no-scroll inspector feel even when the CLI default asks for 40 rows.
        available = max(4, self.size.height - 6)
        return max(1, min(self.requested_rows, BOARD_ROWS, available))


def run_tui(path: str, rows: int = 20) -> int:
    ReplayTui(path, rows).run()
    return 0
