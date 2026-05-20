from __future__ import annotations

from dataclasses import dataclass

from rich.text import Text
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Static

from .board import BOARD_COLS, BOARD_ROWS, VISIBLE_ROW, Board
from .replay import KeyEvent, Replay, load_ttr, summary
from .simulator import FrameState, ReplayTimeline
from .agent.input_planner import LegalLock, cached_legal_locks
from .agent.placer import cells_for
from .agent.cost import WESTL_HANDLING, HandlingProfile
from .agent.seed_play import SeedPlayConfig, build_seed_frames
from .agent.sprint import PLAYER_PREVIEW_PIECES, choose_agent_lock, visible_player_board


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
ROW_LABEL_STYLE = "#6f7a8a"
TUI_SPAWN_BUFFER_ROWS = 3


def rows_with_spawn_buffer(rows: int) -> int:
    clamped_rows = max(1, min(rows, BOARD_ROWS))
    visible_playfield_rows = BOARD_ROWS - VISIBLE_ROW
    if clamped_rows < visible_playfield_rows:
        return clamped_rows
    return min(BOARD_ROWS, max(clamped_rows, visible_playfield_rows + TUI_SPAWN_BUFFER_ROWS))


def board_window_start(rows: int) -> int:
    rows = max(1, min(rows, BOARD_ROWS))
    return max(0, BOARD_ROWS - rows)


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
        tuple(board._queue[:PLAYER_PREVIEW_PIECES]),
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
        lock = choose_agent_lock(board, beam_depth=2, beam_width=80)
        if lock is not None:
            return OptimalHint(lock)

        locks = cached_legal_locks(visible_player_board(board))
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
    rows = max(1, min(rows, BOARD_ROWS))
    start = board_window_start(rows)
    end = min(BOARD_ROWS, start + rows)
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
            if start <= cell[0] < end
        }

    output = Text()
    visible_rows = range(start, end)
    for row_index, row in enumerate(visible_rows):
        output.append(f"{row:>2} ", style=ROW_LABEL_STYLE)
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
        if row_index != len(visible_rows) - 1:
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


def format_seed_status_panel(
    config: SeedPlayConfig,
    state: FrameState,
    current: str,
    visible_rows: int,
    requested_rows: int,
) -> str:
    hold = "on" if config.allow_hold else "off"
    next_pieces = "".join(state.board._queue[:PLAYER_PREVIEW_PIECES]) or "-"
    return "\n".join((
        f"Seed     {config.seed}",
        f"Mode     {config.agent_mode}",
        f"Handling ARR={config.handling.arr:g} DAS={config.handling.das:g}",
        f"Hold     {hold} / {state.board.hold or '-'}",
        f"Current  {current}",
        f"Next     {next_pieces}",
        f"Preview  {PLAYER_PREVIEW_PIECES}",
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
        width: 30;
        padding: 0;
        border: round #3fb950;
        background: #0f141b;
        overflow-y: auto;
        overflow-x: hidden;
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
        width: auto;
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
        ("pagedown", "scroll_board_down", "Field down"),
        ("pageup", "scroll_board_up", "Field up"),
        ("home", "start", "Start"),
        ("end", "end", "End"),
    ]

    def __init__(self, path: str, rows: int = 20) -> None:
        super().__init__()
        self.path = path
        self.requested_rows = rows_with_spawn_buffer(rows)
        self.replay = load_ttr(path)
        self.timeline = ReplayTimeline(self.replay)
        self._optimal_cache: dict[tuple, OptimalHint] = {}

    def compose(self) -> ComposeResult:
        with Vertical(id="root"):
            yield Static("", id="header")
            with Horizontal(id="body"):
                with VerticalScroll(id="board-pane"):
                    yield Static("", id="board")
                with Vertical(id="side-pane"):
                    with Horizontal(id="top-panels"):
                        yield Static("", id="status")
                        yield Static("", id="legend")
                    with Horizontal(id="bottom-panels"):
                        yield Static("", id="inputs")
                        yield Static("", id="optimal")
            yield Static(
                "Left/Right frame  Up/Down lock  PgUp/PgDn field  Home/End jump  Q quit",
                id="footer",
            )

    def on_mount(self) -> None:
        self.query_one("#board-pane", VerticalScroll).border_title = "Field"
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

    def action_scroll_board_down(self) -> None:
        self.query_one("#board-pane", VerticalScroll).scroll_page_down(animate=False)

    def action_scroll_board_up(self) -> None:
        self.query_one("#board-pane", VerticalScroll).scroll_page_up(animate=False)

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
        self.call_after_refresh(self._scroll_board_to_bottom)

    def _scroll_board_to_bottom(self) -> None:
        self.query_one("#board-pane", VerticalScroll).scroll_end(animate=False, force=True)

    def _visible_rows(self) -> int:
        return max(1, min(self.requested_rows, BOARD_ROWS))


class SeedTimeline:
    def __init__(self, config: SeedPlayConfig) -> None:
        self.config = config
        self.states = build_seed_frames(config)
        self.index = 0
        self.lock_frames = self._find_lock_frames()

    def _find_lock_frames(self) -> list[int]:
        lock_frames: list[int] = []
        previous = self.states[0].board.pieces_placed if self.states else 0
        for state in self.states[1:]:
            placed = state.board.pieces_placed
            if placed != previous:
                lock_frames.append(state.frame)
            previous = placed
        return lock_frames

    @property
    def current(self) -> FrameState:
        return self.states[self.index]

    @property
    def total_frames(self) -> int:
        return self.states[-1].frame if self.states else 0

    def seek(self, frame: int) -> FrameState:
        if not self.states:
            raise ValueError("seed play has no frames")
        bounded = max(0, min(frame, len(self.states) - 1))
        self.index = bounded
        return self.current

    def next_frame(self) -> FrameState:
        return self.seek(self.current.frame + 1)

    def previous_frame(self) -> FrameState:
        return self.seek(self.current.frame - 1)

    def start(self) -> FrameState:
        return self.seek(0)

    def end(self) -> FrameState:
        return self.seek(len(self.states) - 1)

    def next_lock(self) -> FrameState:
        current_frame = self.current.frame
        for frame in self.lock_frames:
            if frame > current_frame:
                return self.seek(frame)
        return self.end()

    def previous_lock(self) -> FrameState:
        current_frame = self.current.frame
        for frame in reversed(self.lock_frames):
            if frame < current_frame:
                return self.seek(frame)
        return self.start()

    def recent_events(self, limit: int = 10) -> tuple[KeyEvent, ...]:
        recent: list[KeyEvent] = []
        for state in self.states[: self.index + 1]:
            recent.extend(state.events)
        recent.sort(key=lambda event: (event.frame, event.subframe))
        return tuple(reversed(recent[-limit:]))


class SeedTui(ReplayTui):
    def __init__(self, config: SeedPlayConfig, rows: int = 20) -> None:
        App.__init__(self)
        self.path = f"seed:{config.seed}"
        self.config = config
        self.requested_rows = rows_with_spawn_buffer(rows)
        self.timeline = SeedTimeline(config)
        self._optimal_cache: dict[tuple, OptimalHint] = {}

    def on_mount(self) -> None:
        self.query_one("#board-pane", VerticalScroll).border_title = "Field"
        self.query_one("#status", Static).border_title = "Seed"
        self.query_one("#legend", Static).border_title = "Blocks"
        self.query_one("#inputs", Static).border_title = "Recent Inputs"
        self.query_one("#optimal", Static).border_title = "Optimal Next Lock"
        self._refresh()

    def _optimal_hint(self, state: FrameState) -> OptimalHint:
        key = (
            _board_cache_key(state.board),
            self.config.agent_mode,
            self.config.beam_depth,
            self.config.beam_width,
            self.config.well_col,
            self.config.astar_budget,
            self.config.allow_hold,
            self.config.handling,
        )
        hint = self._optimal_cache.get(key)
        if hint is None:
            try:
                lock = choose_agent_lock(
                    state.board,
                    well_col=self.config.well_col,
                    mode=self.config.agent_mode,
                    beam_depth=self.config.beam_depth,
                    beam_width=self.config.beam_width,
                    allow_hold=self.config.allow_hold,
                    astar_budget=self.config.astar_budget,
                    handling=self.config.handling,
                )
                hint = OptimalHint(lock)
            except Exception as exc:  # pragma: no cover - defensive UI boundary
                hint = OptimalHint(None, str(exc))
            self._optimal_cache[key] = hint
        return hint

    def _refresh(self) -> None:
        state = self.timeline.current
        hint = self._optimal_hint(state)
        recent = self.timeline.recent_events(10)

        current = "-"
        if state.board.current is not None:
            piece = state.board.current
            current = f"{piece.piece} r={piece.rot} row={piece.row} col={piece.col}"

        rows = self._visible_rows()

        self.query_one("#header", Static).update(
            f"seed {self.config.seed}  agent {self.config.agent_mode}  "
            f"frame {state.frame}/{self.timeline.total_frames}  "
            f"pieces {state.board.pieces_placed}/{self.config.max_pieces}  "
            f"lines {state.board.lines_cleared}/40"
        )
        self.query_one("#status", Static).update(
            format_seed_status_panel(self.config, state, current, rows, self.requested_rows)
        )
        self.query_one("#legend", Static).update(format_legend_panel())
        self.query_one("#board", Static).update(render_board_with_optimal(state.board, hint.lock, rows))
        self.query_one("#inputs", Static).update(format_recent_inputs(recent))
        self.query_one("#optimal", Static).update(format_optimal_panel(hint))
        self.call_after_refresh(self._scroll_board_to_bottom)


def run_tui(path: str, rows: int = 20) -> int:
    ReplayTui(path, rows).run()
    return 0


def run_seed_tui(
    seed: int,
    *,
    rows: int = 20,
    queue_len: int = 360,
    max_pieces: int = 260,
    well_col: int = 9,
    agent_mode: str = "any",
    beam_depth: int = 1,
    beam_width: int = 40,
    astar_budget: int = 2000,
    allow_hold: bool = True,
    handling: HandlingProfile = WESTL_HANDLING,
) -> int:
    config = SeedPlayConfig(
        seed=seed,
        queue_len=queue_len,
        max_pieces=max_pieces,
        well_col=well_col,
        agent_mode=agent_mode,
        beam_depth=beam_depth,
        beam_width=beam_width,
        astar_budget=astar_budget,
        allow_hold=allow_hold,
        handling=handling,
    )
    SeedTui(config, rows).run()
    return 0
