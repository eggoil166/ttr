from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ttr.board import BOARD_COLS, BOARD_ROWS, Board

from ..cost import replay_inputs
from .runner import BlitzBot, BlitzBotConfig
from .patterns import PcRoute, load_pc_routes_json
from .policy import BlitzPolicy, load_blitz_policy_json


GridCell = str | None
GridRows = Sequence[Sequence[GridCell]]


@dataclass(frozen=True)
class BlitzVisibleSnapshot:
    grid: tuple[tuple[str, ...], ...]
    current: str | None
    hold: str | None
    preview: tuple[str, ...]
    next_queue_bag_index: int

    @classmethod
    def from_board(
        cls,
        board: Board,
        *,
        preview_pieces: int = 5,
    ) -> BlitzVisibleSnapshot:
        return cls(
            grid=tuple(tuple(cell for cell in row) for row in board.grid),
            current=board.current.piece if board.current is not None else None,
            hold=board.hold,
            preview=tuple(board._queue[:preview_pieces]),
            next_queue_bag_index=board.pieces_dealt % 7,
        )


@dataclass(frozen=True)
class BlitzLiveDecision:
    inputs: tuple[str, ...]
    source: str
    piece: str
    rot: int
    row: int
    col: int


def visible_snapshot(
    *,
    grid: GridRows,
    current: str | None,
    hold: str | None,
    preview: Sequence[str],
    next_queue_bag_index: int,
) -> BlitzVisibleSnapshot:
    return BlitzVisibleSnapshot(
        grid=_normalize_grid(grid),
        current=current,
        hold=hold,
        preview=tuple(preview),
        next_queue_bag_index=next_queue_bag_index,
    )


class BlitzLiveBot:
    """Primitive-state wrapper for the BLITZ policy.

    The caller supplies only player-visible state at each placement decision.
    The wrapper keeps an internal board mirror after returning inputs; if the
    next snapshot matches that mirror, route progress is preserved while newly
    revealed preview pieces are appended. If it does not match, the wrapper
    resynchronizes from the snapshot and the policy continues conservatively.
    """

    def __init__(
        self,
        *,
        routes: tuple[PcRoute, ...] = (),
        route_json: str | Path | None = None,
        policy: BlitzPolicy | None = None,
        policy_json: str | Path | None = None,
        config: BlitzBotConfig | None = None,
    ) -> None:
        if route_json is not None:
            routes = load_pc_routes_json(route_json) + routes
        if policy_json is not None:
            policy = load_blitz_policy_json(policy_json)
        self.config = config or BlitzBotConfig()
        self.policy = BlitzBot(pc_routes=routes, policy=policy, config=self.config)
        self._board: Board | None = None

    @classmethod
    def from_route_json(
        cls,
        path: str | Path,
        *,
        config: BlitzBotConfig | None = None,
    ) -> BlitzLiveBot:
        return cls(route_json=path, config=config)

    @classmethod
    def from_policy_json(
        cls,
        path: str | Path,
        *,
        config: BlitzBotConfig | None = None,
    ) -> BlitzLiveBot:
        return cls(policy_json=path, config=config)

    @property
    def unsupported_pc_boundaries(self):
        return tuple(self.policy.unsupported_pc_boundaries)

    def choose(self, snapshot: BlitzVisibleSnapshot) -> BlitzLiveDecision | None:
        board = self._sync_board(snapshot)
        decision = self.policy.choose(board)
        if decision is None:
            return None
        self._board = replay_inputs(
            board,
            decision.inputs,
            handling=self.config.handling,
        )
        piece, rot, row, col = decision.lock.final_state
        return BlitzLiveDecision(
            inputs=decision.inputs,
            source=decision.source,
            piece=piece,
            rot=rot,
            row=row,
            col=col,
        )

    def choose_inputs(self, snapshot: BlitzVisibleSnapshot) -> tuple[str, ...] | None:
        decision = self.choose(snapshot)
        return None if decision is None else decision.inputs

    def reset(self) -> None:
        self._board = None
        self.policy.active_pc_route = None
        self.policy.active_family_prefix_locks = ()

    def _sync_board(self, snapshot: BlitzVisibleSnapshot) -> Board:
        snapshot = BlitzVisibleSnapshot(
            grid=_normalize_grid(snapshot.grid),
            current=snapshot.current,
            hold=snapshot.hold,
            preview=tuple(snapshot.preview[: self.config.preview_pieces]),
            next_queue_bag_index=snapshot.next_queue_bag_index % 7,
        )
        if self._board is not None and _board_matches_snapshot(self._board, snapshot):
            self._board._queue = list(snapshot.preview)
            self._board.pieces_dealt = snapshot.next_queue_bag_index
            return self._board

        self.policy.active_pc_route = None
        self.policy.active_family_prefix_locks = ()
        self._board = _board_from_snapshot(snapshot)
        return self._board


def _normalize_grid(grid: GridRows) -> tuple[tuple[str, ...], ...]:
    rows = [tuple(_normalize_cell(cell) for cell in row) for row in grid]
    if len(rows) == 20:
        rows = [tuple("" for _ in range(BOARD_COLS)) for _ in range(20)] + rows
    if len(rows) != BOARD_ROWS:
        raise ValueError("grid must contain 20 visible rows or 40 full buffer rows")
    if any(len(row) != BOARD_COLS for row in rows):
        raise ValueError("each grid row must contain 10 cells")
    return tuple(rows)


def _normalize_cell(cell: GridCell) -> str:
    if cell is None or cell == ".":
        return ""
    return cell


def _board_from_snapshot(snapshot: BlitzVisibleSnapshot) -> Board:
    if snapshot.current is None:
        board = Board([])
        board._queue = list(snapshot.preview)
        board.grid = [list(row) for row in snapshot.grid]
        board.hold = snapshot.hold
        board.pieces_dealt = snapshot.next_queue_bag_index
        return board
    queue = [snapshot.current, *snapshot.preview]
    board = Board(queue)
    board.grid = [list(row) for row in snapshot.grid]
    board.hold = snapshot.hold
    board.pieces_dealt = snapshot.next_queue_bag_index
    return board


def _board_matches_snapshot(board: Board, snapshot: BlitzVisibleSnapshot) -> bool:
    if tuple(tuple(cell for cell in row) for row in board.grid) != snapshot.grid:
        return False
    current = board.current.piece if board.current is not None else None
    if current != snapshot.current or board.hold != snapshot.hold:
        return False
    if board.pieces_dealt % 7 != snapshot.next_queue_bag_index % 7:
        return False
    board_preview = tuple(board._queue[: len(snapshot.preview)])
    return snapshot.preview[: len(board_preview)] == board_preview
