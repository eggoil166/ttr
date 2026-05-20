from __future__ import annotations

from dataclasses import dataclass

from ttr.board import Board

from .cost import DEFAULT_HANDLING, HandlingProfile, replay_inputs
from .heuristic import HeuristicWeights, OPTIMIZED_40L_WEIGHTS
from .input_planner import LegalLock
from .search import astar_40l_quad, beam_search_40l_any, beam_search_baseline
from .zen import PlacementRecord


PLAYER_PREVIEW_PIECES = 5


@dataclass(frozen=True)
class SprintResult:
    lines_cleared: int
    pieces_placed: int
    total_kappa: int
    total_frames: int
    records: tuple[PlacementRecord, ...]
    completed: bool


def visible_player_board(board: Board, preview_pieces: int = PLAYER_PREVIEW_PIECES) -> Board:
    """Clone `board` with only the next pieces a player can see."""
    from .cost import clone_board

    clone = clone_board(board)
    clone._queue = clone._queue[:preview_pieces]
    return clone


def choose_agent_lock(
    board: Board,
    *,
    well_col: int = 9,
    weights: HeuristicWeights = OPTIMIZED_40L_WEIGHTS,
    beam_depth: int = 1,
    beam_width: int = 40,
    allow_hold: bool = True,
    mode: str = "any",
    astar_budget: int = 2000,
    preview_pieces: int = PLAYER_PREVIEW_PIECES,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> LegalLock | None:
    visible = visible_player_board(board, preview_pieces)
    if mode == "quad":
        lock = astar_40l_quad(
            visible,
            well_col=well_col,
            max_expansions=astar_budget,
            weights=weights,
            allow_hold=allow_hold,
            handling=handling,
        )
        if lock is None:
            lock = beam_search_baseline(
                visible,
                well_col=well_col,
                depth=beam_depth,
                width=beam_width,
                weights=weights,
                allow_hold=allow_hold,
                handling=handling,
            )
        return lock if isinstance(lock, LegalLock) else None
    return beam_search_40l_any(
        visible,
        depth=beam_depth,
        width=beam_width,
        allow_hold=allow_hold,
        handling=handling,
    )


def apply_agent_lock(board: Board, lock: LegalLock) -> tuple[Board, PlacementRecord]:
    next_board = replay_inputs(board, lock.input_sequence)
    if not next_board.lock_history:
        raise ValueError("agent input sequence did not lock a piece")
    piece, rot, row, col, cleared = next_board.lock_history[-1]
    return next_board, PlacementRecord(
        piece=piece,
        final_rot=rot,
        final_row=row,
        final_col=col,
        inputs=lock.input_sequence,
        kappa=lock.kappa,
        frames=lock.frames,
        lines_cleared=cleared,
        used_hold="hold" in lock.input_sequence,
        total_lines=next_board.lines_cleared,
    )


class SprintSession:
    def __init__(
        self,
        queue: list[str],
        *,
        well_col: int = 9,
        weights: HeuristicWeights = OPTIMIZED_40L_WEIGHTS,
        beam_depth: int = 1,
        beam_width: int = 40,
        allow_hold: bool = True,
        mode: str = "any",
        preview_pieces: int = PLAYER_PREVIEW_PIECES,
        handling: HandlingProfile = DEFAULT_HANDLING,
    ) -> None:
        self.board = Board(queue)
        self.well_col = well_col
        self.weights = weights
        self.beam_depth = beam_depth
        self.beam_width = beam_width
        self.allow_hold = allow_hold
        self.mode = mode
        self.preview_pieces = preview_pieces
        self.handling = handling

    def run(self, *, max_pieces: int = 220, astar_budget: int = 2000) -> SprintResult:
        records: list[PlacementRecord] = []
        while self.board.current is not None and self.board.lines_cleared < 40:
            if len(records) >= max_pieces:
                break
            lock = choose_agent_lock(
                self.board,
                well_col=self.well_col,
                weights=self.weights,
                beam_depth=self.beam_depth,
                beam_width=self.beam_width,
                allow_hold=self.allow_hold,
                mode=self.mode,
                astar_budget=astar_budget,
                preview_pieces=self.preview_pieces,
                handling=self.handling,
            )
            if lock is None:
                break
            self.board, record = apply_agent_lock(self.board, lock)
            records.append(record)
        return SprintResult(
            lines_cleared=self.board.lines_cleared,
            pieces_placed=self.board.pieces_placed,
            total_kappa=sum(r.kappa for r in records),
            total_frames=sum(r.frames for r in records),
            records=tuple(records),
            completed=self.board.lines_cleared >= 40,
        )
