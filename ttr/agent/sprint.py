from __future__ import annotations

from dataclasses import dataclass

from ttr.board import Board

from .heuristic import HeuristicWeights, OPTIMIZED_40L_WEIGHTS
from .search import astar_40l_quad, beam_search_40l_any, beam_search_baseline
from .zen import PlacementRecord, _record


@dataclass(frozen=True)
class SprintResult:
    lines_cleared: int
    pieces_placed: int
    total_kappa: int
    total_frames: int
    records: tuple[PlacementRecord, ...]
    completed: bool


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
    ) -> None:
        self.board = Board(queue)
        self.well_col = well_col
        self.weights = weights
        self.beam_depth = beam_depth
        self.beam_width = beam_width
        self.allow_hold = allow_hold
        self.mode = mode

    def run(self, *, max_pieces: int = 220, astar_budget: int = 2000) -> SprintResult:
        records: list[PlacementRecord] = []
        while self.board.current is not None and self.board.lines_cleared < 40:
            if len(records) >= max_pieces:
                break
            if self.mode == "quad":
                lock = astar_40l_quad(
                    self.board,
                    well_col=self.well_col,
                    max_expansions=astar_budget,
                    weights=self.weights,
                    allow_hold=self.allow_hold,
                )
                if lock is None:
                    lock = beam_search_baseline(
                        self.board,
                        well_col=self.well_col,
                        depth=self.beam_depth,
                        width=self.beam_width,
                        weights=self.weights,
                        allow_hold=self.allow_hold,
                    )
            else:
                lock = beam_search_40l_any(
                    self.board,
                    depth=self.beam_depth,
                    width=self.beam_width,
                    allow_hold=self.allow_hold,
                )
            if lock is None:
                break
            self.board = lock.board
            records.append(_record(lock))
        return SprintResult(
            lines_cleared=self.board.lines_cleared,
            pieces_placed=self.board.pieces_placed,
            total_kappa=sum(r.kappa for r in records),
            total_frames=sum(r.frames for r in records),
            records=tuple(records),
            completed=self.board.lines_cleared >= 40,
        )
