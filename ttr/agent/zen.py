from __future__ import annotations

from dataclasses import dataclass

from ttr.board import Board

from .input_planner import LegalLock
from .search import beam_search_baseline


@dataclass(frozen=True)
class PlacementRecord:
    piece: str
    final_rot: int
    final_row: int
    final_col: int
    inputs: tuple[str, ...]
    kappa: int
    frames: int
    lines_cleared: int
    used_hold: bool
    total_lines: int


class ZenSession:
    def __init__(self, queue: list[str], *, well_col: int = 9) -> None:
        self.board = Board(queue)
        self.well_col = well_col

    def step(self) -> PlacementRecord | None:
        lock = beam_search_baseline(self.board, well_col=self.well_col)
        if lock is None:
            return None
        self.board = lock.board
        return _record(lock)

    def run(self, max_pieces: int = 100) -> list[PlacementRecord]:
        records: list[PlacementRecord] = []
        for _ in range(max_pieces):
            rec = self.step()
            if rec is None:
                break
            records.append(rec)
        return records


def _record(lock: LegalLock) -> PlacementRecord:
    return PlacementRecord(
        piece=lock.piece,
        final_rot=lock.final_rot,
        final_row=lock.final_row,
        final_col=lock.final_col,
        inputs=lock.input_sequence,
        kappa=lock.kappa,
        frames=lock.frames,
        lines_cleared=lock.lines_cleared,
        used_hold=lock.used_hold,
        total_lines=lock.board.lines_cleared,
    )
