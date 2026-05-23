from __future__ import annotations

import unittest
from pathlib import Path

from ttr.replay import load_ttr
from ttr.simulator import ReplayTimeline, simulate


SAMPLE = Path("data") / "40l" / "b08e3ee0e89b.ttr"
WORLD_RECORD = Path("data") / "40l" / "0266e1db49f5.ttr"


def board_signature(board):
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
        board.pieces_placed,
        board.lines_cleared,
        tuple(board.lock_history),
        tuple(getattr(board, "_queue", [])[:20]),
    )


class ReplayTimelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.replay = load_ttr(SAMPLE)

    def test_seek_backward_preserves_cached_board_state(self) -> None:
        timeline = ReplayTimeline(self.replay)
        frame = min(500, self.replay.total_frames)

        first = board_signature(timeline.seek(frame).board)
        timeline.end()
        second = board_signature(timeline.seek(frame).board)

        self.assertEqual(first, second)

    def test_final_cached_frame_matches_full_simulation_totals(self) -> None:
        timeline = ReplayTimeline(self.replay)
        cached = timeline.end().board
        simulated = simulate(self.replay)

        self.assertEqual(cached.pieces_placed, simulated.pieces_placed)
        self.assertEqual(cached.lines_cleared, simulated.lines_cleared)
        self.assertEqual(cached.lock_history, simulated.lock_history)

    def test_full_simulation_matches_replay_totals(self) -> None:
        simulated = simulate(self.replay)

        self.assertEqual(simulated.pieces_placed, self.replay.pieces_placed)
        self.assertEqual(simulated.lines_cleared, self.replay.lines_cleared)

    def test_world_record_replay_matches_replay_totals_and_clear_mix(self) -> None:
        replay = load_ttr(WORLD_RECORD)
        simulated = simulate(replay)
        clear_counts = {lines: 0 for lines in range(5)}
        for *_, lines in simulated.lock_history:
            clear_counts[lines] = clear_counts.get(lines, 0) + 1

        self.assertEqual(simulated.pieces_placed, replay.pieces_placed)
        self.assertEqual(simulated.lines_cleared, replay.lines_cleared)
        self.assertEqual(clear_counts[1], replay.clear_stats["singles"])
        self.assertEqual(clear_counts[2], replay.clear_stats["doubles"])
        self.assertEqual(clear_counts[3], replay.clear_stats["triples"])
        self.assertEqual(clear_counts[4], replay.clear_stats["quads"])

    def test_piece_lock_jumps_land_on_lock_change_frames(self) -> None:
        timeline = ReplayTimeline(self.replay)

        self.assertGreater(len(timeline.lock_frames), 0)
        for lock_frame in timeline.lock_frames[:10]:
            previous = timeline.seek(lock_frame - 1).board.pieces_placed
            current = timeline.seek(lock_frame).board.pieces_placed
            self.assertGreater(current, previous)

        timeline.start()
        first_lock = timeline.next_lock()
        self.assertIn(first_lock.frame, timeline.lock_frames)
        second_lock = timeline.next_lock()
        timeline.previous_lock()
        self.assertEqual(timeline.current.frame, first_lock.frame)
        self.assertIn(second_lock.frame, timeline.lock_frames)


if __name__ == "__main__":
    unittest.main()
