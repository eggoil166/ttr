from __future__ import annotations

import unittest

from rich.text import Text

from ttr.board import Board
from ttr.replay import Handling, KeyEvent, Replay
from ttr.tui import (
    CELL_GLYPH,
    EMPTY_GLYPH,
    OPTIMAL_GLYPH,
    choose_optimal_lock,
    format_legend_panel,
    recent_keydowns,
    render_board_with_optimal,
)


class TuiRenderingTests(unittest.TestCase):
    def test_colored_board_renderer_returns_rich_text_blocks(self) -> None:
        board = Board(["I", "T", "O", "S"])
        hint = choose_optimal_lock(board)
        rendered = render_board_with_optimal(board, hint.lock, rows=22)

        self.assertIsInstance(rendered, Text)
        self.assertIn(CELL_GLYPH, rendered.plain)
        self.assertIn(EMPTY_GLYPH, rendered.plain)
        self.assertIn(OPTIMAL_GLYPH, rendered.plain)
        self.assertTrue(rendered.spans)

    def test_bottom_row_keeps_all_right_edge_cells_after_lock(self) -> None:
        board = Board(["I", "T", "O", "S"])
        board.hard_drop()
        rendered = render_board_with_optimal(board, None, rows=1)
        bottom_row = rendered.plain.splitlines()[0]

        self.assertEqual(len(bottom_row), 20)
        self.assertTrue(bottom_row.endswith(EMPTY_GLYPH * 3))

    def test_legend_uses_rich_color_spans(self) -> None:
        legend = format_legend_panel()

        self.assertIsInstance(legend, Text)
        self.assertIn("Active", legend.plain)
        self.assertIn("Optimal", legend.plain)
        self.assertIn(CELL_GLYPH, legend.plain)
        self.assertIn(OPTIMAL_GLYPH, legend.plain)
        self.assertTrue(legend.spans)

    def test_recent_inputs_are_newest_first_and_limited(self) -> None:
        replay = Replay(
            replay_id="test",
            gamemode="40l",
            timestamp="",
            username="",
            seed=1,
            handling=Handling(0, 10, 0, 41, True, False, False, "tap", "tap"),
            total_frames=20,
            key_events=[
                KeyEvent(frame=index, subframe=0, type="keydown", key=f"key{index}")
                for index in range(12)
            ],
            garbage_events=[],
            pieces_placed=0,
            lines_cleared=0,
            clear_stats={},
            final_time_ms=0,
            inputs=12,
            allow_180=True,
            spin_bonuses="T-spins",
            nolockout=True,
            pro=False,
            stride=False,
            no_szo=False,
        )

        events = recent_keydowns(replay, frame=20, limit=10)

        self.assertEqual(len(events), 10)
        self.assertEqual(events[0].key, "key11")
        self.assertEqual(events[-1].key, "key2")


if __name__ == "__main__":
    unittest.main()
