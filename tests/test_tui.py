from __future__ import annotations

import unittest

from rich.text import Text

from ttr.board import Board
from ttr.agent.seed_play import SeedPlayConfig
from ttr.replay import Handling, KeyEvent, Replay
from ttr.tui import (
    CELL_GLYPH,
    EMPTY_GLYPH,
    OPTIMAL_GLYPH,
    board_window_start,
    choose_optimal_lock,
    format_legend_panel,
    recent_keydowns,
    render_board_with_optimal,
    rows_with_spawn_buffer,
    SeedTimeline,
    SeedTui,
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

        self.assertEqual(len(bottom_row), 23)
        self.assertTrue(bottom_row.startswith("39 "))
        self.assertTrue(bottom_row.endswith(EMPTY_GLYPH * 3))

    def test_spawn_buffer_rows_show_full_spawn_piece(self) -> None:
        board = Board(["O", "T", "I", "S"])
        rows = rows_with_spawn_buffer(20)
        rendered = render_board_with_optimal(board, None, rows=rows)

        self.assertEqual(rows, 23)
        self.assertEqual(rendered.plain.count(CELL_GLYPH), 4)

    def test_tight_playfield_request_uses_spawn_buffer_and_keeps_bottom_row(self) -> None:
        board = Board(["O", "T", "I", "S"])
        rows = rows_with_spawn_buffer(20)
        rendered = render_board_with_optimal(board, None, rows=rows)
        rendered_rows = rendered.plain.splitlines()

        self.assertEqual(board_window_start(rows), 17)
        self.assertEqual(len(rendered_rows), 23)
        self.assertTrue(rendered_rows[-1].startswith("39 "))
        self.assertEqual(rendered.plain.count(CELL_GLYPH), 4)

    def test_spawn_buffer_does_not_expand_small_row_counts(self) -> None:
        self.assertEqual(rows_with_spawn_buffer(1), 1)
        self.assertEqual(rows_with_spawn_buffer(19), 19)
        self.assertEqual(rows_with_spawn_buffer(20), 23)
        self.assertEqual(rows_with_spawn_buffer(40), 40)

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

    def test_seed_timeline_supports_replay_tui_navigation_shape(self) -> None:
        config = SeedPlayConfig(seed=12345, queue_len=80, max_pieces=3, beam_width=10)
        timeline = SeedTimeline(config)

        self.assertEqual(timeline.current.frame, 0)
        self.assertEqual(timeline.end().board.pieces_placed, 3)
        self.assertTrue(timeline.recent_events(10))
        self.assertEqual(timeline.start().frame, 0)
        self.assertGreaterEqual(len(timeline.lock_frames), 1)

    def test_seed_tui_uses_replay_layout_widgets(self) -> None:
        config = SeedPlayConfig(seed=12345, queue_len=80, max_pieces=1, beam_width=10)
        app = SeedTui(config, rows=20)

        self.assertEqual(app.requested_rows, rows_with_spawn_buffer(20))
        self.assertEqual(app.timeline.total_frames, 1)


if __name__ == "__main__":
    unittest.main()
