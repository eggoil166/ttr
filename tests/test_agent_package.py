from __future__ import annotations

import unittest
from importlib import import_module
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO

from ttr.cli import play_seed
from ttr.agent import astar_40l_quad, legal_locks
from ttr.agent.blitz import BlitzScoreState, SpinKind, score_board_locks, score_lock
from ttr.agent.cost import HandlingProfile, frame_cost, keypress_cost, replay_inputs
from ttr.agent.experiment import VariantSummary
from ttr.agent.heuristic import quad_ready_rows
from ttr.agent.forty_l import SprintSession as FortyLineSprintSession
from ttr.agent.sprint import SprintSession, choose_agent_lock
from ttr.agent.seed_play import SeedPlayConfig, build_seed_frames
from ttr.board import Board
from ttr.prng import generate_sequence
from ttr.replay import load_ttr
from ttr.simulator import simulate


def _ready_quad_board() -> Board:
    board = Board(["I", "T", "O", "S", "Z", "J", "L"])
    for row in range(36, 40):
        for col in range(9):
            board.grid[row][col] = "X"
    return board


class AgentPackageTests(unittest.TestCase):
    def test_agent_mode_subpackages_expose_expected_entry_points(self) -> None:
        forty_l = import_module("ttr.agent.40l")

        self.assertIs(forty_l.SprintSession, SprintSession)
        self.assertIs(FortyLineSprintSession, SprintSession)
        self.assertIs(forty_l.astar_40l_quad, astar_40l_quad)

        state, scored = score_lock(
            BlitzScoreState(),
            lines_cleared=2,
            spin_kind=SpinKind.FULL,
            hard_drop_cells=3,
        )

        self.assertEqual(scored.total, 1206)
        self.assertEqual(state.score, 1206)

    def test_blitz_scoring_tracks_combo_b2b_all_clear_and_levels(self) -> None:
        state = BlitzScoreState()

        state, single = score_lock(state, lines_cleared=1, hard_drop_cells=20)
        self.assertEqual(single.total, 140)
        self.assertEqual(state.combo, 0)
        self.assertFalse(state.b2b)

        state, quad = score_lock(state, lines_cleared=4, all_clear=True)
        self.assertEqual(quad.base_action, 1600)
        self.assertEqual(quad.combo_bonus, 100)
        self.assertEqual(quad.all_clear_bonus, 7000)
        self.assertTrue(state.b2b)
        self.assertEqual(state.level, 2)

        state, tspin = score_lock(state, lines_cleared=2, spin_kind=SpinKind.FULL)
        self.assertEqual(tspin.level, 2)
        self.assertEqual(tspin.base_action, 2400)
        self.assertEqual(tspin.b2b_bonus, 1200)
        self.assertEqual(tspin.combo_bonus, 200)
        self.assertTrue(state.b2b)

    def test_blitz_drop_points_survive_hold_reset(self) -> None:
        board = Board(["T", "I", "O", "S"])

        soft_drop_cells = board.sonic_drop()
        self.assertGreater(soft_drop_cells, 0)
        self.assertTrue(board.do_hold())
        board.hard_drop()

        metadata_drop_points = sum(
            meta.hard_drop_cells * 2 + meta.soft_drop_cells
            for meta in board.lock_metadata
        )
        self.assertGreater(board.drop_score_points, metadata_drop_points)
        self.assertEqual(score_board_locks(board).score, board.drop_score_points)

    def test_legal_locks_include_replayable_hard_drop_results(self) -> None:
        board = Board(["T", "I", "O", "S"])
        locks = legal_locks(board)
        self.assertTrue(locks)
        first = locks[0]
        replayed = replay_inputs(board, first.input_sequence)
        self.assertEqual(
            replayed.lock_history[-1][:4],
            (first.piece, first.final_rot, first.final_row, first.final_col),
        )
        self.assertEqual(replayed.lines_cleared, first.board.lines_cleared)
        self.assertEqual(len(replayed.lock_metadata), 1)
        self.assertEqual(replayed.lock_metadata[-1].piece, first.piece)
        self.assertGreaterEqual(replayed.lock_metadata[-1].hard_drop_cells, 0)

    def test_legal_locks_can_use_hold_when_available(self) -> None:
        board = Board(["T", "I", "O", "S"])
        locks = legal_locks(board)
        self.assertTrue(any(lock.used_hold and lock.piece == "I" for lock in locks))

    def test_quad_ready_board_has_i_quad_lock(self) -> None:
        board = _ready_quad_board()
        grid = [[bool(cell) for cell in row] for row in board.grid]
        self.assertEqual(quad_ready_rows(grid, 9), 4)
        locks = legal_locks(board)
        self.assertTrue(any(lock.piece == "I" and lock.lines_cleared == 4 for lock in locks))

    def test_astar_prefers_immediate_quad_when_ready(self) -> None:
        board = _ready_quad_board()
        lock = astar_40l_quad(board, max_expansions=1)
        self.assertIsNotNone(lock)
        assert lock is not None
        self.assertEqual(lock.piece, "I")
        self.assertEqual(lock.lines_cleared, 4)

    def test_sprint_session_smoke_runs_without_invalid_clears(self) -> None:
        session = SprintSession(generate_sequence(12345, 80), mode="quad")
        result = session.run(max_pieces=10, astar_budget=1)
        self.assertEqual(result.pieces_placed, len(result.records))
        self.assertTrue(all(record.lines_cleared in (0, 4) for record in result.records))
        self.assertEqual(result.total_kappa, sum(record.kappa for record in result.records))

    def test_any_mode_finishes_world_record_seed(self) -> None:
        session = SprintSession(generate_sequence(550069346, 360), mode="any")
        result = session.run(max_pieces=260)
        self.assertTrue(result.completed)
        self.assertGreaterEqual(result.lines_cleared, 40)
        self.assertLessEqual(result.pieces_placed, 120)

    def test_agent_choice_ignores_queue_beyond_five_preview_pieces(self) -> None:
        first_six = ["T", "I", "O", "S", "Z", "J"]
        board_a = Board(first_six + ["L", "L", "L", "L", "L", "L"])
        board_b = Board(first_six + ["O", "O", "O", "O", "O", "O"])

        lock_a = choose_agent_lock(board_a, beam_depth=5, beam_width=40)
        lock_b = choose_agent_lock(board_b, beam_depth=5, beam_width=40)

        self.assertIsNotNone(lock_a)
        self.assertIsNotNone(lock_b)
        assert lock_a is not None and lock_b is not None
        self.assertEqual(lock_a.input_sequence, lock_b.input_sequence)
        self.assertEqual(lock_a.final_state, lock_b.final_state)

    def test_sprint_session_keeps_hidden_queue_after_limited_preview_decision(self) -> None:
        session = SprintSession(generate_sequence(12345, 40), mode="any")
        result = session.run(max_pieces=1)

        self.assertEqual(result.pieces_placed, 1)
        self.assertGreater(len(session.board._queue), 5)

    def test_seed_play_cli_prints_agent_moves(self) -> None:
        args = Namespace(
            seed=12345,
            queue_len=80,
            well_col=9,
            agent_mode="any",
            beam_depth=1,
            beam_width=10,
            no_hold=False,
            max_pieces=3,
            astar_budget=1,
            arr=0,
            das=4.6,
            dcd=0,
            sdf=41,
            keypress_frames=1,
        )
        output = StringIO()

        with redirect_stdout(output):
            code = play_seed(args)

        text = output.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("Seed 12345", text)
        self.assertIn("idx,piece,rot,row,col,clear,total_lines,hold,kappa,frames,inputs", text)
        self.assertEqual(len([line for line in text.splitlines() if line[:3].isdigit()]), 3)

    def test_seed_frame_builder_simulates_agent_inputs(self) -> None:
        config = SeedPlayConfig(
            seed=12345,
            queue_len=80,
            well_col=9,
            agent_mode="any",
            beam_depth=1,
            beam_width=10,
            allow_hold=True,
            max_pieces=3,
            astar_budget=1,
        )

        frames = build_seed_frames(config)

        self.assertGreater(len(frames), 3)
        self.assertEqual(frames[0].frame, 0)
        self.assertEqual(frames[-1].frame, 8)
        self.assertEqual(frames[-1].board.pieces_placed, 3)
        self.assertTrue(any(event.key == "hardDrop" for frame in frames for event in frame.events))

    def test_seed_frame_builder_uses_configured_handling(self) -> None:
        fast = SeedPlayConfig(seed=12345, queue_len=80, max_pieces=3, beam_width=10)
        slow = SeedPlayConfig(
            seed=12345,
            queue_len=80,
            max_pieces=3,
            beam_width=10,
            handling=HandlingProfile(arr=0, das=10, sdf=41),
        )

        self.assertEqual(build_seed_frames(fast)[-1].frame, 8)
        self.assertEqual(build_seed_frames(slow)[-1].frame, 13)

    def test_world_record_replay_metadata_loads(self) -> None:
        replay = load_ttr("data/40l/0266e1db49f5.ttr")
        self.assertEqual(replay.replay_id, "0266e1db49f5")
        self.assertEqual(replay.pieces_placed, 101)
        self.assertEqual(replay.lines_cleared, 40)
        self.assertEqual(replay.inputs, 306)
        self.assertEqual(replay.clear_stats["singles"], 6)
        self.assertEqual(replay.clear_stats["doubles"], 5)
        self.assertEqual(replay.clear_stats["quads"], 6)
        self.assertEqual(replay.clear_stats["allclear"], 1)
        self.assertTrue(replay.pro)
        self.assertTrue(replay.stride)
        self.assertTrue(replay.no_szo)

    def test_blitz_world_record_replay_metadata_loads(self) -> None:
        replay = load_ttr("data/blitz/039969f5713e.ttr")
        self.assertEqual(replay.replay_id, "039969f5713e")
        self.assertEqual(replay.gamemode, "blitz")
        self.assertEqual(replay.score, 2417435)
        self.assertEqual(replay.level, 15)
        self.assertEqual(replay.pieces_placed, 593)
        self.assertEqual(replay.lines_cleared, 235)
        self.assertEqual(replay.clear_stats["allclear"], 49)

    def test_blitz_replay_scores_match_recorded_results(self) -> None:
        for path in ("data/blitz/147181b846d6.ttr", "data/blitz/039969f5713e.ttr"):
            with self.subTest(path=path):
                replay = load_ttr(path)
                board = simulate(replay)

                self.assertEqual(board.pieces_placed, replay.pieces_placed)
                self.assertEqual(board.lines_cleared, replay.lines_cleared)
                self.assertEqual(score_board_locks(board).score, replay.score)

    def test_horizontal_runs_are_compressed_for_keypress_cost(self) -> None:
        inputs = ("moveRight", "moveRight", "moveRight", "rotateCW", "hardDrop")
        self.assertEqual(keypress_cost(inputs), 3)

    def test_horizontal_runs_include_das_in_frame_cost(self) -> None:
        inputs = ("moveRight", "moveRight", "moveRight", "rotateCW", "hardDrop")
        self.assertEqual(frame_cost(inputs, HandlingProfile(das=10, arr=0)), 12)

    def test_variant_summary_ranks_completed_keypresses_then_pieces(self) -> None:
        better = VariantSummary("better", 1, 1, 40, 101, 290, 900, 10, 101, 290, 900)
        worse_keys = VariantSummary("worse_keys", 1, 1, 40, 100, 300, 800, 10, 100, 300, 800)
        incomplete = VariantSummary("incomplete", 0, 1, 36, 90, 250, 700, 9, None, None, None)
        ordered = sorted([incomplete, worse_keys, better], key=lambda item: item.sort_key)
        self.assertEqual([item.variant for item in ordered], ["better", "worse_keys", "incomplete"])


if __name__ == "__main__":
    unittest.main()
