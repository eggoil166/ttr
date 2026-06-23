from __future__ import annotations

import unittest
import shutil
from importlib import import_module
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ttr.cli import export_blitz_routes, play_seed
from ttr.agent import astar_40l_quad, legal_locks
from ttr.agent.blitz import (
    BlitzScoreState,
    BlitzBot,
    BlitzBotConfig,
    BlitzLiveBot,
    BlitzPolicy,
    BlitzPolicyAction,
    BlitzPolicyEntry,
    BlitzSession,
    BlitzBenchmarkSummary,
    BlitzSeedEvaluation,
    PerfectClearPlan,
    PcRoute,
    PcTarget,
    PcTransitionLibrary,
    SpinKind,
    VisibleBlitzState,
    analyze_replay_route_reveals,
    audit_replay_pc_opportunities,
    build_partitioned_visible_boundary_policy,
    build_route_start_policy,
    build_visible_boundary_multi_horizon_policy,
    build_visible_boundary_legal_guarantee_policy,
    build_visible_boundary_guarantee_policy,
    choose_blitz_lock,
    choose_fast_blitz_lock,
    choose_geometric_pc_lock,
    choose_pc_route_lock,
    evaluate_blitz_seed,
    first_replay_score_divergence,
    level_for_total_lines,
    uses_inferred_level_extension,
    max_deals_until_guaranteed,
    load_pc_routes_json,
    load_blitz_policy_json,
    next_queue_bag_index,
    oracle_plan_reveal_offset,
    pc_routes_from_replay,
    pc_route_phase,
    pc_route_clear_surface_signature,
    pc_route_prefix_signature,
    pc_route_surface_signature,
    pc_routes_from_data,
    possible_unseen_prefix_counts,
    possible_unseen_sequence_count,
    possible_unseen_sequences_with_prefix,
    possible_unseen_sequences,
    sampled_possible_unseen_sequences,
    pc_routes_to_data,
    policy_from_data,
    policy_to_data,
    rank_family_prefix_locks,
    rank_explicit_tail_first_locks,
    rank_explicit_tail_oracle_first_locks,
    rank_visible_boundary_first_locks,
    rank_rust_belief_pc_locks,
    rank_rust_pc_bridge_locks,
    random_blitz_seeds,
    run_blitz_benchmark,
    run_blitz_bot_seed,
    score_board_locks,
    score_lock,
    save_pc_routes_json,
    save_blitz_policy_json,
    scan_partitioned_visible_boundary_policy,
    search_rust_pc_bridge,
    solve_rust_pc_bridge,
    solve_oracle_intermediate_pc_completion,
    solve_line_clear_sequence_pc,
    solve_oracle_pc_chain,
    solve_rust_pc_boundary,
    solve_rust_pc_chain,
    solve_visible_pc_completion,
    solve_oracle_pc_completion,
    solve_visible_four_line_pc,
    solve_visible_two_line_pc,
    visible_blitz_state,
    visible_player_board,
    visible_snapshot,
    verified_visible_boundary_transitions,
)
from ttr.agent.blitz.patterns import PcRouteObservation, _compatible_start_observation
from ttr.agent.cost import (
    HandlingProfile,
    WESTL_HANDLING,
    frame_cost,
    keypress_cost,
    replay_inputs,
)
from ttr.agent.experiment import VariantSummary
from ttr.agent.heuristic import quad_ready_rows
from ttr.agent.forty_l import SprintSession as FortyLineSprintSession
from ttr.agent.sprint import SprintSession, choose_agent_lock
from ttr.agent.seed_play import SeedPlayConfig, build_seed_frames
from ttr.board import Board
from ttr.prng import generate_sequence
from ttr.replay import load_ttr
from ttr.simulator import ReplaySimulator, simulate


def _ready_quad_board() -> Board:
    board = Board(["I", "T", "O", "S", "Z", "J", "L"])
    for row in range(36, 40):
        for col in range(9):
            board.grid[row][col] = "X"
    return board


class AgentPackageTests(unittest.TestCase):
    def test_agent_mode_subpackages_expose_expected_entry_points(self) -> None:
        forty_l = import_module("ttr.agent.forty_l")

        self.assertIs(forty_l.SprintSession, SprintSession)
        self.assertIs(FortyLineSprintSession, SprintSession)
        self.assertIs(forty_l.astar_40l_quad, astar_40l_quad)
        with self.assertRaises(ModuleNotFoundError):
            import_module("ttr.agent.40l")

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

    def test_blitz_level_progression_continues_above_documented_table_rows(self) -> None:
        self.assertEqual(level_for_total_lines(259), 15)
        self.assertEqual(level_for_total_lines(260), 16)
        self.assertEqual(level_for_total_lines(293), 16)
        self.assertEqual(level_for_total_lines(294), 17)
        self.assertFalse(uses_inferred_level_extension(259))
        self.assertTrue(uses_inferred_level_extension(260))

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

    def test_legal_locks_prefer_rotation_before_wall_shift_when_faster(self) -> None:
        board = Board(["I", "T", "O", "S"])
        locks = legal_locks(board)

        left_wall_vertical_i = next(
            lock
            for lock in locks
            if lock.piece == "I" and lock.final_rot == 1 and lock.final_col == 0
        )

        self.assertEqual(
            left_wall_vertical_i.input_sequence,
            (
                "rotateCW",
                "moveLeft",
                "moveLeft",
                "moveLeft",
                "moveLeft",
                "hardDrop",
            ),
        )
        self.assertEqual(left_wall_vertical_i.kappa, 3)
        self.assertEqual(left_wall_vertical_i.frames, 12)

    def test_board_tracks_dealt_pieces_through_empty_hold_spawn(self) -> None:
        board = Board(["T", "I", "O", "S"])
        self.assertEqual(board.pieces_dealt, 1)
        self.assertEqual(next_queue_bag_index(board), 1)

        self.assertTrue(board.do_hold())

        self.assertEqual(board.pieces_dealt, 2)
        self.assertEqual(next_queue_bag_index(board), 2)
        self.assertEqual(board.current.piece, "I")
        self.assertEqual(board.hold, "T")

    def test_visible_blitz_state_uses_five_preview_pieces_and_bag_index(self) -> None:
        board = Board(["T", "I", "O", "S", "Z", "J", "L", "T", "I"])
        state = visible_blitz_state(board)
        visible = visible_player_board(board)

        self.assertEqual(state.current, "T")
        self.assertEqual(state.preview, ("I", "O", "S", "Z", "J"))
        self.assertEqual(state.next_queue_bag_index, 1)
        self.assertEqual(visible._queue, ["I", "O", "S", "Z", "J"])

    def test_visible_blitz_bag_position_tracks_queue_after_hold_swap(self) -> None:
        board = Board(["T", "I", "O", "S", "Z", "J", "L"])
        self.assertTrue(board.do_hold())
        board.hard_drop()
        self.assertTrue(board.do_hold())

        state = visible_blitz_state(board)

        self.assertEqual(state.current, "T")
        self.assertEqual(state.hold, "O")
        self.assertEqual(state.preview[0], "S")
        self.assertEqual(state.next_queue_bag_index, 3)

    def test_max_deals_until_guaranteed_respects_visible_queue_and_bag_index(self) -> None:
        self.assertEqual(max_deals_until_guaranteed("T", ("T", "I", "O"), 0), 0)
        self.assertEqual(max_deals_until_guaranteed("J", ("T", "I", "O", "S", "Z", "L"), 0), 6)
        self.assertEqual(max_deals_until_guaranteed("T", ("I", "O", "S"), 5), 8)

    def test_possible_unseen_sequences_enumerate_only_bag_consistent_tails(self) -> None:
        state = visible_blitz_state(Board(["T", "I", "O", "S", "Z", "J", "L"]))

        tails = possible_unseen_sequences(state, 1)

        self.assertEqual(tails, (("L",),))
        self.assertEqual(possible_unseen_sequence_count(state, 1), len(tails))

    def test_possible_unseen_sequences_do_not_use_hidden_queue(self) -> None:
        prefix = ["T", "I", "O", "S", "Z", "J"]
        state_a = visible_blitz_state(Board(prefix + ["L", "T", "I"]))
        state_b = visible_blitz_state(Board(prefix + ["O", "O", "O"]))

        self.assertEqual(
            possible_unseen_sequences(state_a, 2),
            possible_unseen_sequences(state_b, 2),
        )
        self.assertEqual(
            possible_unseen_sequence_count(state_a, 2),
            len(possible_unseen_sequences(state_a, 2)),
        )

    def test_sampled_possible_unseen_sequences_are_deterministic_and_capped(self) -> None:
        state = VisibleBlitzState(
            current="L",
            hold="O",
            preview=tuple("IZOZT"),
            next_queue_bag_index=5,
            pieces_dealt=5,
        )

        full = possible_unseen_sequences(state, 3)
        uncapped = sampled_possible_unseen_sequences(state, 3, 999)
        sampled_a = sampled_possible_unseen_sequences(state, 10, 7)
        sampled_b = sampled_possible_unseen_sequences(state, 10, 7)

        self.assertEqual(uncapped, full)
        self.assertEqual(sampled_a, sampled_b)
        self.assertEqual(len(sampled_a), 7)
        self.assertEqual(len(set(sampled_a)), 7)

    def test_random_blitz_benchmark_seeds_are_reproducible(self) -> None:
        seeds = random_blitz_seeds(4, rng_seed=99)

        self.assertEqual(seeds, random_blitz_seeds(4, rng_seed=99))
        self.assertNotEqual(seeds, random_blitz_seeds(4, rng_seed=100))
        self.assertTrue(all(1 <= seed < 2_147_483_647 for seed in seeds))

    def test_blitz_benchmark_summary_aggregates_small_runs(self) -> None:
        summary = run_blitz_benchmark(
            (1, 2),
            config=BlitzBotConfig(pc_nodes=10, fallback_width=5),
            queue_len=30,
            no_szo=True,
            max_pieces=2,
        )

        self.assertIsInstance(summary, BlitzBenchmarkSummary)
        self.assertEqual(summary.seed_count, 2)
        self.assertEqual(len(summary.evaluations), 2)
        self.assertTrue(all(isinstance(item, BlitzSeedEvaluation) for item in summary.evaluations))
        self.assertGreaterEqual(summary.average_score, 0)
        self.assertGreaterEqual(summary.max_step_ms, 0.0)
        self.assertTrue(summary.source_counts)

    def test_evaluate_blitz_seed_records_latency_and_sources(self) -> None:
        evaluation = evaluate_blitz_seed(
            1,
            config=BlitzBotConfig(pc_nodes=10, fallback_width=5),
            queue_len=30,
            no_szo=True,
            max_pieces=2,
        )

        self.assertEqual(evaluation.seed, 1)
        self.assertLessEqual(evaluation.result.pieces_placed, 2)
        self.assertEqual(len(evaluation.step_seconds), len(evaluation.result.records))
        self.assertTrue(evaluation.source_counts)

    def test_fast_blitz_fallback_returns_replayable_lock(self) -> None:
        board = Board(generate_sequence(1, 20, no_szo=True))

        lock = choose_fast_blitz_lock(board)

        self.assertIsNotNone(lock)
        assert lock is not None
        replayed = replay_inputs(board, lock.input_sequence)
        self.assertEqual(len(replayed.lock_history), 1)
        self.assertEqual(replayed.lock_history[-1][:4], lock.final_state)

    def test_geometric_pc_selector_returns_replayable_lock(self) -> None:
        board = Board(generate_sequence(6, 40))

        candidate = choose_geometric_pc_lock(board)

        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertGreater(candidate.successful_tails, 0)
        replayed = replay_inputs(board, candidate.lock.input_sequence)
        self.assertEqual(len(replayed.lock_history), 1)
        self.assertEqual(replayed.lock_history[-1][:4], candidate.lock.final_state)

    def test_possible_unseen_prefix_partitions_count_full_tail_space(self) -> None:
        state = visible_blitz_state(Board(["L", "I", "Z", "O", "S", "T"]))

        partitions = possible_unseen_prefix_counts(
            state,
            length=3,
            prefix_length=1,
        )
        full = possible_unseen_sequences(state, 3)

        self.assertEqual(sum(count for _prefix, count in partitions), len(full))
        first_prefix = partitions[0][0]
        prefixed = possible_unseen_sequences_with_prefix(
            state,
            length=3,
            prefix=first_prefix,
        )
        self.assertTrue(prefixed)
        self.assertTrue(all(tail[:1] == first_prefix for tail in prefixed))

    def test_possible_unseen_prefix_partitions_zero_length_tail(self) -> None:
        state = VisibleBlitzState(
            current="O",
            hold=None,
            preview=tuple("OOOOI"),
            next_queue_bag_index=1,
            pieces_dealt=1,
        )

        self.assertEqual(
            possible_unseen_prefix_counts(state, length=0, prefix_length=0),
            (((), 1),),
        )

    def test_possible_unseen_prefix_partitions_preserve_cross_bag_constraints(self) -> None:
        state = VisibleBlitzState(
            current="L",
            hold="O",
            preview=tuple("IZOZT"),
            next_queue_bag_index=5,
            pieces_dealt=5,
        )

        total = possible_unseen_sequence_count(state, 10)
        partitions = possible_unseen_prefix_counts(
            state,
            length=10,
            prefix_length=2,
        )

        self.assertEqual(total, 120960)
        self.assertEqual(sum(count for _prefix, count in partitions), total)

    def test_possible_unseen_sequences_with_full_prefix_validates_directly(self) -> None:
        state = VisibleBlitzState(
            current="L",
            hold="O",
            preview=tuple("IZOZT"),
            next_queue_bag_index=5,
            pieces_dealt=5,
        )

        valid = tuple("IJLSIJLOST")
        invalid = tuple("IIIIIIIIII")

        self.assertEqual(
            possible_unseen_sequences_with_prefix(
                state,
                length=len(valid),
                prefix=valid,
            ),
            (valid,),
        )
        self.assertEqual(
            possible_unseen_sequences_with_prefix(
                state,
                length=len(invalid),
                prefix=invalid,
            ),
            (),
        )

    def test_four_line_pc_solver_finds_immediate_all_clear(self) -> None:
        plan = solve_visible_four_line_pc(_ready_quad_board())

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.locks[0].lines_cleared, 4)
        self.assertTrue(plan.locks[0].board.lock_metadata[-1].all_clear)

    def test_two_line_pc_solver_finds_immediate_all_clear(self) -> None:
        board = Board(["O", "T", "I"])
        for row in range(38, 40):
            for col in range(10):
                if col not in (4, 5):
                    board.grid[row][col] = "X"

        plan = solve_visible_two_line_pc(board)

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.locks[0].lines_cleared, 2)
        self.assertTrue(plan.locks[0].board.lock_metadata[-1].all_clear)

    def test_oracle_pc_solver_searches_from_empty_boundary_with_future_queue(self) -> None:
        board = Board(["O", "O", "O", "O", "O", "I"])

        plan = solve_oracle_pc_completion(
            board,
            max_locks=5,
            include_soft_drop=False,
        )

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(len(plan.locks), 5)
        self.assertTrue(plan.locks[-1].board.lock_metadata[-1].all_clear)
        self.assertEqual(oracle_plan_reveal_offset(board, plan), 0)

    def test_line_clear_sequence_solver_targets_known_pc_clear_pattern(self) -> None:
        plan = solve_line_clear_sequence_pc(
            Board(["O", "O", "O", "O", "O", "I"]),
            (2,),
            max_locks=5,
            max_nodes=5000,
        )

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual([lock.lines_cleared for lock in plan.locks], [0, 0, 0, 0, 2])
        self.assertTrue(plan.locks[-1].board.lock_metadata[-1].all_clear)

    def test_line_clear_sequence_solver_can_follow_surface_signature(self) -> None:
        route = PcRoute(
            "two-line",
            tuple(
                PcTarget("O", 0, 39, col, 2 if col == 8 else 0)
                for col in (0, 2, 4, 6, 8)
            ),
            PcRouteObservation("O", None, ("O", "O", "O", "O"), 0),
        )

        plan = solve_line_clear_sequence_pc(
            Board(["O", "O", "O", "O", "O", "I"]),
            (2,),
            surface_signature=pc_route_surface_signature(route, lock_count=5),
            max_locks=5,
            max_nodes=5000,
            allow_hold=False,
        )

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertTrue(plan.locks[-1].board.lock_metadata[-1].all_clear)

    def test_oracle_pc_solver_drops_preexisting_boundary_history(self) -> None:
        board = Board(["O"] * 11)
        first = solve_oracle_pc_completion(
            board,
            max_locks=5,
            include_soft_drop=False,
        )

        self.assertIsNotNone(first)
        assert first is not None
        boundary = first.locks[-1].board
        self.assertEqual(len(boundary.lock_metadata), 5)
        second = solve_oracle_pc_completion(
            boundary,
            max_locks=5,
            include_soft_drop=False,
        )

        self.assertIsNotNone(second)
        assert second is not None
        self.assertEqual(len(second.locks[0].board.lock_metadata), 1)

    def test_oracle_pc_chain_repeats_full_queue_pcs(self) -> None:
        result = solve_oracle_pc_chain(
            Board(["O"] * 16),
            max_pcs=2,
            max_total_locks=10,
            max_locks_per_pc=5,
            max_nodes=5000,
            include_soft_drop=False,
        )

        self.assertEqual(result.all_clears, 2)
        self.assertEqual(result.locks, 10)
        self.assertEqual(result.stopped_reason, "max_pcs")
        self.assertTrue(all(step.plan.locks[-1].board.lock_metadata[-1].all_clear for step in result.steps))

    @unittest.skipUnless(shutil.which("cargo"), "cargo is required for Rust PC core tests")
    def test_rust_pc_solve_returns_witness_plan(self) -> None:
        result = solve_rust_pc_boundary(
            current="O",
            hold=None,
            preview="O" * 11,
            bag_index=1,
            max_locks=10,
            max_lines=4,
            tail_limit=1,
            candidate_limit=8,
            max_states=5000,
            signatures="2+2",
        )

        self.assertTrue(result.plans)
        plan = result.plans[0]
        self.assertEqual(len(plan.locks), 10)
        self.assertEqual(plan.line_clears, (2, 2))

    @unittest.skipUnless(shutil.which("cargo"), "cargo is required for Rust PC core tests")
    def test_rust_pc_chain_replays_witness_plans(self) -> None:
        result = solve_rust_pc_chain(
            Board(["O"] * 25),
            max_pcs=2,
            max_total_locks=20,
            preview_pieces=11,
            max_locks=10,
            max_lines=4,
            tail_limit=1,
            candidate_limit=8,
            branch_limit=2,
            max_states=5000,
            signatures="2+2",
        )

        self.assertEqual(result.all_clears, 2)
        self.assertEqual(result.locks, 20)
        self.assertEqual(result.stopped_reason, "max_pcs")
        self.assertTrue(all(step.locks[-1].board.lock_metadata[-1].all_clear for step in result.steps))

    @unittest.skipUnless(shutil.which("cargo"), "cargo is required for Rust PC core tests")
    def test_rust_pc_bridge_replays_direct_pc_reentry(self) -> None:
        result = search_rust_pc_bridge(
            Board(["O"] * 25),
            max_bridge_locks=0,
            preview_pieces=11,
            pc_max_locks=10,
            pc_max_lines=4,
            pc_tail_limit=1,
            pc_candidate_limit=8,
            pc_max_states=5000,
            signatures="2+2",
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.bridge_locks, ())
        self.assertEqual(len(result.pc_locks), 10)
        self.assertEqual(result.pc_plan.line_clears, (2, 2))
        self.assertTrue(result.pc_locks[-1].board.lock_metadata[-1].all_clear)

    @unittest.skipUnless(shutil.which("cargo"), "cargo is required for Rust PC core tests")
    def test_rust_internal_pc_bridge_replays_direct_pc_reentry(self) -> None:
        result = solve_rust_pc_bridge(
            Board(["O"] * 25),
            max_bridge_locks=0,
            preview_pieces=11,
            pc_max_locks=10,
            pc_max_lines=4,
            pc_tail_limit=1,
            pc_candidate_limit=8,
            pc_max_states=5000,
            signatures="2+2",
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.bridge_locks, ())
        self.assertEqual(len(result.pc_locks), 10)
        self.assertEqual(result.pc_plan.line_clears, (2, 2))
        self.assertEqual(result.stopped_reason, "found")
        self.assertTrue(result.pc_locks[-1].board.lock_metadata[-1].all_clear)

    @unittest.skipUnless(shutil.which("cargo"), "cargo is required for Rust PC core tests")
    def test_rust_pc_bridge_rank_scores_first_lock_tail_coverage(self) -> None:
        candidates = rank_rust_pc_bridge_locks(
            Board(["O"] * 25),
            unseen_length=0,
            continuation_limit=1,
            first_candidate_limit=4,
            max_bridge_locks=1,
            bridge_beam_width=20,
            bridge_candidate_limit=8,
            bridge_check_limit=20,
            bridge_check_min_depth=0,
            preview_pieces=11,
            pc_max_locks=10,
            pc_max_lines=4,
            pc_candidate_limit=8,
            pc_max_states=5000,
            signatures="2+2",
        )

        self.assertTrue(candidates)
        self.assertEqual(candidates[0].tested_tails, 1)
        self.assertEqual(candidates[0].solved_tails, 1)
        self.assertGreater(candidates[0].solved_probability, 0.0)

    @unittest.skipUnless(shutil.which("cargo"), "cargo is required for Rust PC core tests")
    def test_rust_belief_pc_rank_scores_first_lock_tail_coverage(self) -> None:
        candidates = rank_rust_belief_pc_locks(
            Board(["O"] * 25),
            unseen_length=0,
            decision_depth=1,
            continuation_limit=1,
            candidate_limit=4,
            branch_limit=4,
            preview_pieces=11,
            max_locks=10,
            max_lines=4,
            max_states=5000,
            signatures="2+2",
        )

        self.assertTrue(candidates)
        self.assertEqual(candidates[0].tested_tails, 1)
        self.assertEqual(candidates[0].solved_tails, 1)
        self.assertGreater(candidates[0].solved_probability, 0.0)

    def test_intermediate_oracle_honors_tight_search_budget(self) -> None:
        plan = solve_oracle_intermediate_pc_completion(
            Board(["I"]),
            max_locks=15,
            beam_width=1,
            max_expansions=1,
            max_generated_states=1,
            max_suffix_checks=1,
            max_nodes=10,
        )

        self.assertIsNone(plan)

    def test_oracle_ranks_visible_first_locks_by_future_pc_coverage(self) -> None:
        board = Board(["O", "O", "O", "O", "O", "I"])

        coverage = rank_visible_boundary_first_locks(
            board,
            unseen_length=0,
            max_locks=5,
            candidate_limit=20,
            max_nodes=1000,
        )

        self.assertTrue(coverage)
        self.assertEqual(coverage[0].consistent_continuations, 1)
        self.assertEqual(coverage[0].tested_continuations, 1)
        self.assertEqual(coverage[0].shape_pc_continuations, 1)
        self.assertEqual(coverage[0].shape_pc_probability, 1.0)

    def test_oracle_rank_respects_unseen_tail_prefix(self) -> None:
        board = Board(["L"])
        board.hold = "O"
        board._queue = list("IZOZT")
        board.pieces_dealt = 5

        full = rank_visible_boundary_first_locks(
            board,
            unseen_length=2,
            max_locks=7,
            candidate_limit=1,
            max_nodes=1,
        )
        prefixed = rank_visible_boundary_first_locks(
            board,
            unseen_length=2,
            max_locks=7,
            candidate_limit=1,
            max_nodes=1,
            tail_prefix=tuple("I"),
        )

        self.assertTrue(full)
        self.assertTrue(prefixed)
        self.assertEqual(full[0].consistent_continuations, 12)
        self.assertEqual(prefixed[0].consistent_continuations, 3)
        self.assertEqual(prefixed[0].tested_continuations, 3)

    def test_oracle_reconstructs_verified_route_from_ranked_prefix(self) -> None:
        board = Board(["O", "O", "O", "O", "O", "I"])

        transitions = verified_visible_boundary_transitions(
            board,
            unseen_length=0,
            max_locks=5,
            candidate_limit=20,
            continuation_limit=1,
            witness_limit=1,
            shape_nodes=1000,
            verification_nodes=5000,
        )

        self.assertTrue(transitions)
        transition = transitions[0]
        self.assertEqual(len(transition.route.targets), 5)
        self.assertEqual(transition.route.start_observation.current, "O")
        self.assertEqual(transition.coverage.shape_pc_probability, 1.0)
        self.assertEqual(transition.revealed_after_locks, 0)
        self.assertEqual(transition.route.targets[-1].cleared, 2)

    def test_visible_completion_solves_replay_pc_with_intermediate_line_clears(self) -> None:
        replay = load_ttr("data/blitz/039969f5713e.ttr")
        simulator = ReplaySimulator(replay)
        while simulator.board.pieces_placed < 8:
            self.assertIsNotNone(simulator.step())
        board = visible_player_board(simulator.board)

        plan = solve_visible_pc_completion(
            board,
            max_locks=2,
            handling=WESTL_HANDLING,
            max_nodes=25,
        )

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual([lock.lines_cleared for lock in plan.locks], [1, 2])
        self.assertTrue(plan.locks[-1].board.lock_metadata[-1].all_clear)

        choice = choose_blitz_lock(
            simulator.board,
            pc_nodes=25,
            handling=WESTL_HANDLING,
        )
        self.assertIsNotNone(choice)
        assert choice is not None
        self.assertIsNotNone(choice[1])
        assert choice[1] is not None
        self.assertEqual([lock.lines_cleared for lock in choice[1].locks], [1, 2])

    def test_reference_visible_route_chains_two_recorded_ten_ten_fifteen_cycles(self) -> None:
        replay = load_ttr("data/blitz/039969f5713e.ttr")
        handling = HandlingProfile(
            arr=replay.handling.arr,
            das=replay.handling.das,
            dcd=replay.handling.dcd,
            sdf=replay.handling.sdf,
            keypress_frames=1,
        )
        routes = pc_routes_from_replay(replay)
        session = BlitzSession(
            generate_sequence(replay.seed, 120, no_szo=replay.no_szo),
            pc_nodes=1000,
            pc_routes=routes,
            handling=handling,
        )

        result = session.run(max_pieces=70)

        self.assertEqual(result.all_clears, 6)
        self.assertEqual(result.lines_cleared, 28)
        self.assertEqual(
            [index for index, record in enumerate(result.records, 1) if record.all_clear],
            [10, 20, 35, 45, 55, 70],
        )

    def test_replay_route_reveal_analysis_tracks_visible_completion_horizon(self) -> None:
        reveals = analyze_replay_route_reveals(load_ttr("data/blitz/039969f5713e.ttr"))

        self.assertEqual(len(reveals), 49)
        self.assertEqual(reveals[0].route_locks, 10)
        self.assertEqual(reveals[0].remaining_locks_at_reveal, 6)
        self.assertEqual(reveals[2].route_locks, 15)
        self.assertEqual(reveals[2].remaining_locks_at_reveal, 6)

    def test_oracle_opportunity_exposes_route_transition_data(self) -> None:
        replay = load_ttr("data/blitz/039969f5713e.ttr")
        opportunities = audit_replay_pc_opportunities(
            replay,
            start_lock=420,
            end_lock=420,
            max_locks=10,
            max_nodes=100000,
            max_results=1,
            handling=WESTL_HANDLING,
            include_soft_drop=True,
        )

        self.assertTrue(opportunities)
        opportunity = opportunities[0]
        self.assertEqual(opportunity.reference_pc_lock, 440)
        self.assertEqual(opportunity.oracle_pc_lock, 430)
        self.assertEqual(len(opportunity.route.targets), 10)
        self.assertEqual(opportunity.route.start_observation.current, opportunity.visible_state.current)

    def test_reference_route_choice_does_not_read_hidden_preview_tail(self) -> None:
        replay = load_ttr("data/blitz/039969f5713e.ttr")
        routes = pc_routes_from_replay(replay)
        visible = generate_sequence(replay.seed, 6, no_szo=replay.no_szo)
        board_a = Board(visible + ["I", "I", "I", "I"])
        board_b = Board(visible + ["O", "O", "O", "O"])

        choice_a = choose_blitz_lock(board_a, pc_routes=routes)
        choice_b = choose_blitz_lock(board_b, pc_routes=routes)

        self.assertIsNotNone(choice_a)
        self.assertIsNotNone(choice_b)
        assert choice_a is not None and choice_b is not None
        self.assertEqual(choice_a[0].input_sequence, choice_b[0].input_sequence)
        self.assertEqual(choice_a[0].final_state, choice_b[0].final_state)

    def test_loaded_routes_choose_seventh_pc_from_visible_start_state(self) -> None:
        replay = load_ttr("data/blitz/039969f5713e.ttr")
        routes = pc_routes_from_replay(replay)
        handling = HandlingProfile(
            arr=replay.handling.arr,
            das=replay.handling.das,
            dcd=replay.handling.dcd,
            sdf=replay.handling.sdf,
            keypress_frames=1,
        )
        simulator = ReplaySimulator(replay)
        while simulator.board.pieces_placed < 70:
            self.assertIsNotNone(simulator.step())

        choice = choose_blitz_lock(simulator.board, pc_routes=routes, handling=handling)
        target = routes[6].targets[0]

        self.assertIsNotNone(choice)
        assert choice is not None
        self.assertEqual(
            (
                choice[0].piece,
                choice[0].final_rot,
                choice[0].final_row,
                choice[0].final_col,
            ),
            (target.piece, target.rot, target.row, target.col),
        )

    def test_loaded_route_preserves_replay_spin_classification(self) -> None:
        replay = load_ttr("data/blitz/039969f5713e.ttr")
        routes = pc_routes_from_replay(replay)
        handling = HandlingProfile(
            arr=replay.handling.arr,
            das=replay.handling.das,
            dcd=replay.handling.dcd,
            sdf=replay.handling.sdf,
            keypress_frames=1,
        )
        simulator = ReplaySimulator(replay)
        while simulator.board.pieces_placed < 47:
            self.assertIsNotNone(simulator.step())

        target = routes[4].targets[2]
        lock = choose_pc_route_lock(
            simulator.board,
            routes=routes,
            active_route=routes[4],
            handling=handling,
        )

        self.assertEqual(target.expected_spin_kind, SpinKind.MINI)
        self.assertIsNotNone(lock)
        assert lock is not None
        self.assertEqual(lock.board.lock_metadata[-1].spin_kind, SpinKind.MINI)

    def test_loaded_route_reports_first_replay_score_divergence(self) -> None:
        replay = load_ttr("data/blitz/039969f5713e.ttr")
        session = BlitzSession(
            generate_sequence(replay.seed, 30, no_szo=replay.no_szo),
            pc_routes=pc_routes_from_replay(replay),
            handling=WESTL_HANDLING,
        )

        result = session.run(max_pieces=1)
        divergence = first_replay_score_divergence(result, simulate(replay))

        self.assertIsNotNone(divergence)
        assert divergence is not None
        self.assertEqual(divergence.lock_index, 1)
        self.assertEqual(divergence.expected_hard_drop_cells, 18)
        self.assertEqual(divergence.actual_hard_drop_cells, 19)

    def test_pc_route_start_allows_only_observable_current_hold_equivalence(self) -> None:
        expected = PcRouteObservation(
            current="L",
            hold="T",
            preview=("Z", "O", "J", "S", "I"),
            next_queue_bag_index=5,
        )
        swapped = PcRouteObservation(
            current="T",
            hold="L",
            preview=expected.preview,
            next_queue_bag_index=expected.next_queue_bag_index,
        )
        hidden_difference = PcRouteObservation(
            current="T",
            hold="L",
            preview=("Z", "O", "J", "S", "O"),
            next_queue_bag_index=expected.next_queue_bag_index,
        )

        self.assertTrue(_compatible_start_observation(expected, swapped))
        self.assertFalse(_compatible_start_observation(expected, hidden_difference))

    def test_pc_transition_library_indexes_current_hold_equivalent_boundaries(self) -> None:
        expected = PcRouteObservation(
            current="L",
            hold="T",
            preview=("Z", "O", "J", "S", "I"),
            next_queue_bag_index=5,
        )
        swapped = PcRouteObservation(
            current="T",
            hold="L",
            preview=expected.preview,
            next_queue_bag_index=expected.next_queue_bag_index,
        )
        mismatched = PcRouteObservation(
            current="T",
            hold="L",
            preview=("Z", "O", "J", "S", "O"),
            next_queue_bag_index=expected.next_queue_bag_index,
        )
        route = PcRoute("equivalent", (), expected)
        library = PcTransitionLibrary((route,))

        self.assertEqual(library.routes_for_observation(swapped), (route,))
        self.assertEqual(library.routes_for_observation(mismatched), ())
        self.assertEqual(library.family_routes_for_observation(mismatched), (route,))
        classification = library.classify_boundary_observation(mismatched)
        self.assertEqual(classification.exact_routes, 0)
        self.assertEqual(classification.family_routes, 1)
        self.assertEqual(classification.phase_routes, 1)
        self.assertTrue(classification.reenters_loop)

    def test_pc_route_data_round_trip_preserves_visible_transition_metadata(self) -> None:
        route = PcRoute(
            "round-trip",
            (
                PcTarget(
                    "T",
                    1,
                    37,
                    4,
                    2,
                    expected_spin_kind=SpinKind.FULL,
                    expected_hard_drop_cells=3,
                    expected_soft_drop_cells=1,
                    expected_score_delta=2600,
                ),
            ),
            PcRouteObservation(
                current="T",
                hold="I",
                preview=("O", "S", "Z", "J", "L"),
                next_queue_bag_index=2,
            ),
        )

        loaded = pc_routes_from_data(pc_routes_to_data((route,)))

        self.assertEqual(loaded, (route,))
        self.assertEqual(
            PcTransitionLibrary(loaded).routes_for_observation(route.start_observation),
            (route,),
        )

    def test_blitz_bot_can_load_precomputed_route_json(self) -> None:
        route = PcRoute(
            "json-route",
            (),
            PcRouteObservation(
                current="T",
                hold=None,
                preview=("I", "O", "S", "Z", "J"),
                next_queue_bag_index=1,
            ),
        )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "routes.json"
            save_pc_routes_json((route,), path)
            bot = BlitzBot.from_route_json(str(path))

        self.assertEqual(bot.pc_routes, (route,))

    def test_blitz_route_export_cli_writes_loadable_route_json(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "routes.json"
            args = Namespace(
                blitz_export_routes="data/blitz/039969f5713e.ttr",
                blitz_export_routes_out=str(path),
                blitz_export_name_prefix="test-pc",
                blitz_export_oracle_transition_lock=[0],
                blitz_audit_max_locks=0,
                blitz_audit_nodes=1,
                blitz_audit_soft_drop=False,
                no_hold=False,
                arr=0,
                das=4.6,
                dcd=0,
                sdf=41,
                keypress_frames=1,
            )
            output = StringIO()

            with redirect_stdout(output):
                code = export_blitz_routes(args)

            routes = load_pc_routes_json(path)

        self.assertEqual(code, 0)
        self.assertTrue(routes)
        self.assertTrue(routes[0].name.startswith("test-pc-"))
        self.assertIn("Exported", output.getvalue())

    def test_family_prefix_candidates_use_visible_state_without_exact_preview(self) -> None:
        board = Board(["L", "I", "Z", "O", "Z", "T", "J", "S"])
        board.hold = "O"
        board.pieces_dealt = 5
        visible_equivalent = Board(["L", "I", "Z", "O", "Z", "T", "S", "S"])
        visible_equivalent.hold = board.hold
        visible_equivalent.pieces_dealt = board.pieces_dealt
        first_lock = next(
            lock
            for lock in legal_locks(board)
            if lock.piece == "L" and not lock.used_hold
        )
        second_lock = legal_locks(first_lock.board)[0]
        route = PcRoute(
            "family",
            (
                PcTarget(
                    first_lock.piece,
                    first_lock.final_rot,
                    first_lock.final_row,
                    first_lock.final_col,
                    first_lock.lines_cleared,
                    expected_spin_kind=first_lock.board.lock_metadata[-1].spin_kind,
                ),
                PcTarget(
                    second_lock.piece,
                    second_lock.final_rot,
                    second_lock.final_row,
                    second_lock.final_col,
                    second_lock.lines_cleared,
                    expected_spin_kind=second_lock.board.lock_metadata[-1].spin_kind,
                ),
            ),
            PcRouteObservation(
                current="O",
                hold="L",
                preview=("T", "Z", "I", "S", "L"),
                next_queue_bag_index=5,
            ),
        )
        library = PcTransitionLibrary((route,))

        candidates = rank_family_prefix_locks(board, library)
        equivalent_candidates = rank_family_prefix_locks(visible_equivalent, library)

        self.assertTrue(candidates)
        self.assertEqual(candidates[0].support_count, 1)
        self.assertEqual(candidates[0].matched_prefix_locks, 2)
        self.assertEqual(len(candidates[0].locks), 2)
        self.assertEqual(candidates[0].lock.final_state, first_lock.final_state)
        self.assertEqual(
            candidates[0].lock.final_state,
            equivalent_candidates[0].lock.final_state,
        )

    def test_blitz_session_can_use_family_prefix_when_exact_route_is_missing(self) -> None:
        board = Board(["L", "I", "Z", "O", "Z", "T", "J", "S"])
        board.hold = "O"
        board.pieces_dealt = 5
        first_lock = next(
            lock
            for lock in legal_locks(board)
            if lock.piece == "L" and not lock.used_hold
        )
        second_lock = legal_locks(first_lock.board)[0]
        route = PcRoute(
            "family",
            (
                PcTarget(
                    first_lock.piece,
                    first_lock.final_rot,
                    first_lock.final_row,
                    first_lock.final_col,
                    first_lock.lines_cleared,
                    expected_spin_kind=first_lock.board.lock_metadata[-1].spin_kind,
                ),
                PcTarget(
                    second_lock.piece,
                    second_lock.final_rot,
                    second_lock.final_row,
                    second_lock.final_col,
                    second_lock.lines_cleared,
                    expected_spin_kind=second_lock.board.lock_metadata[-1].spin_kind,
                ),
            ),
            PcRouteObservation(
                current="O",
                hold="L",
                preview=("T", "Z", "I", "S", "L"),
                next_queue_bag_index=5,
            ),
        )
        session = BlitzSession(
            ["L", "I", "Z", "O", "Z", "T", "J", "S"],
            pc_routes=(route,),
            pc_family_prefix_locks=1,
        )
        session.board.hold = "O"
        session.board.pieces_dealt = 5

        record = session.step()
        second_record = session.step()

        self.assertIsNotNone(record)
        self.assertIsNotNone(second_record)
        assert record is not None
        assert second_record is not None
        self.assertEqual(
            (record.piece, record.final_rot, record.final_row, record.final_col),
            first_lock.final_state,
        )
        self.assertEqual(
            (
                second_record.piece,
                second_record.final_rot,
                second_record.final_row,
                second_record.final_col,
            ),
            second_lock.final_state,
        )
        self.assertEqual(len(session.unsupported_pc_boundaries), 1)

    def test_pc_route_phase_and_prefix_capture_setup_family(self) -> None:
        left = PcRoute(
            "left",
            (
                PcTarget("J", 0, 38, 1, 0),
                PcTarget("T", 0, 37, 4, 2, expected_spin_kind=SpinKind.FULL),
            ),
            PcRouteObservation("J", "T", ("I",), 1),
        )
        mirrored = PcRoute(
            "mirrored",
            (
                PcTarget("L", 0, 38, 8, 0),
                PcTarget("T", 0, 37, 4, 2, expected_spin_kind=SpinKind.FULL),
            ),
            left.start_observation,
        )

        phase = pc_route_phase(left)

        self.assertEqual(phase.structural_key, (2, 2, 1))
        self.assertEqual(phase.t_spin_line_clears, (2,))
        self.assertEqual(
            pc_route_prefix_signature(left, lock_count=1),
            pc_route_prefix_signature(mirrored, lock_count=1),
        )
        self.assertEqual(
            pc_route_surface_signature(left, lock_count=1),
            pc_route_surface_signature(mirrored, lock_count=1),
        )

    def test_pc_route_clear_surface_signature_tracks_intermediate_clear_shape(self) -> None:
        route = PcRoute(
            "two-line",
            tuple(
                PcTarget("O", 0, 39, col, 2 if col == 8 else 0)
                for col in (0, 2, 4, 6, 8)
            ),
            PcRouteObservation("O", None, ("O", "O", "O", "O"), 0),
        )

        signature = pc_route_clear_surface_signature(route)

        self.assertEqual(len(signature), 1)
        lines, before_mask, after_mask = signature[0]
        self.assertEqual(lines, 2)
        self.assertNotEqual(before_mask, 0)
        self.assertEqual(after_mask, 0)

    def test_blitz_choice_ignores_queue_beyond_five_preview_pieces(self) -> None:
        prefix = ["T", "I", "O", "S", "Z", "J"]
        board_a = Board(prefix + ["L", "L", "L", "L"])
        board_b = Board(prefix + ["O", "O", "O", "O"])

        choice_a = choose_blitz_lock(board_a)
        choice_b = choose_blitz_lock(board_b)

        self.assertIsNotNone(choice_a)
        self.assertIsNotNone(choice_b)
        assert choice_a is not None and choice_b is not None
        self.assertEqual(choice_a[0].input_sequence, choice_b[0].input_sequence)
        self.assertEqual(choice_a[0].final_state, choice_b[0].final_state)

    def test_blitz_bot_api_returns_replayable_visible_decision(self) -> None:
        board = Board(["T", "I", "O", "S", "Z", "J", "L", "L"])
        bot = BlitzBot(config=BlitzBotConfig(fallback_width=10))

        decision = bot.choose(board)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(
            decision.visible_state.visible_sequence,
            ("T", "I", "O", "S", "Z", "J"),
        )
        self.assertEqual(decision.inputs, decision.lock.input_sequence)
        replayed = replay_inputs(board, decision.inputs)
        self.assertEqual(replayed.lock_history[-1][:4], decision.lock.final_state)

    def test_blitz_bot_api_ignores_hidden_queue_tail(self) -> None:
        prefix = ["T", "I", "O", "S", "Z", "J"]
        board_a = Board(prefix + ["L", "L", "L", "L"])
        board_b = Board(prefix + ["O", "O", "O", "O"])
        config = BlitzBotConfig(fallback_width=10)

        decision_a = BlitzBot(config=config).choose(board_a)
        decision_b = BlitzBot(config=config).choose(board_b)

        self.assertIsNotNone(decision_a)
        self.assertIsNotNone(decision_b)
        assert decision_a is not None and decision_b is not None
        self.assertEqual(decision_a.inputs, decision_b.inputs)
        self.assertEqual(decision_a.lock.final_state, decision_b.lock.final_state)

    def test_run_blitz_bot_seed_api_runs_generated_seed(self) -> None:
        result = run_blitz_bot_seed(
            12345,
            config=BlitzBotConfig(pc_nodes=10, fallback_width=10),
            queue_len=40,
            max_pieces=3,
        )

        self.assertEqual(result.pieces_placed, 3)
        self.assertEqual(len(result.records), 3)
        self.assertEqual(len(result.records[0].visible_state.visible_sequence), 6)

    def test_run_blitz_bot_seed_api_loads_route_json(self) -> None:
        queue = generate_sequence(12345, 40)
        board = Board(queue)
        first_lock = legal_locks(board)[0]
        route = PcRoute(
            "seed-route",
            (
                PcTarget(
                    first_lock.piece,
                    first_lock.final_rot,
                    first_lock.final_row,
                    first_lock.final_col,
                    first_lock.lines_cleared,
                    expected_spin_kind=first_lock.board.lock_metadata[-1].spin_kind,
                ),
            ),
            PcRouteObservation(
                current=queue[0],
                hold=None,
                preview=tuple(queue[1:6]),
                next_queue_bag_index=1,
            ),
        )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "routes.json"
            save_pc_routes_json((route,), path)
            result = run_blitz_bot_seed(
                12345,
                route_json=path,
                config=BlitzBotConfig(fallback_width=10),
                queue_len=40,
                max_pieces=1,
            )

        self.assertEqual(result.records[0].piece, first_lock.piece)
        self.assertEqual(
            (
                result.records[0].piece,
                result.records[0].final_rot,
                result.records[0].final_row,
                result.records[0].final_col,
            ),
            first_lock.final_state,
        )

    def test_route_start_policy_round_trip_and_lookup(self) -> None:
        queue = generate_sequence(12345, 40)
        board = Board(queue)
        first_lock = legal_locks(board)[0]
        route = PcRoute(
            "policy-route",
            (
                PcTarget(
                    first_lock.piece,
                    first_lock.final_rot,
                    first_lock.final_row,
                    first_lock.final_col,
                    first_lock.lines_cleared,
                    expected_spin_kind=first_lock.board.lock_metadata[-1].spin_kind,
                ),
            ),
            PcRouteObservation(
                current=queue[0],
                hold=None,
                preview=tuple(queue[1:6]),
                next_queue_bag_index=1,
            ),
        )

        policy = build_route_start_policy((route,))
        loaded = policy_from_data(policy_to_data(policy))

        action = loaded.action_for_board(board)

        self.assertEqual(len(policy.entries), 1)
        self.assertIsNotNone(action)
        assert action is not None
        self.assertEqual(action.final_state, first_lock.final_state)
        self.assertEqual(action.route_name, "policy-route")

    def test_blitz_bot_prefers_policy_action_when_available(self) -> None:
        queue = generate_sequence(12345, 40)
        board = Board(queue)
        first_lock = legal_locks(board)[0]
        policy = BlitzPolicy((
            BlitzPolicyEntry(
                observation=PcRouteObservation(
                    current=queue[0],
                    hold=None,
                    preview=tuple(queue[1:6]),
                    next_queue_bag_index=1,
                ),
                action=BlitzPolicyAction(
                    piece=first_lock.piece,
                    rot=first_lock.final_rot,
                    row=first_lock.final_row,
                    col=first_lock.final_col,
                    inputs=first_lock.input_sequence,
                    source="test",
                    route_name=None,
                    guaranteed=True,
                ),
                lock_count=1,
                lines_cleared=first_lock.lines_cleared,
                start_bag_index=1,
            ),
        ))
        bot = BlitzBot(policy=policy, config=BlitzBotConfig(fallback_width=10))

        decision = bot.choose(board)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.source, "policy:test")
        self.assertEqual(decision.lock.final_state, first_lock.final_state)

    def test_blitz_bot_uses_policy_only_at_empty_boundary(self) -> None:
        queue = generate_sequence(12345, 40)
        empty_board = Board(queue)
        first_lock = legal_locks(empty_board)[0]
        policy = BlitzPolicy((
            BlitzPolicyEntry(
                observation=PcRouteObservation(
                    current=queue[0],
                    hold=None,
                    preview=tuple(queue[1:6]),
                    next_queue_bag_index=1,
                ),
                action=BlitzPolicyAction(
                    piece=first_lock.piece,
                    rot=first_lock.final_rot,
                    row=first_lock.final_row,
                    col=first_lock.final_col,
                    inputs=first_lock.input_sequence,
                    source="test",
                    route_name=None,
                    guaranteed=True,
                ),
                lock_count=1,
                lines_cleared=first_lock.lines_cleared,
                start_bag_index=1,
            ),
        ))
        board = Board(queue)
        board.grid[39][9] = "X"
        bot = BlitzBot(policy=policy, config=BlitzBotConfig(fallback_width=10))

        decision = bot.choose(board)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertNotEqual(decision.source, "policy:test")

    def test_build_visible_boundary_guarantee_policy_marks_full_branch_success(self) -> None:
        board = Board(["O", "O", "O", "O", "O", "I"])

        policy = build_visible_boundary_guarantee_policy(
            (board,),
            unseen_length=0,
            max_locks=5,
            candidate_limit=20,
            max_nodes=1000,
        )

        self.assertEqual(len(policy.entries), 1)
        entry = policy.entries[0]
        self.assertTrue(entry.action.guaranteed)
        self.assertEqual(entry.action.source, "finite-horizon-geometry-pc")
        self.assertEqual(entry.lock_count, 5)
        self.assertEqual(entry.lines_cleared, 2)

    def test_build_visible_boundary_legal_guarantee_policy_verifies_reconstruction(self) -> None:
        board = Board(["O", "O", "O", "O", "O", "I"])

        policy = build_visible_boundary_legal_guarantee_policy(
            (board,),
            unseen_length=0,
            max_locks=5,
            candidate_limit=20,
            geometry_nodes=1000,
            verification_nodes=5000,
        )

        self.assertEqual(len(policy.entries), 1)
        entry = policy.entries[0]
        self.assertTrue(entry.action.guaranteed)
        self.assertEqual(entry.action.source, "finite-horizon-legal-pc")
        self.assertEqual(entry.lock_count, 5)
        self.assertEqual(entry.lines_cleared, 2)
        self.assertEqual(entry.recovery, "pc")
        self.assertFalse(entry.loop_reentry)

    def test_legal_guarantee_policy_can_use_line_clear_signature_recovery(self) -> None:
        board = Board(["O", "O", "O", "O", "O", "I"])
        first_lock = legal_locks(board)[0]

        with (
            patch(
                "ttr.agent.blitz.oracle.rank_visible_boundary_first_locks",
                return_value=(),
            ),
            patch(
                "ttr.agent.blitz.policy.solve_line_clear_sequence_pc",
                return_value=PerfectClearPlan((first_lock,)),
            ) as line_solver,
            patch("ttr.agent.blitz.oracle.solve_oracle_pc_completion") as fallback,
        ):
            policy = build_visible_boundary_legal_guarantee_policy(
                (board,),
                unseen_length=0,
                max_locks=5,
                candidate_limit=1,
                geometry_nodes=1,
                verification_nodes=10,
                recovery_line_clear_signatures=((2,),),
            )

        self.assertEqual(len(policy.entries), 1)
        line_solver.assert_called()
        self.assertEqual(line_solver.call_args.args[1], (2,))
        fallback.assert_not_called()

    def test_explicit_tail_ranker_tests_direct_visible_first_locks(self) -> None:
        board = Board(["O", "O", "O", "O", "O", "I"])
        first_lock = legal_locks(board)[0]

        with (
            patch(
                "ttr.agent.blitz.policy.solve_line_clear_sequence_pc",
                return_value=PerfectClearPlan((first_lock,)),
            ) as line_solver,
            patch("ttr.agent.blitz.oracle.solve_oracle_pc_completion") as fallback,
        ):
            ranked = rank_explicit_tail_first_locks(
                board,
                (),
                max_locks=5,
                candidate_limit=1,
                recovery_witness_signatures=(((2,), (123,)),),
                recovery_nodes=10,
                recovery_states=20,
            )

        self.assertEqual(len(ranked), 1)
        self.assertTrue(ranked[0].success)
        self.assertEqual(ranked[0].matched_signature, (2,))
        self.assertEqual(ranked[0].matched_surface_signature, (123,))
        line_solver.assert_called()
        self.assertEqual(line_solver.call_args.kwargs["surface_signature"], (123,))
        fallback.assert_not_called()

    def test_explicit_tail_oracle_ranker_uses_intermediate_solver(self) -> None:
        board = Board(["O", "O", "O", "O", "O", "I"])
        first_lock = legal_locks(board)[0]

        with patch(
            "ttr.agent.blitz.oracle.solve_oracle_intermediate_pc_completion",
            return_value=PerfectClearPlan((first_lock,)),
        ) as intermediate_solver:
            ranked = rank_explicit_tail_oracle_first_locks(
                board,
                (),
                horizons=(5,),
                candidate_limit=1,
                beam_width=2,
                max_expansions=3,
                max_generated_states=4,
                max_suffix_checks=5,
                max_nodes=6,
            )

        self.assertEqual(len(ranked), 1)
        self.assertTrue(ranked[0].success)
        self.assertEqual(ranked[0].horizon, 5)
        self.assertEqual(ranked[0].solver, "direct")
        intermediate_solver.assert_called_once()
        self.assertEqual(intermediate_solver.call_args.kwargs["max_locks"], 4)
        self.assertEqual(intermediate_solver.call_args.kwargs["beam_width"], 2)
        self.assertEqual(intermediate_solver.call_args.kwargs["max_expansions"], 3)
        self.assertEqual(intermediate_solver.call_args.kwargs["max_generated_states"], 4)
        self.assertEqual(intermediate_solver.call_args.kwargs["max_suffix_checks"], 5)
        self.assertEqual(intermediate_solver.call_args.kwargs["max_nodes"], 6)
        self.assertFalse(intermediate_solver.call_args.kwargs["cache_locks"])

    def test_policy_entry_round_trip_preserves_loop_reentry_metadata(self) -> None:
        entry = BlitzPolicyEntry(
            observation=PcRouteObservation(
                current="O",
                hold=None,
                preview=("O", "O", "O", "O", "I"),
                next_queue_bag_index=1,
            ),
            action=BlitzPolicyAction(
                piece="O",
                rot=0,
                row=39,
                col=4,
                inputs=("hardDrop",),
                source="finite-horizon-legal-pc",
                guaranteed=True,
            ),
            lock_count=15,
            lines_cleared=6,
            start_bag_index=1,
            recovery="loop-reentry",
            loop_reentry=True,
            exact_reentries=1,
            family_reentries=2,
            phase_reentries=3,
        )

        loaded = policy_from_data(policy_to_data(BlitzPolicy((entry,))))

        self.assertEqual(loaded.entries, (entry,))

    def test_legal_guarantee_policy_classifies_loop_reentry(self) -> None:
        board = Board(["O", "O", "O", "O", "O", "I"])
        observation_after_pc = PcRouteObservation(
            current="I",
            hold=None,
            preview=(),
            next_queue_bag_index=6,
        )
        library = PcTransitionLibrary((
            PcRoute(
                "next-loop",
                (),
                observation_after_pc,
            ),
        ))

        policy = build_visible_boundary_legal_guarantee_policy(
            (board,),
            unseen_length=0,
            max_locks=5,
            route_library=library,
            candidate_limit=20,
            geometry_nodes=1000,
            verification_nodes=5000,
        )

        self.assertEqual(len(policy.entries), 1)
        self.assertTrue(policy.entries[0].loop_reentry)
        self.assertEqual(policy.entries[0].recovery, "loop-reentry")
        self.assertEqual(policy.entries[0].exact_reentries, 1)

    def test_multi_horizon_policy_prefers_loop_reentry_then_shorter_horizon(self) -> None:
        board = Board(["O", "O", "O", "O", "O", "I"])
        library = PcTransitionLibrary((
            PcRoute(
                "next-loop",
                (),
                PcRouteObservation(
                    current="I",
                    hold=None,
                    preview=(),
                    next_queue_bag_index=6,
                ),
            ),
        ))

        policy = build_visible_boundary_multi_horizon_policy(
            (board,),
            unseen_length=0,
            horizons=(5, 10),
            route_library=library,
            candidate_limit=20,
            geometry_nodes=1000,
            verification_nodes=5000,
        )

        self.assertEqual(len(policy.entries), 1)
        self.assertEqual(policy.entries[0].lock_count, 5)
        self.assertTrue(policy.entries[0].loop_reentry)

    def test_partitioned_policy_exports_only_common_visible_action(self) -> None:
        board = Board(["L"])
        board.hold = "O"
        board._queue = list("IZOZT")
        board.pieces_dealt = 5
        observation = PcRouteObservation(
            current="L",
            hold="O",
            preview=tuple("IZOZT"),
            next_queue_bag_index=5,
        )
        common_action = BlitzPolicyAction(
            piece="O",
            rot=0,
            row=39,
            col=4,
            inputs=("hold", "hardDrop"),
            source="test-common",
            guaranteed=True,
        )
        decoy_action = BlitzPolicyAction(
            piece="L",
            rot=0,
            row=39,
            col=0,
            inputs=("moveLeft", "hardDrop"),
            source="test-decoy",
            guaranteed=True,
        )

        def entry(action: BlitzPolicyAction) -> BlitzPolicyEntry:
            return BlitzPolicyEntry(
                observation=observation,
                action=action,
                lock_count=7,
                lines_cleared=2,
                start_bag_index=5,
                recovery="loop-reentry",
                loop_reentry=True,
                exact_reentries=1,
                family_reentries=2,
                phase_reentries=3,
            )

        expected_prefixes = tuple(
            prefix
            for prefix, _count in possible_unseen_prefix_counts(
                VisibleBlitzState(
                    current="L",
                    hold="O",
                    preview=tuple("IZOZT"),
                    next_queue_bag_index=5,
                    pieces_dealt=5,
                ),
                length=2,
                prefix_length=1,
            )
        )
        calls: list[tuple[str, ...]] = []

        def fake_builder(_boards: tuple[Board, ...], **kwargs: object) -> BlitzPolicy:
            prefix = kwargs["tail_prefix"]
            assert isinstance(prefix, tuple)
            calls.append(prefix)
            if prefix == ("I",):
                return BlitzPolicy((entry(decoy_action), entry(common_action)))
            return BlitzPolicy((entry(common_action),))

        with patch(
            "ttr.agent.blitz.policy.build_visible_boundary_legal_guarantee_policy",
            side_effect=fake_builder,
        ):
            policy = build_partitioned_visible_boundary_policy(
                (board,),
                unseen_length=2,
                partition_length=1,
                horizons=(7,),
                candidate_limit=2,
                max_partition_tails=10,
            )

        self.assertEqual(tuple(calls), expected_prefixes)
        self.assertEqual(len(policy.entries), 1)
        aggregate = policy.entries[0]
        self.assertEqual(aggregate.action.final_state, common_action.final_state)
        self.assertEqual(aggregate.action.inputs, common_action.inputs)
        self.assertEqual(
            aggregate.action.source,
            "partitioned-finite-horizon-legal-pc",
        )
        self.assertEqual(aggregate.exact_reentries, len(expected_prefixes))
        self.assertEqual(aggregate.family_reentries, 2 * len(expected_prefixes))
        self.assertEqual(aggregate.phase_reentries, 3 * len(expected_prefixes))
        self.assertTrue(aggregate.loop_reentry)

    def test_partitioned_policy_scan_can_process_bounded_slice(self) -> None:
        board = Board(["L"])
        board.hold = "O"
        board._queue = list("IZOZT")
        board.pieces_dealt = 5
        observation = PcRouteObservation(
            current="L",
            hold="O",
            preview=tuple("IZOZT"),
            next_queue_bag_index=5,
        )
        action = BlitzPolicyAction(
            piece="O",
            rot=0,
            row=39,
            col=4,
            inputs=("hold", "hardDrop"),
            source="test-common",
            guaranteed=True,
        )
        expected_prefixes = tuple(
            prefix
            for prefix, _count in possible_unseen_prefix_counts(
                VisibleBlitzState(
                    current="L",
                    hold="O",
                    preview=tuple("IZOZT"),
                    next_queue_bag_index=5,
                    pieces_dealt=5,
                ),
                length=2,
                prefix_length=1,
            )
        )
        calls: list[tuple[str, ...]] = []

        def fake_builder(_boards: tuple[Board, ...], **kwargs: object) -> BlitzPolicy:
            prefix = kwargs["tail_prefix"]
            assert isinstance(prefix, tuple)
            calls.append(prefix)
            return BlitzPolicy((
                BlitzPolicyEntry(
                    observation=observation,
                    action=action,
                    lock_count=7,
                    lines_cleared=2,
                    start_bag_index=5,
                    exact_reentries=1,
                ),
            ))

        with patch(
            "ttr.agent.blitz.policy.build_visible_boundary_legal_guarantee_policy",
            side_effect=fake_builder,
        ):
            scan = scan_partitioned_visible_boundary_policy(
                board,
                unseen_length=2,
                partition_length=1,
                horizons=(7,),
                candidate_limit=1,
                max_partition_tails=10,
                partition_offset=1,
                partition_limit=2,
            )

        self.assertEqual(tuple(calls), expected_prefixes[1:3])
        self.assertFalse(scan.complete)
        self.assertEqual(scan.partition_offset, 1)
        self.assertEqual(scan.checked_partitions, 2)
        self.assertEqual(scan.total_partitions, len(expected_prefixes))
        self.assertEqual(len(scan.common_entries), 1)
        self.assertEqual(scan.common_entries[0].exact_reentries, 2)

    def test_run_blitz_bot_seed_api_loads_policy_json(self) -> None:
        queue = generate_sequence(12345, 40)
        board = Board(queue)
        first_lock = legal_locks(board)[0]
        policy = BlitzPolicy((
            BlitzPolicyEntry(
                observation=PcRouteObservation(
                    current=queue[0],
                    hold=None,
                    preview=tuple(queue[1:6]),
                    next_queue_bag_index=1,
                ),
                action=BlitzPolicyAction(
                    piece=first_lock.piece,
                    rot=first_lock.final_rot,
                    row=first_lock.final_row,
                    col=first_lock.final_col,
                    inputs=first_lock.input_sequence,
                    source="test",
                    route_name=None,
                    guaranteed=True,
                ),
                lock_count=1,
                lines_cleared=first_lock.lines_cleared,
                start_bag_index=1,
            ),
        ))

        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            save_blitz_policy_json(policy, path)
            loaded = load_blitz_policy_json(path)
            result = run_blitz_bot_seed(
                12345,
                policy_json=path,
                config=BlitzBotConfig(fallback_width=10),
                queue_len=40,
                max_pieces=1,
            )

        self.assertEqual(len(loaded.entries), 1)
        self.assertEqual(
            (
                result.records[0].piece,
                result.records[0].final_rot,
                result.records[0].final_row,
                result.records[0].final_col,
            ),
            first_lock.final_state,
        )

    def test_blitz_live_bot_accepts_primitive_visible_snapshot(self) -> None:
        board = Board(["T", "I", "O", "S", "Z", "J", "L", "L"])
        snapshot = visible_snapshot(
            grid=board.grid[20:],
            current="T",
            hold=None,
            preview=("I", "O", "S", "Z", "J"),
            next_queue_bag_index=1,
        )
        bot = BlitzLiveBot(config=BlitzBotConfig(fallback_width=10))

        decision = bot.choose(snapshot)

        self.assertIsNotNone(decision)
        assert decision is not None
        replayed = replay_inputs(board, decision.inputs)
        self.assertEqual(replayed.lock_history[-1][:4], (decision.piece, decision.rot, decision.row, decision.col))

    def test_blitz_live_bot_can_load_policy_json(self) -> None:
        queue = generate_sequence(12345, 40)
        board = Board(queue)
        first_lock = legal_locks(board)[0]
        policy = BlitzPolicy((
            BlitzPolicyEntry(
                observation=PcRouteObservation(
                    current=queue[0],
                    hold=None,
                    preview=tuple(queue[1:6]),
                    next_queue_bag_index=1,
                ),
                action=BlitzPolicyAction(
                    piece=first_lock.piece,
                    rot=first_lock.final_rot,
                    row=first_lock.final_row,
                    col=first_lock.final_col,
                    inputs=first_lock.input_sequence,
                    source="test",
                    route_name=None,
                    guaranteed=True,
                ),
                lock_count=1,
                lines_cleared=first_lock.lines_cleared,
                start_bag_index=1,
            ),
        ))

        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            save_blitz_policy_json(policy, path)
            bot = BlitzLiveBot.from_policy_json(path)
            decision = bot.choose(visible_snapshot(
                grid=board.grid,
                current=queue[0],
                hold=None,
                preview=tuple(queue[1:6]),
                next_queue_bag_index=1,
            ))

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual((decision.piece, decision.rot, decision.row, decision.col), first_lock.final_state)

    def test_blitz_live_bot_preserves_route_progress_across_preview_refresh(self) -> None:
        board = Board(["L", "I", "Z", "O", "Z", "T", "J", "S", "O"])
        first_lock = next(lock for lock in legal_locks(board) if lock.piece == "L")
        second_lock = legal_locks(first_lock.board)[0]
        route = PcRoute(
            "live-route",
            (
                PcTarget(
                    first_lock.piece,
                    first_lock.final_rot,
                    first_lock.final_row,
                    first_lock.final_col,
                    first_lock.lines_cleared,
                    expected_spin_kind=first_lock.board.lock_metadata[-1].spin_kind,
                ),
                PcTarget(
                    second_lock.piece,
                    second_lock.final_rot,
                    second_lock.final_row,
                    second_lock.final_col,
                    second_lock.lines_cleared,
                    expected_spin_kind=second_lock.board.lock_metadata[-1].spin_kind,
                ),
            ),
            PcRouteObservation(
                current="L",
                hold=None,
                preview=("I", "Z", "O", "Z", "T"),
                next_queue_bag_index=1,
            ),
        )
        bot = BlitzLiveBot(routes=(route,))

        first = bot.choose(
            visible_snapshot(
                grid=board.grid,
                current="L",
                hold=None,
                preview=("I", "Z", "O", "Z", "T"),
                next_queue_bag_index=1,
            )
        )
        self.assertIsNotNone(first)
        assert first is not None
        actual_after_first = replay_inputs(board, first.inputs)
        second = bot.choose(visible_snapshot(
            grid=actual_after_first.grid,
            current=actual_after_first.current.piece if actual_after_first.current else None,
            hold=actual_after_first.hold,
            preview=tuple(actual_after_first._queue[:5]),
            next_queue_bag_index=actual_after_first.pieces_dealt % 7,
        ))

        self.assertIsNotNone(second)
        assert second is not None
        self.assertEqual((first.piece, first.rot, first.row, first.col), first_lock.final_state)
        self.assertEqual((second.piece, second.rot, second.row, second.col), second_lock.final_state)

    def test_blitz_session_keeps_hidden_queue_out_of_visible_records(self) -> None:
        queue = ["I", "T", "O", "S", "Z", "J", "L", "I", "I", "I"]
        session = BlitzSession(queue, fallback_width=10)
        record = session.step()

        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(record.visible_state.visible_sequence, ("I", "T", "O", "S", "Z", "J"))
        self.assertGreater(len(session.board._queue), 0)

    def test_blitz_session_reports_empty_boundary_without_library_route(self) -> None:
        queue = ["I", "T", "O", "S", "Z", "J", "L"]
        initial = visible_blitz_state(Board(queue))
        unavailable = PcRoute(
            "unavailable",
            (),
            PcRouteObservation(
                current="L",
                hold=None,
                preview=initial.preview,
                next_queue_bag_index=initial.next_queue_bag_index,
            ),
        )
        session = BlitzSession(queue, pc_routes=(unavailable,), fallback_width=10)

        self.assertIsNotNone(session.step())
        self.assertEqual(session.unsupported_pc_boundaries, [initial])

    def test_blitz_session_selects_and_scores_immediate_visible_pc(self) -> None:
        session = BlitzSession(["I", "T", "O", "S", "Z", "J", "L"])
        session.board = _ready_quad_board()

        record = session.step()

        self.assertIsNotNone(record)
        assert record is not None
        self.assertIsNotNone(record.pc_plan)
        self.assertTrue(record.all_clear)
        self.assertEqual(record.lines_cleared, 4)
        self.assertGreaterEqual(record.total_score, 4300)

    def test_blitz_standard_pco_seed_scores_verified_all_clear_with_sonic_tuck(self) -> None:
        session = BlitzSession(
            generate_sequence(1473, 30),
            pc_nodes=1000,
            handling=WESTL_HANDLING,
        )

        result = session.run(max_pieces=10)

        self.assertEqual(result.all_clears, 1)
        self.assertEqual(result.score, 8971)
        self.assertEqual(result.total_frames, 52)
        self.assertEqual(result.total_kappa, 28)
        self.assertEqual(
            result.records[6].inputs,
            ("moveRight", "softDrop", "moveLeft", "hardDrop"),
        )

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

    def test_reference_blitz_replay_score_matches_recorded_result(self) -> None:
        replay = load_ttr("data/blitz/039969f5713e.ttr")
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
