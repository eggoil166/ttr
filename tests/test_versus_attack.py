"""The versus attack model and the attack-variant TBP server.

The attack numbers asserted here are the TETR.IO league values, taken from the
`ttrvs` engine's own table (`src/vs/attack.rs`, itself citing
`research/02-vs-mechanics.md` section 3) -- the harness this bot plays in. They
are pinned rather than derived so that a drift between the two shows up as a
test failure here rather than as a bot that misvalues every placement it makes.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import random
import sys
import unittest
from pathlib import Path

from ttr.agent.attack import (
    LEAGUE,
    Counters,
    attack_of_lock,
    base_attack,
    garbage_calc,
    spin_of_kind,
    surge_value,
)
from ttr.agent.heuristic import (
    garbage_cover_depth,
    garbage_hole_column,
    garbage_row_count,
    garbage_rows,
)
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.input_planner import cached_legal_locks
from ttr.board import BOARD_COLS, BOARD_ROWS, Board, LockMetadata, SpinKind


def _load_server():
    """Import `tbp_forty_l.py`, which sits at the repo root rather than in the package."""
    name = "tbp_forty_l_under_test"
    path = Path(__file__).resolve().parents[1] / "tbp_forty_l.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # `dataclass` resolves annotations through `sys.modules`, so a module that
    # is executed but never registered cannot declare one.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


SERVER = _load_server()


def _empty_grid():
    return [["" for _ in range(BOARD_COLS)] for _ in range(BOARD_ROWS)]


def _grid_from_rows(rows):
    """Bottom-anchored grid from strings of `.` (empty), `G` (garbage), `X`."""
    grid = _empty_grid()
    for offset, text in enumerate(reversed(rows)):
        row = BOARD_ROWS - 1 - offset
        for col, ch in enumerate(text):
            grid[row][col] = "" if ch == "." else ch
    return grid


class BaseAttackTable(unittest.TestCase):
    def test_plain_clears_match_the_league_table(self):
        for lines, want in [(0, 0.0), (1, 0.0), (2, 1.0), (3, 2.0), (4, 4.0), (5, 5.0)]:
            self.assertEqual(base_attack(lines, "none"), want, f"{lines} lines")

    def test_full_spins_match_the_league_table(self):
        for lines, want in [(0, 0.0), (1, 2.0), (2, 4.0), (3, 6.0), (4, 10.0), (5, 12.0)]:
            self.assertEqual(base_attack(lines, "full"), want, f"spin {lines}")

    def test_mini_spins_match_the_league_table(self):
        for lines, want in [(0, 0.0), (1, 0.0), (2, 1.0), (3, 2.0), (4, 10.0), (5, 12.0)]:
            self.assertEqual(base_attack(lines, "mini"), want, f"mini {lines}")

    def test_mini_and_full_stop_differing_at_four_lines(self):
        self.assertNotEqual(base_attack(3, "mini"), base_attack(3, "full"))
        self.assertEqual(base_attack(4, "mini"), base_attack(4, "full"))

    def test_a_quad_beats_four_singles_by_a_wide_margin(self):
        self.assertEqual(base_attack(4, "none"), 4.0)
        self.assertEqual(4 * base_attack(1, "none"), 0.0)

    def test_spin_kinds_map_onto_the_protocol_names(self):
        self.assertEqual(spin_of_kind(SpinKind.NONE), "none")
        self.assertEqual(spin_of_kind(SpinKind.MINI), "mini")
        self.assertEqual(spin_of_kind(SpinKind.FULL), "full")


class B2bAndCombo(unittest.TestCase):
    def test_the_first_difficult_clear_earns_no_bonus(self):
        # Internal b2b is 0 after the first quad, and the bonus needs > 0.
        self.assertEqual(garbage_calc(4, "none", "I", 0, 0, LEAGUE), 4.0)

    def test_a_continued_streak_is_a_flat_plus_one_at_league(self):
        # b2bchaining is off by default, so the bonus does not grow with the streak.
        self.assertEqual(garbage_calc(4, "none", "I", 1, 0, LEAGUE), 5.0)
        self.assertEqual(garbage_calc(4, "none", "I", 9, 0, LEAGUE), 5.0)

    def test_chaining_grows_the_bonus_when_it_is_enabled(self):
        chaining = LEAGUE.replace(b2b_chaining=True)
        small = garbage_calc(4, "none", "I", 1, 0, chaining)
        large = garbage_calc(4, "none", "I", 9, 0, chaining)
        self.assertGreater(large, small)

    def test_no_bonus_without_a_clear(self):
        self.assertEqual(garbage_calc(0, "none", "I", 5, 0, LEAGUE), 0.0)

    def test_the_combo_multiplier_scales_the_whole_clear(self):
        self.assertEqual(garbage_calc(2, "none", "S", 0, 1, LEAGUE), 1.25)

    def test_the_combo_floor_carries_a_clear_that_is_worth_nothing(self):
        # A single is worth 0, so the multiplier alone would leave it at 0; the
        # logarithmic floor is what makes a long single combo send anything.
        self.assertEqual(garbage_calc(1, "none", "S", 0, 1, LEAGUE), 0.0)
        self.assertGreater(garbage_calc(1, "none", "S", 0, 4, LEAGUE), 1.0)


class CounterPipeline(unittest.TestCase):
    def test_counters_start_at_minus_one(self):
        self.assertEqual(Counters().combo, -1)
        self.assertEqual(Counters().b2b, -1)

    def test_a_clear_advances_the_combo_and_a_blank_lock_resets_it(self):
        after, _ = Counters().apply_lock(2, "none", False, LEAGUE)
        self.assertEqual(after.combo, 0)
        after, _ = after.apply_lock(2, "none", False, LEAGUE)
        self.assertEqual(after.combo, 1)
        after, _ = after.apply_lock(0, "none", False, LEAGUE)
        self.assertEqual(after.combo, -1)

    def test_a_non_difficult_clear_breaks_the_streak(self):
        after, _ = Counters().apply_lock(4, "none", False, LEAGUE)
        self.assertEqual(after.b2b, 0)
        after, broke = after.apply_lock(2, "none", False, LEAGUE)
        self.assertEqual(after.b2b, -1)
        self.assertEqual(broke, 0)

    def test_a_blank_lock_leaves_the_streak_alone(self):
        after, _ = Counters().apply_lock(4, "none", False, LEAGUE)
        after, broke = after.apply_lock(0, "none", False, LEAGUE)
        self.assertEqual(after.b2b, 0)
        self.assertIsNone(broke)

    def test_a_surge_only_fires_once_the_streak_was_charged(self):
        # The threshold is on the *displayed* streak, which is internal + 1: an
        # internal 3 displays as 4 and is one short.
        self.assertEqual(surge_value(3, 1.0, LEAGUE), 0)
        self.assertEqual(surge_value(4, 1.0, LEAGUE), 4)
        self.assertEqual(surge_value(5, 1.0, LEAGUE), 5)
        self.assertEqual(surge_value(None, 1.0, LEAGUE), 0)

    def test_no_surge_when_charging_is_off(self):
        self.assertEqual(surge_value(9, 1.0, LEAGUE.replace(b2b_charge_at=None)), 0)


class LockAttack(unittest.TestCase):
    def test_a_lone_quad_sends_four(self):
        _, sent = attack_of_lock(
            Counters(), lines=4, spin="none", piece="I", opts=LEAGUE
        )
        self.assertEqual(sent, 4)

    def test_a_lone_single_sends_nothing(self):
        _, sent = attack_of_lock(
            Counters(), lines=1, spin="none", piece="L", opts=LEAGUE
        )
        self.assertEqual(sent, 0)

    def test_clearing_garbage_with_a_quad_earns_the_special_bonus(self):
        _, plain = attack_of_lock(
            Counters(), lines=4, spin="none", piece="I", garbage_cleared=0, opts=LEAGUE
        )
        _, dug = attack_of_lock(
            Counters(), lines=4, spin="none", piece="I", garbage_cleared=2, opts=LEAGUE
        )
        self.assertEqual(dug - plain, 1)

    def test_a_garbage_clearing_double_earns_no_special_bonus(self):
        _, plain = attack_of_lock(
            Counters(), lines=2, spin="none", piece="L", garbage_cleared=0, opts=LEAGUE
        )
        _, dug = attack_of_lock(
            Counters(), lines=2, spin="none", piece="L", garbage_cleared=2, opts=LEAGUE
        )
        self.assertEqual(dug, plain)

    def test_a_perfect_clear_adds_its_own_packet(self):
        _, sent = attack_of_lock(
            Counters(),
            lines=4,
            spin="none",
            piece="I",
            perfect_clear=True,
            opts=LEAGUE,
        )
        self.assertEqual(sent, 4 + 5)

    def test_attack_is_floored_not_rounded(self):
        # A double on a one-combo is 1.25, which the league round mode floors.
        counters = Counters(combo=0, b2b=-1)
        _, sent = attack_of_lock(counters, lines=2, spin="none", piece="S", opts=LEAGUE)
        self.assertEqual(sent, 1)


class DownstackFeatures(unittest.TestCase):
    def test_a_clean_board_owes_nothing(self):
        grid = _grid_from_rows(["XXXX......", "XXXXXX...."])
        self.assertEqual(garbage_rows(grid), [])
        self.assertEqual(garbage_row_count(grid), 0)
        self.assertEqual(garbage_cover_depth(grid), 0)

    def test_garbage_rows_are_found_by_their_glyph(self):
        grid = _grid_from_rows(["XXX.......", "GGGG.GGGGG", "GGGG.GGGGG"])
        self.assertEqual(garbage_row_count(grid), 2)
        self.assertEqual(garbage_rows(grid), [BOARD_ROWS - 2, BOARD_ROWS - 1])

    def test_the_hole_column_is_the_gap_in_a_garbage_row(self):
        grid = _grid_from_rows(["GGGG.GGGGG"])
        self.assertEqual(garbage_hole_column(grid, BOARD_ROWS - 1), 4)

    def test_a_garbage_row_with_no_gap_has_no_hole_column(self):
        grid = _grid_from_rows(["GGGGGGGGGG"])
        self.assertIsNone(garbage_hole_column(grid, BOARD_ROWS - 1))

    def test_stacking_over_the_hole_column_is_the_digging_debt(self):
        clear = _grid_from_rows(["XXXX.XXXX.", "GGGG.GGGGG"])
        self.assertEqual(garbage_cover_depth(clear), 0)
        buried = _grid_from_rows(["XXXXXXXXX.", "XXXXXXXXX.", "GGGG.GGGGG"])
        self.assertEqual(garbage_cover_depth(buried), 2)

    def test_debt_is_summed_over_every_garbage_row(self):
        # Two garbage rows sharing a hole column, with one cell stacked over it.
        grid = _grid_from_rows(["XXXXX.....", "GGGG.GGGGG", "GGGG.GGGGG"])
        self.assertEqual(garbage_cover_depth(grid), 2)

    def test_a_covered_hole_column_still_counts_when_the_cover_is_garbage(self):
        # Messiness can shift the hole between rows, burying the lower one.
        grid = _grid_from_rows(["GGGGG.GGGG", "GGGG.GGGGG"])
        self.assertEqual(garbage_cover_depth(grid), 1)


# A deterministic queue, so the traces below are reproducible without dragging
# the engine's own bag generator into a test about the search.
def _bag_queue(seed: int, bags: int) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    for _ in range(bags):
        bag = list("IOTSZJL")
        rng.shuffle(bag)
        out.extend(bag)
    return out


def _play(chooser, pieces, depth, width, **kwargs):
    """Self-play `pieces` locks, returning the placements and the final board."""
    board = Board(_bag_queue(1234, 6))
    trace = []
    for _ in range(pieces):
        lock = chooser(board, depth, width, **kwargs)
        if lock is None:
            break
        trace.append((lock.piece, lock.final_rot, lock.final_row, lock.final_col))
        board = lock.board
    return trace, board


class EfficiencyVariantIsPinned(unittest.TestCase):
    """The efficiency baseline is a measured quantity. It must not move.

    Pinned as self-play traces rather than as a re-statement of its scoring
    formula. A restatement only pins the argmax, which survives a weight moving
    by a tenth; a twenty-lock trace does not, and it is the placements the
    published 49-pieces-to-one-line result was actually measured from.
    """

    # Depth 1, so `next_pieces` is constant and the trace is sensitive to the
    # per-clear, keypress, frame and board terms.
    DEPTH_1_TRACE = [
        ("O", 0, 39, 4), ("J", 0, 39, 7), ("T", 0, 39, 2), ("Z", 3, 38, 1),
        ("S", 1, 38, 8), ("L", 2, 38, 4), ("T", 3, 38, 7), ("I", 0, 38, 4),
        ("O", 0, 37, 4), ("S", 3, 38, 2), ("I", 3, 37, 0), ("Z", 0, 38, 8),
        ("L", 3, 38, 9), ("Z", 0, 39, 2), ("J", 1, 38, 6), ("O", 0, 38, 4),
        ("T", 3, 38, 3), ("S", 0, 38, 1), ("J", 3, 37, 9), ("I", 1, 37, 6),
    ]

    # Depth 2, which is the only way the per-piece term is visible at all: at
    # depth 1 every candidate pays it once and it cancels out of the ranking.
    DEPTH_2_TRACE = [
        ("O", 0, 39, 0), ("J", 0, 39, 3), ("Z", 0, 39, 5), ("T", 2, 37, 3),
        ("I", 0, 38, 7), ("S", 0, 38, 1), ("L", 1, 38, 7), ("S", 1, 38, 8),
        ("O", 0, 37, 1), ("T", 3, 38, 5),
    ]

    def test_the_one_ply_trace_is_unchanged(self):
        trace, board = _play(SERVER.choose_efficiency, 20, 1, 40)
        self.assertEqual(trace, self.DEPTH_1_TRACE)
        self.assertEqual(board.lines_cleared, 7)

    def test_the_two_ply_trace_is_unchanged(self):
        trace, _ = _play(SERVER.choose_efficiency, 10, 2, 12)
        self.assertEqual(trace, self.DEPTH_2_TRACE)

    def test_the_choice_is_deterministic_on_a_fixed_queue(self):
        board = Board(["I", "O", "T", "S", "Z", "J", "L"])
        again = Board(["I", "O", "T", "S", "Z", "J", "L"])
        self.assertEqual(
            SERVER.choose_efficiency(board, 2, 80).final_state,
            SERVER.choose_efficiency(again, 2, 80).final_state,
        )

    def test_the_attack_variant_is_a_separate_function(self):
        self.assertIsNot(SERVER.choose_efficiency, SERVER.choose_attack)

    def test_the_attack_variant_plays_a_different_game(self):
        # Not a claim that either is better -- only that the A/B has two arms.
        efficiency, _ = _play(SERVER.choose_efficiency, 20, 1, 40)
        attack, _ = _play(
            SERVER.choose_attack, 20, 1, 40, state=SERVER.AttackState()
        )
        self.assertNotEqual(efficiency, attack)


class AttackVariantBehaviour(unittest.TestCase):
    """Where the two objectives actually part company.

    Each fixture here was found by running both variants over generated
    positions and keeping the ones where they disagree, so the assertions are
    about a difference that exists rather than one that ought to.
    """

    def _quad_ready_board(self, queue):
        """Nine columns four deep with an open well at column 9."""
        board = Board(list(queue))
        for row in range(BOARD_ROWS - 4, BOARD_ROWS):
            for col in range(BOARD_COLS - 1):
                board.grid[row][col] = "X"
        return board

    def _cheese_board(self, garbage, hole, heights, queue):
        """`garbage` rows holed at `hole`, under a stack of the given heights."""
        board = Board(list(queue))
        for offset in range(garbage):
            row = BOARD_ROWS - 1 - offset
            for col in range(BOARD_COLS):
                board.grid[row][col] = "G"
            board.grid[row][hole] = ""
        base = BOARD_ROWS - garbage
        for col, height in enumerate(heights):
            for offset in range(height):
                board.grid[base - 1 - offset][col] = "X"
        return board

    def test_it_takes_the_quad_when_the_well_is_ready(self):
        lock = SERVER.choose_attack(
            self._quad_ready_board(["I", "O", "T", "S"]), 1, 40, SERVER.AttackState()
        )
        self.assertEqual(lock.lines_cleared, 4)

    def test_it_refuses_a_single_that_would_bury_the_dig_column(self):
        # Four garbage rows holed at column 9, under an uneven stack. A T fits
        # the notch over the hole and clears one row -- and leaves the three
        # rows below it capped six cells deep, which is the "clears singles and
        # drowns" failure in miniature. The attack objective must decline it.
        heights = [2, 3, 2, 2, 0, 0, 0, 0, 2, 2]
        queue = ["Z", "T", "O", "I", "S"]
        chosen = SERVER.choose_attack(
            self._cheese_board(4, 7, heights, queue), 1, 40, SERVER.AttackState()
        )
        self.assertEqual(garbage_cover_depth(chosen.board.grid), 0)

    def test_the_efficiency_baseline_takes_that_single_and_buries_it(self):
        # The other half of the same fixture, which is what makes the one above
        # a measurement rather than a tautology.
        heights = [2, 3, 2, 2, 0, 0, 0, 0, 2, 2]
        queue = ["Z", "T", "O", "I", "S"]
        chosen = SERVER.choose_efficiency(
            self._cheese_board(4, 7, heights, queue), 1, 40
        )
        self.assertEqual(chosen.lines_cleared, 1)
        self.assertEqual(garbage_cover_depth(chosen.board.grid), 6)

    def test_it_digs_the_garbage_out_when_the_column_is_open(self):
        # Three garbage rows holed at column 0 with nothing over it: the I goes
        # down the hole and takes all three.
        heights = [0, 0, 2, 0, 2, 0, 2, 0, 2, 0]
        chosen = SERVER.choose_attack(
            self._cheese_board(3, 0, heights, ["I", "J", "O", "T", "S"]),
            1,
            40,
            SERVER.AttackState(),
        )
        self.assertEqual(chosen.lines_cleared, 3)
        self.assertEqual(garbage_row_count(chosen.board.grid), 0)

    def test_the_search_sees_garbage_through_the_locks_it_enumerates(self):
        # `LegalLock.new_grid` is the planner's *boolean* grid, so every garbage
        # glyph is gone from it. A search that counts garbage there sees a clean
        # board after every lock, silently: the dig term goes to zero and the
        # garbage-clearing bonus fires on clears that touched no garbage at all.
        #
        # This is the second case. Four garbage rows holed at column 9 sit under
        # four stack rows holed at column 0, so an I down column 0 is a quad that
        # clears no garbage whatsoever.
        board = self._cheese_board(4, 9, [0] * BOARD_COLS, ["I", "O", "T", "S"])
        for offset in range(4):
            row = BOARD_ROWS - 5 - offset
            for col in range(1, BOARD_COLS):
                board.grid[row][col] = "X"
        lock = next(
            l
            for l in cached_legal_locks(
                board, allow_hold=True, handling=DEFAULT_HANDLING
            )
            if l.lines_cleared == 4
        )
        self.assertEqual(garbage_row_count(lock.new_grid), 0, "boolean grid, as ever")
        self.assertEqual(garbage_row_count(lock.board.grid), 4, "the garbage remains")
        _, sent = SERVER._lock_attack(lock, Counters(), garbage_row_count(board.grid))
        self.assertEqual(sent, 4, "a quad, with no garbage bonus it did not earn")

    def test_the_state_tracks_counters_across_locks(self):
        state = SERVER.AttackState()
        after = state.after(lines=4, spin="none", piece="I")
        self.assertEqual(after.counters.b2b, 0)
        self.assertEqual(after.counters.combo, 0)


class ReconcilingWhatTheFrontendPlayed(unittest.TestCase):
    """`resolve` has to reproduce anything the engine can play, not just what we
    would have suggested. Getting that wrong loses the whole rest of the game.
    """

    def _overhang_board(self):
        """Columns 2-9 four deep, with a roof over column 0's shaft.

        Column 0 can only be filled by dropping down column 1 and sliding
        across, which is a tuck no hard drop reaches.
        """
        board = Board(["I", "O", "T", "S"])
        for col in range(2, BOARD_COLS):
            for row in range(BOARD_ROWS - 4, BOARD_ROWS):
                board.grid[row][col] = "X"
        board.grid[BOARD_ROWS - 5][0] = "X"
        return board

    def test_the_tuck_really_is_out_of_reach_of_a_hard_drop(self):
        board = self._overhang_board()
        hard = {
            lock.final_state
            for lock in cached_legal_locks(
                board,
                allow_hold=True,
                handling=DEFAULT_HANDLING,
                include_soft_drop=False,
            )
        }
        self.assertNotIn(("I", 3, 37, 0), hard)

    def test_resolve_reproduces_a_tuck_the_search_would_never_suggest(self):
        board = self._overhang_board()
        location = SERVER.to_location("I", 3, 37, 0)
        self.assertEqual(
            SERVER.matching_locks(board, location, include_soft_drop=False), []
        )
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream):
            lock = SERVER.resolve(board, location)
        self.assertIsNotNone(lock, "the frontend can play this and so must we")
        self.assertEqual(lock.final_state, ("I", 3, 37, 0))
        self.assertIn("only via the soft-drop enumeration", stream.getvalue())

    def test_resolve_still_returns_nothing_for_a_placement_that_is_truly_illegal(self):
        # Floating in mid-air over the well. Neither enumeration reaches it, and
        # a fallback that started inventing locks would be worse than the bug.
        board = self._overhang_board()
        location = SERVER.to_location("I", 3, 20, 0)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(SERVER.resolve(board, location))


class ClutchSpawns(unittest.TestCase):
    """The rule our own engine does not have, and the desync it caused.

    TETR.IO runs `clutch` on by default: a piece that spawns inside the stack is
    pushed up until it fits, but only right after a line clear. `ttr.Board`
    calls that a topout.
    """

    def _buried_spawn(self, *, cleared: int):
        """A board whose stack reaches above the spawn row, current piece included."""
        board = Board(["I", "O", "T", "S", "Z", "J", "L"])
        for row in range(BOARD_ROWS - 25, BOARD_ROWS):
            for col in range(BOARD_COLS):
                board.grid[row][col] = "X"
            board.grid[row][9] = ""
        board.lock_metadata.append(
            LockMetadata(
                piece="O",
                rot=0,
                row=BOARD_ROWS - 1,
                col=0,
                lines_cleared=cleared,
                hard_drop_cells=0,
                soft_drop_cells=0,
                all_clear=False,
                spin_kind=SpinKind.NONE,
                last_rotation_delta=None,
                last_rotation_kick_index=None,
                last_rotation_kick=None,
            )
        )
        return board

    def test_a_buried_spawn_really_does_overlap(self):
        board = self._buried_spawn(cleared=1)
        self.assertTrue(SERVER.overlaps_stack(board, board.current))

    def test_the_piece_after_a_clear_is_lifted_clear_of_the_stack(self):
        board = self._buried_spawn(cleared=1)
        before = board.current.row
        self.assertTrue(SERVER.clutch_lift(board))
        self.assertLess(board.current.row, before)
        self.assertFalse(SERVER.overlaps_stack(board, board.current))

    def test_a_lifted_spawn_can_actually_be_played_from(self):
        buried = self._buried_spawn(cleared=1)
        stuck = len(
            cached_legal_locks(buried, allow_hold=True, handling=DEFAULT_HANDLING)
        )
        lifted = self._buried_spawn(cleared=1)
        SERVER.clutch_lift(lifted)
        freed = len(
            cached_legal_locks(lifted, allow_hold=True, handling=DEFAULT_HANDLING)
        )
        self.assertGreater(
            freed, stuck, "the whole point is reaching placements we could not"
        )

    def test_a_spawn_that_did_not_follow_a_clear_is_left_where_it_is(self):
        # The engine's own gate. Rescuing every buried spawn would model a game
        # that never tops out, which is a different kind of wrong.
        board = self._buried_spawn(cleared=0)
        row = board.current.row
        self.assertFalse(SERVER.clutch_lift(board))
        self.assertEqual(board.current.row, row)

    def test_a_resync_lifts_without_asking_about_the_previous_clear(self):
        # `start` hands us a position the engine is already playing from, and
        # carries no record of what the last lock did.
        rows = [[None] * BOARD_COLS for _ in range(BOARD_ROWS)]
        for offset in range(25):
            rows[offset] = ["X"] * BOARD_COLS
            rows[offset][9] = None
        board = SERVER.board_from_start(
            {
                "type": "start",
                "hold": None,
                "queue": ["I", "O", "T"],
                "combo": 0,
                "back_to_back": False,
                "board": rows,
            }
        )
        self.assertFalse(SERVER.overlaps_stack(board, board.current))

    def test_advance_rescues_the_spawn_the_move_left_buried(self):
        # Wiring, pinned with a spy rather than a position: the situation needs
        # a stack tall enough to bury the spawn, which no generated fixture
        # reproduces alongside a reachable clearing move. What the spy pins is
        # the part that matters -- that the lift happens, and that it is
        # ungated, since a `play` proves the engine's spawn succeeded whatever
        # our record of the previous lock says.
        board = Board(["I", "O", "T", "S", "Z", "J", "L"])
        lock = cached_legal_locks(
            board, allow_hold=True, handling=DEFAULT_HANDLING
        )[0]
        move = {"location": SERVER.to_location(*lock.final_state), "spin": "none"}
        seen = []
        original = SERVER.clutch_lift
        SERVER.clutch_lift = lambda b, **kw: seen.append((b, kw)) or original(b, **kw)
        try:
            advanced, _ = SERVER.advance(board, move)
        finally:
            SERVER.clutch_lift = original
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0][0], advanced)
        self.assertEqual(
            seen[0][1],
            {"require_clear": False},
            "a play message is evidence the engine's spawn succeeded",
        )

    def test_advance_reports_and_declines_a_move_it_cannot_follow(self):
        board = Board(["I", "O", "T"])
        move = {"location": SERVER.to_location("I", 0, 5, 4), "spin": "none"}
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream):
            self.assertIsNone(SERVER.advance(board, move))
        self.assertIn("cannot reproduce played", stream.getvalue())
        self.assertIn("ours 39:", stream.getvalue())

    def test_a_spawn_that_fits_is_not_moved(self):
        board = Board(["I", "O", "T"])
        row = board.current.row
        self.assertFalse(SERVER.clutch_lift(board))
        self.assertEqual(board.current.row, row)


class DivergenceReporting(unittest.TestCase):
    def _start(self, rows=None):
        return {
            "type": "start",
            "hold": None,
            "queue": ["I", "O", "T"],
            "combo": 0,
            "back_to_back": False,
            "board": rows or [[None] * BOARD_COLS for _ in range(BOARD_ROWS)],
        }

    def test_stack_cells_ignores_garbage(self):
        grid = _grid_from_rows(["XX........", "GGGG.GGGGG"])
        self.assertEqual(SERVER.stack_cells(grid), 2)

    def test_a_row_of_garbage_a_piece_landed_in_counts_only_the_piece(self):
        grid = _grid_from_rows(["GGGGLGGGGG"])
        self.assertEqual(SERVER.stack_cells(grid), 1)

    def test_a_resync_that_agrees_says_nothing(self):
        ours = SERVER.board_from_start(self._start())
        theirs = SERVER.board_from_start(self._start())
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream):
            SERVER.report_divergence(ours, theirs)
        self.assertEqual(stream.getvalue(), "")

    def test_garbage_arriving_is_not_a_divergence(self):
        # The whole point of the resync: the board changed in a way the protocol
        # cannot express, and that alone must not be reported as our mistake.
        ours = SERVER.board_from_start(self._start())
        rows = [[None] * BOARD_COLS for _ in range(BOARD_ROWS)]
        rows[0] = ["G"] * BOARD_COLS
        rows[0][3] = None
        theirs = SERVER.board_from_start(self._start(rows))
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream):
            SERVER.report_divergence(ours, theirs)
        self.assertEqual(stream.getvalue(), "")

    def test_a_mino_we_hold_and_they_do_not_is_reported(self):
        ours = SERVER.board_from_start(self._start())
        ours.grid[BOARD_ROWS - 1][0] = "L"
        theirs = SERVER.board_from_start(self._start())
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream):
            SERVER.report_divergence(ours, theirs)
        self.assertIn("desync at resync", stream.getvalue())

    def test_a_drifted_queue_is_caught_even_though_the_cell_count_agrees(self):
        # The failure that motivated the shape check: a hold inferred wrongly
        # puts the wrong piece down every turn afterwards, so the boards differ
        # in shape while holding exactly the same number of cells. Counting
        # alone reports nothing at all.
        ours = SERVER.board_from_start(self._start())
        theirs = SERVER.board_from_start(self._start())
        for col in range(4):
            ours.grid[BOARD_ROWS - 1][col] = "O"
        for col in range(4):
            theirs.grid[BOARD_ROWS - 1][col + 3] = "I"
        self.assertEqual(
            SERVER.stack_cells(ours.grid), SERVER.stack_cells(theirs.grid)
        )
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream):
            SERVER.report_divergence(ours, theirs)
        self.assertIn("desync at resync", stream.getvalue())

    def test_a_shift_that_would_push_our_stack_off_the_top_is_not_accepted(self):
        # Everything else about this lines up at a shift of one -- the rows
        # match and the new bottom row really is garbage -- but we were carrying
        # a cell in the top row, which a shift would have thrown away. Without
        # the emptiness guard this reads as agreement, and on a mostly empty
        # board some offset always does.
        ours = SERVER.board_from_start(self._start())
        ours.grid[0][0] = "O"
        ours.grid[BOARD_ROWS - 1][0] = "O"
        rows = [[None] * BOARD_COLS for _ in range(BOARD_ROWS)]
        rows[0] = ["G"] * BOARD_COLS
        rows[0][7] = None
        rows[1] = ["O"] + [None] * 9
        theirs = SERVER.board_from_start(self._start(rows))
        self.assertIsNone(SERVER.garbage_shift(ours, theirs))

    def test_a_shift_is_only_real_if_the_new_rows_are_garbage(self):
        ours = SERVER.board_from_start(self._start())
        ours.grid[BOARD_ROWS - 1][0] = "O"
        rows = [[None] * BOARD_COLS for _ in range(BOARD_ROWS)]
        rows[0] = ["L"] * 4 + [None] * 6   # a stack row, not garbage
        rows[1] = ["O"] + [None] * 9
        theirs = SERVER.board_from_start(self._start(rows))
        self.assertIsNone(SERVER.garbage_shift(ours, theirs))

    def test_garbage_under_a_stack_we_already_had_is_not_a_divergence(self):
        # Three garbage rows arriving under a stack we were already carrying.
        # Every one of our rows moves up by three, which is exactly what the
        # shift search has to recognise.
        ours = SERVER.board_from_start(self._start())
        for col in range(4):
            ours.grid[BOARD_ROWS - 1][col] = "O"
        rows = [[None] * BOARD_COLS for _ in range(BOARD_ROWS)]
        for offset in range(3):
            rows[offset] = ["G"] * BOARD_COLS
            rows[offset][7] = None
        rows[3] = ["O"] * 4 + [None] * 6
        theirs = SERVER.board_from_start(self._start(rows))
        self.assertEqual(SERVER.garbage_shift(ours, theirs), 3)
        stream = io.StringIO()
        with contextlib.redirect_stderr(stream):
            SERVER.report_divergence(ours, theirs)
        self.assertEqual(stream.getvalue(), "")


class ServerWiring(unittest.TestCase):
    def test_both_variants_are_selectable(self):
        for variant in ("efficiency", "attack"):
            args = SERVER.parse_args(["--variant", variant])
            self.assertEqual(args.variant, variant)

    def test_start_carries_the_combo_and_streak_into_the_attack_state(self):
        payload = {
            "type": "start",
            "hold": None,
            "queue": ["I", "O", "T"],
            "combo": 3,
            "back_to_back": True,
            "board": [[None] * BOARD_COLS for _ in range(BOARD_ROWS)],
        }
        state = SERVER.state_from_start(payload)
        # TBP serialises the counters as internal + 1.
        self.assertEqual(state.counters.combo, 2)
        self.assertEqual(state.counters.b2b, 0)

    def test_a_fresh_start_has_no_streak(self):
        payload = {
            "type": "start",
            "hold": None,
            "queue": ["I"],
            "combo": 0,
            "back_to_back": False,
            "board": [[None] * BOARD_COLS for _ in range(BOARD_ROWS)],
        }
        state = SERVER.state_from_start(payload)
        self.assertEqual(state.counters.combo, -1)
        self.assertEqual(state.counters.b2b, -1)

    def test_garbage_arrives_as_the_engine_glyph(self):
        rows = [[None] * BOARD_COLS for _ in range(BOARD_ROWS)]
        rows[0] = ["G"] * BOARD_COLS
        rows[0][3] = None
        payload = {
            "type": "start",
            "hold": None,
            "queue": ["I"],
            "combo": 0,
            "back_to_back": False,
            "board": rows,
        }
        board = SERVER.board_from_start(payload)
        self.assertEqual(garbage_row_count(board.grid), 1)
        self.assertEqual(garbage_hole_column(board.grid, BOARD_ROWS - 1), 3)


if __name__ == "__main__":
    unittest.main()
