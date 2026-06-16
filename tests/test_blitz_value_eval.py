import unittest

from ttr.board import BOARD_COLS, BOARD_ROWS
from ttr.agent.placer import empty_grid
from ttr.agent.blitz.value_eval import ValueWeights, choose_well, tiered_height_penalty


class WellAndHeightTest(unittest.TestCase):
    def test_choose_well_picks_shortest_column(self):
        grid = empty_grid()
        for col in range(BOARD_COLS):
            if col != 3:
                grid[BOARD_ROWS - 1][col] = True
        grid[BOARD_ROWS - 2][0] = True
        self.assertEqual(choose_well(grid), 3)

    def test_choose_well_ties_pick_lowest_index(self):
        grid = empty_grid()
        self.assertEqual(choose_well(grid), 0)

    def test_tiered_height_penalty_escalates(self):
        weights = ValueWeights()
        low = tiered_height_penalty(5, weights)
        mid = tiered_height_penalty(12, weights)
        high = tiered_height_penalty(17, weights)
        self.assertLess(mid, low)
        self.assertLess(high, mid)


if __name__ == "__main__":
    unittest.main()


from ttr.agent.blitz.value_eval import (
    cavity_cells,
    covered_cells,
    overhang_cells,
    row_transitions,
)


class HoleTaxonomyTest(unittest.TestCase):
    def _column_grid(self, col, filled_rows):
        grid = empty_grid()
        for r in filled_rows:
            grid[r][col] = True
        return grid

    def test_cavity_is_empty_cell_directly_under_filled(self):
        grid = self._column_grid(0, [BOARD_ROWS - 2])
        self.assertEqual(cavity_cells(grid), 1)

    def test_overhang_is_hole_not_directly_covered(self):
        grid = self._column_grid(0, [BOARD_ROWS - 3])
        self.assertEqual(cavity_cells(grid), 1)
        self.assertEqual(overhang_cells(grid), 1)

    def test_covered_cells_counts_filled_over_a_hole(self):
        grid = empty_grid()
        grid[BOARD_ROWS - 3][0] = True
        grid[BOARD_ROWS - 2][0] = True
        self.assertEqual(covered_cells(grid), 2)

    def test_row_transitions_counts_edges_as_filled(self):
        grid = empty_grid()
        for col in range(BOARD_COLS):
            grid[BOARD_ROWS - 1][col] = True
        expected_empty_rows = (BOARD_ROWS - 1) * 2
        self.assertEqual(row_transitions(grid), expected_empty_rows)


from ttr.agent.blitz.value_eval import board_quality


class BoardQualityTest(unittest.TestCase):
    def test_clean_low_board_beats_holey_board(self):
        weights = ValueWeights()
        clean = empty_grid()
        for col in range(BOARD_COLS - 1):
            clean[BOARD_ROWS - 1][col] = True
        holey = empty_grid()
        for col in range(BOARD_COLS - 1):
            holey[BOARD_ROWS - 1][col] = True
        holey[BOARD_ROWS - 2][0] = True
        holey[BOARD_ROWS - 3][0] = True
        holey[BOARD_ROWS - 1][0] = False
        self.assertGreater(
            board_quality(clean, weights=weights),
            board_quality(holey, weights=weights),
        )

    def test_b2b_active_adds_bonus(self):
        weights = ValueWeights()
        grid = empty_grid()
        without = board_quality(grid, weights=weights, b2b_active=False)
        with_b2b = board_quality(grid, weights=weights, b2b_active=True)
        self.assertEqual(with_b2b - without, weights.back_to_back)


from ttr.board import SpinKind
from ttr.agent.blitz.value_eval import clear_reward


class ClearRewardTest(unittest.TestCase):
    def setUp(self):
        self.w = ValueWeights()

    def test_tetris_beats_single_and_double(self):
        tetris = clear_reward(4, SpinKind.NONE, False, b2b_active=False, weights=self.w)
        single = clear_reward(1, SpinKind.NONE, False, b2b_active=False, weights=self.w)
        double = clear_reward(2, SpinKind.NONE, False, b2b_active=False, weights=self.w)
        self.assertGreater(tetris, single)
        self.assertGreater(tetris, double)
        self.assertLess(single, 0)

    def test_tsd_rewarded_highly(self):
        tsd = clear_reward(2, SpinKind.FULL, False, b2b_active=False, weights=self.w)
        self.assertEqual(tsd, self.w.tspin2)
        self.assertGreater(tsd, self.w.clear4)

    def test_perfect_clear_dominates(self):
        pc = clear_reward(4, SpinKind.NONE, True, b2b_active=False, weights=self.w)
        self.assertGreaterEqual(pc, self.w.perfect_clear)

    def test_b2b_bonus_added_for_difficult_clear(self):
        no_b2b = clear_reward(4, SpinKind.NONE, False, b2b_active=False, weights=self.w)
        with_b2b = clear_reward(4, SpinKind.NONE, False, b2b_active=True, weights=self.w)
        self.assertEqual(with_b2b - no_b2b, self.w.b2b_clear)

    def test_no_clear_is_zero(self):
        self.assertEqual(
            clear_reward(0, SpinKind.NONE, False, b2b_active=True, weights=self.w), 0.0
        )


from ttr.agent.blitz.value_eval import count_tslots, tslot_reward


class TslotTest(unittest.TestCase):
    def _tsd_grid(self):
        grid = empty_grid()
        b = BOARD_ROWS - 1
        for col in range(BOARD_COLS):
            if col != 4:
                grid[b][col] = True
        grid[b - 1][3] = True
        grid[b - 1][5] = True
        grid[b - 2][3] = True
        return grid

    def test_detects_a_ready_tsd_slot(self):
        self.assertGreaterEqual(count_tslots(self._tsd_grid()), 1)

    def test_flat_board_has_no_tslot(self):
        grid = empty_grid()
        for col in range(BOARD_COLS):
            grid[BOARD_ROWS - 1][col] = True
        self.assertEqual(count_tslots(grid), 0)

    def test_tslot_reward_positive_when_present(self):
        weights = ValueWeights()
        self.assertGreater(tslot_reward(self._tsd_grid(), weights=weights), 0.0)


from ttr.agent.blitz.value_eval import eval_value, pc_proximity, state_value


class _FakeMeta:
    def __init__(self, lines_cleared, spin_kind, all_clear):
        self.lines_cleared = lines_cleared
        self.spin_kind = spin_kind
        self.all_clear = all_clear


class _FakeLockBoard:
    def __init__(self, meta):
        self.lock_metadata = [meta]


class _FakeLock:
    def __init__(self, grid, lines_cleared, spin_kind=SpinKind.NONE, all_clear=False):
        self.new_grid = grid
        self.lines_cleared = lines_cleared
        self.board = _FakeLockBoard(_FakeMeta(lines_cleared, spin_kind, all_clear))


class StateAndEvalTest(unittest.TestCase):
    def test_pc_proximity_rewards_low_clean_board(self):
        weights = ValueWeights()
        empty = empty_grid()
        tall = empty_grid()
        for r in range(BOARD_ROWS - 6, BOARD_ROWS):
            tall[r][0] = True
        self.assertGreater(
            pc_proximity(empty, weights=weights), pc_proximity(tall, weights=weights)
        )

    def test_eval_value_prefers_tetris_over_single(self):
        weights = ValueWeights()
        grid = empty_grid()
        for col in range(BOARD_COLS - 1):
            grid[BOARD_ROWS - 1][col] = True
        tetris = _FakeLock(grid, 4)
        single = _FakeLock(grid, 1)
        self.assertGreater(
            eval_value(tetris, b2b_active=False, weights=weights),
            eval_value(single, b2b_active=False, weights=weights),
        )

    def test_state_value_is_board_quality_plus_terms(self):
        weights = ValueWeights()
        grid = empty_grid()
        well = choose_well(grid)
        expected = (
            board_quality(grid, weights=weights, well=well, b2b_active=False)
            + tslot_reward(grid, weights=weights)
            + pc_proximity(grid, weights=weights)
        )
        self.assertAlmostEqual(
            state_value(grid, weights=weights, well=well, b2b_active=False), expected
        )
