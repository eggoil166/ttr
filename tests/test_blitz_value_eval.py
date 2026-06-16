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
