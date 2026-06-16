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
