import unittest

from ttr.agent.blitz.pc_feasibility import (
    FeasibilityMode,
    pc_feasible,
    pc_funnel_levels,
)


class PcFeasibilityTest(unittest.TestCase):
    def test_off_mode_always_true(self):
        self.assertTrue(pc_feasible(9, 3, 7, FeasibilityMode.OFF))
        self.assertTrue(pc_feasible(7, 5, 7, FeasibilityMode.OFF))

    def test_parity_rejects_odd_accepts_even(self):
        self.assertFalse(pc_feasible(9, 1, 7, FeasibilityMode.PARITY))
        self.assertTrue(pc_feasible(8, 1, 7, FeasibilityMode.PARITY))

    def test_piececount_rejects_odd(self):
        self.assertFalse(pc_feasible(9, 1, 7, FeasibilityMode.PARITY_PIECECOUNT))

    def test_piececount_accepts_feasible_even(self):
        # occupied=8, L=2 -> P=(20-8)/4=3 <= 7
        self.assertTrue(pc_feasible(8, 1, 7, FeasibilityMode.PARITY_PIECECOUNT))

    def test_piececount_respects_available_pieces(self):
        # height-6 board, 8 cells: needs L>=6 -> P=(60-8)/4=13 pieces.
        self.assertFalse(pc_feasible(8, 6, 7, FeasibilityMode.PARITY_PIECECOUNT))
        self.assertTrue(pc_feasible(8, 6, 13, FeasibilityMode.PARITY_PIECECOUNT))

    def test_piececount_respects_max_height(self):
        # height-2, 8 cells: L=2 -> P=3 feasible.
        self.assertTrue(pc_feasible(8, 2, 7, FeasibilityMode.PARITY_PIECECOUNT))

    def test_funnel_levels_reports_both_dimensions(self):
        self.assertEqual(pc_funnel_levels(8, 1, 7), (True, True))
        self.assertEqual(pc_funnel_levels(9, 1, 7), (False, False))
        # parity ok but piececount infeasible (too tall for the pieces):
        self.assertEqual(pc_funnel_levels(8, 6, 7), (True, False))

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            pc_feasible(8, 1, 7, "bogus")


if __name__ == "__main__":
    unittest.main()
