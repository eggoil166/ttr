from __future__ import annotations

import unittest

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.blitz import coverage as cov


def _osilz_board():
    current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
    return _board_from_blitz_rust_boundary(current, hold, preview, bag_index)


class BlitzCoverageTests(unittest.TestCase):
    def test_enumerate_openers_dedups_rotations_and_includes_hold(self) -> None:
        board = _osilz_board()
        openers = cov.enumerate_openers(board, region_lines=4)
        # 34 flat/spin T placements + 9 distinct O-via-hold columns (O's four
        # rotations collapse to one footprint each).
        by_kind = {}
        for o in openers:
            by_kind[(o.piece, o.used_hold)] = by_kind.get((o.piece, o.used_hold), 0) + 1
        self.assertEqual(by_kind.get(("T", False)), 34)
        self.assertEqual(by_kind.get(("O", True)), 9)
        keys = {o.key for o in openers}
        self.assertIn(("O", 0, 0, True), keys)   # hold -> O flush-left
        self.assertIn(("T", 0, 6, False), keys)  # flat T col6

    def test_boundary_tails_are_210_forced_j_length_four(self) -> None:
        board = _osilz_board()
        tails = cov.boundary_tails(board, unseen_length=4)
        self.assertEqual(len(tails), 210)
        self.assertTrue(all(len(t) == 4 for t in tails))
        self.assertTrue(all(t[0] == "J" for t in tails))  # forced bag completion

    def test_opener_post_state_for_hold_o_flush_left(self) -> None:
        board = _osilz_board()
        openers = cov.enumerate_openers(board, region_lines=4)
        o_col0 = next(o for o in openers if o.key == ("O", 0, 0, True))
        st = cov.opener_post_state(board, o_col0, "JIJL", region_lines=4)
        self.assertIsNotNone(st)
        current, hold, preview, bag_index, mask = st
        self.assertEqual(current, "S")          # T held, O placed, S is up next
        self.assertEqual(hold, "T")
        self.assertEqual(preview, "ILZJIJL")    # remaining visible + tail
        # O flush-left footprint in a 4-line region: cols 0-1 of the bottom 2 rows.
        self.assertEqual(mask, (1 << 20) | (1 << 21) | (1 << 30) | (1 << 31))


if __name__ == "__main__":
    unittest.main()
