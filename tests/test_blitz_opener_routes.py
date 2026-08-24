from __future__ import annotations

import unittest

from ttr.agent.blitz.patterns import (
    PcRoute,
    PcTarget,
    pc_target_from_data,
    pc_target_to_data,
)
from ttr.agent.blitz.route_exec import (
    replay_route,
    resolve_target,
    target_from_lock,
)
from ttr.agent.input_planner import cached_legal_locks
from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary


def _osilz_board():
    current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
    return _board_from_blitz_rust_boundary(current, hold, preview, bag_index)


class PcTargetHoldTest(unittest.TestCase):
    def test_round_trip_preserves_used_hold(self) -> None:
        target = PcTarget(piece="I", rot=1, row=38, col=0, cleared=0, used_hold=True)
        restored = pc_target_from_data(pc_target_to_data(target))
        self.assertTrue(restored.used_hold)
        self.assertEqual(restored, target)

    def test_legacy_payload_without_used_hold_defaults_false(self) -> None:
        legacy = {"piece": "T", "rot": 0, "row": 39, "col": 4, "cleared": 0}
        self.assertFalse(pc_target_from_data(legacy).used_hold)

    def test_default_is_false(self) -> None:
        self.assertFalse(PcTarget(piece="O", rot=0, row=38, col=0, cleared=0).used_hold)


class ResolveTargetTest(unittest.TestCase):
    def test_resolves_a_lock_taken_from_the_same_board(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        resolved = resolve_target(board, target_from_lock(lock))
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.piece, lock.piece)
        self.assertEqual(resolved.final_rot, lock.final_rot)
        self.assertEqual(resolved.final_row, lock.final_row)
        self.assertEqual(resolved.final_col, lock.final_col)
        self.assertEqual(resolved.used_hold, lock.used_hold)

    def test_unreachable_target_returns_none(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        bogus = target_from_lock(lock)
        # Row 0 is the top of a 40-row board; no hard-dropped lock lands there.
        resolved = resolve_target(board, PcTarget(
            piece=bogus.piece, rot=bogus.rot, row=0, col=bogus.col, cleared=0,
            used_hold=bogus.used_hold,
        ))
        self.assertIsNone(resolved)

    def test_hold_flag_discriminates(self) -> None:
        board = _osilz_board()
        locks = cached_legal_locks(board)
        held = next((lock for lock in locks if lock.used_hold), None)
        if held is None:
            self.skipTest("board admits no hold locks; nothing to discriminate")
        flipped = PcTarget(
            piece=held.piece, rot=held.final_rot, row=held.final_row,
            col=held.final_col, cleared=held.lines_cleared, used_hold=False,
        )
        # Same landing, wrong provenance: must not resolve to the hold lock.
        resolved = resolve_target(board, flipped)
        self.assertTrue(resolved is None or resolved.used_hold is False)


class ReplayRouteTest(unittest.TestCase):
    def test_replays_a_route_built_from_real_locks(self) -> None:
        board = _osilz_board()
        first = cached_legal_locks(board)[0]
        second = cached_legal_locks(first.board)[0]
        route = PcRoute(
            name="two-step",
            targets=(target_from_lock(first), target_from_lock(second)),
        )
        result = replay_route(board, route)
        self.assertIsNotNone(result)
        self.assertEqual(len(result.lock_history), len(board.lock_history) + 2)

    def test_returns_none_when_a_target_is_unreachable(self) -> None:
        board = _osilz_board()
        first = cached_legal_locks(board)[0]
        dead = PcTarget(piece=first.piece, rot=first.final_rot, row=0,
                        col=first.final_col, cleared=0, used_hold=first.used_hold)
        route = PcRoute(name="dead", targets=(target_from_lock(first), dead))
        self.assertIsNone(replay_route(board, route))
