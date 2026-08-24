from __future__ import annotations

import unittest

from ttr.agent.blitz.patterns import (
    PcRoute,
    PcTarget,
    pc_target_from_data,
    pc_target_to_data,
)
from ttr.agent.blitz.recovery import (
    RecoveryConfig,
    _CommitmentState,
    _default_pc_hook,
    _emit_route,
)
from ttr.agent.blitz.route_exec import (
    RouteValidationError,
    board_is_empty,
    replay_route,
    resolve_target,
    route_reaches_empty,
    target_from_lock,
    validate_routes,
)
from ttr.agent.input_planner import cached_legal_locks, legal_locks
from ttr.board import SpinKind
from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary

# Two garbage rows shaped so that one T landing is reachable only by tucking
# under the col-4 overhang, i.e. only when soft drops are enumerated.
_OVERHANG_ROWS = (".X..X..X.X", ".X....X.X.")


def _osilz_board():
    current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
    return _board_from_blitz_rust_boundary(current, hold, preview, bag_index)


def _overhang_board():
    mask = sum(
        1 << (row_index * 10 + col)
        for row_index, row in enumerate(_OVERHANG_ROWS)
        for col, cell in enumerate(row)
        if cell == "X"
    )
    current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
    return _board_from_blitz_rust_boundary(
        current, hold, preview, bag_index, initial_mask=mask, mask_lines=len(_OVERHANG_ROWS)
    )


def _soft_drop_only_lock(board):
    def landing(lock):
        return (
            lock.piece,
            lock.final_rot,
            lock.final_row,
            lock.final_col,
            lock.lines_cleared,
            lock.used_hold,
        )

    hard_drop = {landing(lock) for lock in legal_locks(board, include_soft_drop=False)}
    for lock in legal_locks(board, include_soft_drop=True):
        if landing(lock) not in hard_drop:
            return lock
    return None


# One garbage row missing exactly the four cells a flat I fills, so that a
# single lock completes the row, clears it, and leaves nothing behind. The
# positive half of the gate needs a board a short route genuinely empties;
# without one, a gate hard-wired to reject everything would pass its tests.
_CLEARABLE_ROWS = ("XXX....XXX",)


def _clearable_board():
    mask = sum(
        1 << (row_index * 10 + col)
        for row_index, row in enumerate(_CLEARABLE_ROWS)
        for col, cell in enumerate(row)
        if cell == "X"
    )
    current, hold, preview, bag_index = _parse_blitz_rust_boundary("I,-,OSILZ,1")
    return _board_from_blitz_rust_boundary(
        current, hold, preview, bag_index,
        initial_mask=mask, mask_lines=len(_CLEARABLE_ROWS),
    )


def _clearing_lock(board):
    """The lock that empties ``board``, chosen by ttr's own all-clear flag.

    Selecting on ``lock_metadata[-1].all_clear`` rather than on
    ``board_is_empty`` keeps the oracle independent of the function under test.
    """
    for lock in cached_legal_locks(board):
        if lock.board.lock_metadata[-1].all_clear:
            return lock
    return None


def _non_clearing_lock(board):
    """A lock that resolves cleanly but leaves the board occupied."""
    for lock in cached_legal_locks(board):
        if not lock.board.lock_metadata[-1].all_clear:
            return lock
    return None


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


class TargetFromLockTest(unittest.TestCase):
    def test_records_cleared_and_spin_kind(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        target = target_from_lock(lock)
        self.assertEqual(target.cleared, lock.lines_cleared)
        self.assertIs(target.expected_spin_kind, lock.board.lock_metadata[-1].spin_kind)

    def test_records_a_real_spin_kind_when_the_landing_is_a_spin(self) -> None:
        board = _overhang_board()
        lock = _soft_drop_only_lock(board)
        self.assertIsNotNone(lock)
        target = target_from_lock(lock)
        self.assertIs(target.expected_spin_kind, SpinKind.MINI)


class ResolveTargetDiscriminationTest(unittest.TestCase):
    def test_spin_kind_mismatch_does_not_resolve(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        self.assertIs(lock.board.lock_metadata[-1].spin_kind, SpinKind.NONE)
        demands_spin = PcTarget(
            piece=lock.piece, rot=lock.final_rot, row=lock.final_row,
            col=lock.final_col, cleared=lock.lines_cleared,
            expected_spin_kind=SpinKind.FULL, used_hold=lock.used_hold,
        )
        self.assertIsNone(resolve_target(board, demands_spin))

    def test_cleared_mismatch_does_not_resolve(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        self.assertEqual(lock.lines_cleared, 0)
        demands_clear = PcTarget(
            piece=lock.piece, rot=lock.final_rot, row=lock.final_row,
            col=lock.final_col, cleared=1, used_hold=lock.used_hold,
        )
        self.assertIsNone(resolve_target(board, demands_clear))

    def test_soft_drop_only_landing_resolves(self) -> None:
        board = _overhang_board()
        lock = _soft_drop_only_lock(board)
        self.assertIsNotNone(lock)
        resolved = resolve_target(board, target_from_lock(lock))
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.final_row, lock.final_row)
        self.assertEqual(resolved.final_col, lock.final_col)
        self.assertIs(resolved.board.lock_metadata[-1].spin_kind, SpinKind.MINI)


class RouteGateTest(unittest.TestCase):
    def test_fresh_board_is_empty(self) -> None:
        self.assertTrue(board_is_empty(_osilz_board()))

    def test_board_with_one_lock_is_not_empty(self) -> None:
        board = _osilz_board()
        placed = cached_legal_locks(board)[0].board
        self.assertFalse(board_is_empty(placed))

    def test_route_that_does_not_clear_fails_the_gate(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        route = PcRoute(name="one-piece", targets=(target_from_lock(lock),))
        self.assertFalse(route_reaches_empty(board, route))

    def test_validate_routes_raises_on_a_non_clearing_route(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        route = PcRoute(name="one-piece", targets=(target_from_lock(lock),))
        with self.assertRaises(RouteValidationError):
            validate_routes(lambda _route: _osilz_board(), (route,))

    def test_route_that_clears_passes_the_gate(self) -> None:
        board = _clearable_board()
        self.assertFalse(board_is_empty(board))
        lock = _clearing_lock(board)
        self.assertIsNotNone(lock)
        route = PcRoute(name="one-piece-pc", targets=(target_from_lock(lock),))
        self.assertTrue(route_reaches_empty(board, route))

    def test_validate_routes_returns_a_clearing_route_unchanged(self) -> None:
        board = _clearable_board()
        route = PcRoute(
            name="one-piece-pc", targets=(target_from_lock(_clearing_lock(board)),)
        )
        self.assertEqual(
            validate_routes(lambda _route: _clearable_board(), (route,)), (route,)
        )

    def test_a_resolvable_route_that_leaves_residue_fails_the_gate(self) -> None:
        # The discriminating negative: every target resolves, so the failure is
        # pinned to emptiness rather than to a target that could not be found.
        board = _clearable_board()
        lock = _non_clearing_lock(board)
        self.assertIsNotNone(lock)
        route = PcRoute(name="leaves-residue", targets=(target_from_lock(lock),))
        self.assertIsNotNone(replay_route(board, route))
        self.assertFalse(route_reaches_empty(board, route))

    def test_validate_routes_raises_even_when_every_target_resolves(self) -> None:
        board = _clearable_board()
        route = PcRoute(
            name="leaves-residue",
            targets=(target_from_lock(_non_clearing_lock(board)),),
        )
        self.assertIsNotNone(replay_route(_clearable_board(), route))
        with self.assertRaises(RouteValidationError):
            validate_routes(lambda _route: _clearable_board(), (route,))


class EmitRouteTest(unittest.TestCase):
    def test_emits_targets_in_order_and_advances(self) -> None:
        board = _osilz_board()
        first = cached_legal_locks(board)[0]
        second = cached_legal_locks(first.board)[0]
        state = _CommitmentState()
        state.route = PcRoute(
            name="two-step",
            targets=(target_from_lock(first), target_from_lock(second)),
        )
        config = RecoveryConfig()

        emitted = _emit_route(board, state, config)
        self.assertIsNotNone(emitted)
        self.assertEqual(emitted.source, "pc-route")
        self.assertEqual(state.route_index, 1)
        self.assertEqual(emitted.lock.final_state, first.final_state)

        emitted2 = _emit_route(first.board, state, config)
        self.assertIsNotNone(emitted2)
        self.assertEqual(emitted2.lock.final_state, second.final_state)
        self.assertEqual(state.route_index, 2)
        self.assertEqual(state.funnel.route_pieces, 2)
        self.assertEqual(state.funnel.route_bail, 0)

    def test_clears_route_when_exhausted(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        state = _CommitmentState()
        state.route = PcRoute(name="one", targets=(target_from_lock(lock),))
        config = RecoveryConfig()

        self.assertIsNotNone(_emit_route(board, state, config))
        self.assertIsNone(_emit_route(lock.board, state, config))
        self.assertIsNone(state.route)
        self.assertEqual(state.route_index, 0)
        # Exhaustion is a completion, not a bail: the two must stay distinct.
        self.assertEqual(state.funnel.route_bail, 0)
        self.assertEqual(state.funnel.route_pieces, 1)

    def test_abandons_route_when_target_unresolvable(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        state = _CommitmentState()
        state.route = PcRoute(
            name="dead",
            targets=(PcTarget(piece=lock.piece, rot=lock.final_rot, row=0,
                              col=lock.final_col, cleared=0,
                              used_hold=lock.used_hold),),
        )
        config = RecoveryConfig()

        self.assertIsNone(_emit_route(board, state, config))
        self.assertIsNone(state.route)
        self.assertEqual(state.funnel.route_bail, 1)


class RouteCommitmentStateDefaultsTest(unittest.TestCase):
    def test_route_is_opt_in(self) -> None:
        state = _CommitmentState()
        self.assertIsNone(state.route)
        self.assertEqual(state.route_index, 0)
        self.assertIsNone(_emit_route(_osilz_board(), state, RecoveryConfig()))
        self.assertEqual(state.funnel.route_bail, 0)
        self.assertEqual(state.funnel.route_pieces, 0)


class RouteBoardCrossCheckTest(unittest.TestCase):
    """The index advances at emit; a discarded decision must not go unnoticed."""

    def test_bails_when_the_board_did_not_advance(self) -> None:
        # Both targets place the SAME piece on the SAME board, so an un-advanced
        # board still resolves target 1. Without the lock-count cross-check this
        # emits an off-route placement rather than bailing: a piece-type
        # mismatch, which usually turns a discarded decision into a harmless
        # bail, does not save us here.
        board = _osilz_board()
        locks = cached_legal_locks(board)
        first = locks[0]
        alternative = next(
            lock
            for lock in locks
            if lock.piece == first.piece
            and lock.used_hold == first.used_hold
            and lock.final_state != first.final_state
        )
        self.assertIsNotNone(resolve_target(board, target_from_lock(alternative)))
        state = _CommitmentState()
        state.route = PcRoute(
            name="same-piece",
            targets=(target_from_lock(first), target_from_lock(alternative)),
        )
        config = RecoveryConfig()

        emitted = _emit_route(board, state, config)
        self.assertIsNotNone(emitted)
        self.assertEqual(emitted.lock.final_state, first.final_state)
        self.assertEqual(state.route_lock_count, len(first.board.lock_history))

        # The caller discarded the decision, so the board never advanced.
        self.assertIsNone(_emit_route(board, state, config))
        self.assertIsNone(state.route)
        self.assertEqual(state.route_index, 0)
        self.assertIsNone(state.route_lock_count)
        self.assertEqual(state.funnel.route_bail, 1)
        self.assertEqual(state.funnel.route_pieces, 1)

    def test_bails_on_a_sequential_route_when_the_board_did_not_advance(self) -> None:
        board = _osilz_board()
        first = cached_legal_locks(board)[0]
        second = cached_legal_locks(first.board)[0]
        state = _CommitmentState()
        state.route = PcRoute(
            name="two-step",
            targets=(target_from_lock(first), target_from_lock(second)),
        )
        config = RecoveryConfig()

        self.assertIsNotNone(_emit_route(board, state, config))
        self.assertIsNone(_emit_route(board, state, config))
        self.assertIsNone(state.route)
        self.assertEqual(state.funnel.route_bail, 1)

    def test_no_expectation_before_the_first_emit(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        state = _CommitmentState()
        state.route = PcRoute(name="one", targets=(target_from_lock(lock),))
        self.assertIsNone(state.route_lock_count)
        self.assertIsNotNone(_emit_route(board, state, RecoveryConfig()))


class RouteAllClearResetTest(unittest.TestCase):
    def test_all_clear_clears_the_route_commitment(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        state = _CommitmentState()
        state.route = PcRoute(
            name="stale",
            targets=(target_from_lock(lock), target_from_lock(lock)),
        )
        state.route_index = 1
        state.route_lock_count = 99

        # A fresh board is empty: the all-clear branch must drop the commitment
        # so a route that perfect-cleared early cannot drain onto a new board.
        _default_pc_hook(board, RecoveryConfig(), state)

        self.assertIsNone(state.route)
        self.assertEqual(state.route_index, 0)
        self.assertIsNone(state.route_lock_count)
