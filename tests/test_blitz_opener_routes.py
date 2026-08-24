from __future__ import annotations

import unittest

from ttr.agent.blitz.patterns import (
    PcRoute,
    PcRouteObservation,
    PcTarget,
    PcTransitionLibrary,
    _route_observation,
    pc_target_from_data,
    pc_target_to_data,
)
from ttr.agent.blitz.recovery import (
    RecoveryConfig,
    RecoveryPolicy,
    _CommitmentState,
    _board_is_pc_able,
    _commit_library_route,
    _commit_route,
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


def _garbage_board(rows, boundary: str):
    """Build a board whose bottom rows are rows, listed top row first."""
    mask = sum(
        1 << (row_index * 10 + col)
        for row_index, row in enumerate(rows)
        for col, cell in enumerate(row)
        if cell == "X"
    )
    current, hold, preview, bag_index = _parse_blitz_rust_boundary(boundary)
    return _board_from_blitz_rust_boundary(
        current, hold, preview, bag_index,
        initial_mask=mask, mask_lines=len(rows),
    )


def _overhang_board():
    return _garbage_board(_OVERHANG_ROWS, "T,-,OSILZ,1")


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
    return _garbage_board(_CLEARABLE_ROWS, "I,-,OSILZ,1")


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
        # The budget is minimised because these assertions are budget-
        # independent: the reset runs before any solve is reached.
        _default_pc_hook(board, _cheap_pc(), state)

        self.assertIsNone(state.route)
        self.assertEqual(state.route_index, 0)
        self.assertIsNone(state.route_lock_count)


# A tiny PC budget: these tests care about whether a *route* is committed, not
# about what the (expensive) Rust PC solver would otherwise find at the empty
# board, so the fall-through path is made cheap rather than representative.
def _cheap_pc(**kwargs) -> RecoveryConfig:
    return RecoveryConfig(
        pc_max_locks=1,
        pc_max_lines=1,
        pc_tail_limit=1,
        pc_candidate_limit=1,
        pc_max_states=1,
        **kwargs,
    )


def _two_step_route(board, name: str = "stage1") -> PcRoute:
    """A replayable two-target route keyed to ``board``'s own observation."""
    first = cached_legal_locks(board)[0]
    second = cached_legal_locks(first.board)[0]
    return PcRoute(
        name=name,
        targets=(target_from_lock(first), target_from_lock(second)),
        start_observation=_route_observation(board),
    )


class CommitRouteTest(unittest.TestCase):
    def test_commit_clears_the_previous_lock_count_expectation(self) -> None:
        # route_lock_count is an expectation about the *previous* route's last
        # emit. Carried into a new route it bails that route's first piece, so
        # committing must zero it alongside the index.
        state = _CommitmentState()
        state.route = PcRoute(name="stale", targets=())
        state.route_index = 3
        state.route_lock_count = 99

        fresh = PcRoute(name="fresh", targets=())
        _commit_route(state, fresh)

        self.assertIs(state.route, fresh)
        self.assertEqual(state.route_index, 0)
        self.assertIsNone(state.route_lock_count)
        # Replacing a commitment is not a bail.
        self.assertEqual(state.funnel.route_bail, 0)


class OpenerRouteWiringTest(unittest.TestCase):
    def test_library_defaults_to_none_so_behaviour_is_unchanged(self) -> None:
        self.assertIsNone(RecoveryConfig().opener_route_library)

    def test_empty_board_commits_a_matching_route(self) -> None:
        board = _osilz_board()
        route = _two_step_route(board)
        first = cached_legal_locks(board)[0]
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(opener_route_library=PcTransitionLibrary((route,)))
        )

        decision = policy.choose(board, score_state=None)

        self.assertIsNotNone(decision)
        self.assertEqual(decision.source, "pc-route")
        self.assertEqual(decision.lock.final_state, first.final_state)
        self.assertEqual(policy.pc_funnel.route_commit, 1)
        self.assertEqual(policy.pc_funnel.route_pieces, 1)
        self.assertEqual(policy.pc_funnel.route_miss_setup, 0)
        self.assertEqual(policy.pc_funnel.route_bail, 0)

    def test_committed_route_drains_on_the_following_piece(self) -> None:
        # The drain must run ahead of the queued/active hooks, so the second
        # piece comes from the commitment rather than from a fresh search.
        board = _osilz_board()
        route = _two_step_route(board)
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(opener_route_library=PcTransitionLibrary((route,)))
        )

        first = policy.choose(board, score_state=None)
        self.assertIsNotNone(first)
        second = policy.choose(first.lock.board, score_state=None)

        self.assertIsNotNone(second)
        self.assertEqual(second.source, "pc-route")
        target = route.targets[1]
        self.assertEqual(
            (second.lock.piece, second.lock.final_rot, second.lock.final_row,
             second.lock.final_col, second.lock.lines_cleared),
            (target.piece, target.rot, target.row, target.col, target.cleared),
        )
        self.assertEqual(policy.pc_funnel.route_pieces, 2)
        # One commitment covered both pieces: no re-commit, no bail.
        self.assertEqual(policy.pc_funnel.route_commit, 1)
        self.assertEqual(policy.pc_funnel.route_bail, 0)

    def test_a_broken_library_is_distinguishable_from_no_library(self) -> None:
        # The point of the separate counter. Task 9 reads this feature off the
        # funnel; if a library that generated wrong looked exactly like
        # opener_route_library=None, the failure would present as "the feature
        # did nothing" and the library's keys are the last place anyone looks.
        board = _osilz_board()
        broken = PcTransitionLibrary(
            (
                PcRoute(
                    name="unkeyed",
                    targets=_two_step_route(board).targets,
                    start_observation=None,
                ),
            )
        )
        with_broken = RecoveryPolicy.with_defaults(
            _cheap_pc(opener_route_library=broken)
        )
        without_library = RecoveryPolicy.with_defaults(_cheap_pc())

        with_broken.choose(board, score_state=None)
        without_library.choose(board, score_state=None)

        self.assertEqual(with_broken.pc_funnel.route_miss_defective, 1)
        self.assertEqual(with_broken.pc_funnel.route_commit, 0)
        # Disabled is not broken, and must not look broken.
        self.assertEqual(without_library.pc_funnel.route_miss_defective, 0)
        self.assertEqual(without_library.pc_funnel.route_miss_setup, 0)
        self.assertNotEqual(
            with_broken.pc_funnel.items(),
            without_library.pc_funnel.items(),
        )

    def test_an_empty_targets_route_is_the_same_library_defect(self) -> None:
        board = _osilz_board()
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(
                opener_route_library=PcTransitionLibrary(
                    (
                        PcRoute(
                            name="no-targets",
                            targets=(),
                            start_observation=_route_observation(board),
                        ),
                    )
                )
            )
        )

        policy.choose(board, score_state=None)

        self.assertEqual(policy.pc_funnel.route_miss_defective, 1)
        self.assertEqual(policy.pc_funnel.route_miss_setup, 0)
        self.assertEqual(policy.pc_funnel.route_miss_unresolvable, 0)
        self.assertEqual(policy.pc_funnel.route_commit, 0)

    def test_a_defective_route_is_counted_even_when_a_usable_one_commits(
        self,
    ) -> None:
        # The realistic failure shape: generation bugs are per-route, not
        # per-library, so a defective route usually shares its lookup with
        # usable ones. Hanging the tally off the lookup's outcome would make
        # exactly that case silent -- the commit succeeds and the defect is
        # never reported.
        board = _osilz_board()
        good = _two_step_route(board, name="good")
        unkeyed = PcRoute(
            name="unkeyed",
            targets=good.targets,
            start_observation=None,
        )
        library = PcTransitionLibrary((good, unkeyed))
        self.assertEqual(
            len(library.routes_for_observation(_route_observation(board))), 2
        )
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(opener_route_library=library)
        )

        decision = policy.choose(board, score_state=None)

        self.assertEqual(decision.source, "pc-route")
        self.assertEqual(policy.pc_funnel.route_commit, 1)
        # The commit succeeded and the defect is still on the record.
        self.assertEqual(policy.pc_funnel.route_miss_defective, 1)
        self.assertEqual(policy.pc_funnel.route_miss_setup, 0)
        self.assertEqual(policy.pc_funnel.route_miss_unresolvable, 0)

    def test_a_shared_lookup_reports_both_causes_separately(self) -> None:
        # One defective route and one keyed route that will not replay: two
        # different bugs in the same lookup, and both must be legible.
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        dead = PcRoute(
            name="dead",
            targets=(
                PcTarget(
                    piece=lock.piece,
                    rot=lock.final_rot,
                    row=0,
                    col=lock.final_col,
                    cleared=0,
                    used_hold=lock.used_hold,
                ),
            ),
            start_observation=_route_observation(board),
        )
        unkeyed = PcRoute(
            name="unkeyed",
            targets=_two_step_route(board).targets,
            start_observation=None,
        )
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(opener_route_library=PcTransitionLibrary((dead, unkeyed)))
        )

        decision = policy.choose(board, score_state=None)

        self.assertTrue(decision is None or decision.source != "pc-route")
        self.assertEqual(policy.pc_funnel.route_miss_defective, 1)
        self.assertEqual(policy.pc_funnel.route_miss_unresolvable, 1)
        self.assertEqual(policy.pc_funnel.route_miss_setup, 0)
        self.assertEqual(policy.pc_funnel.route_bail, 0)

    def test_every_defective_route_in_a_lookup_is_counted(self) -> None:
        # Per route, not per lookup.
        board = _osilz_board()
        targets = _two_step_route(board).targets
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(
                opener_route_library=PcTransitionLibrary(
                    (
                        PcRoute(name="u1", targets=targets, start_observation=None),
                        PcRoute(name="u2", targets=targets, start_observation=None),
                        PcRoute(
                            name="empty",
                            targets=(),
                            start_observation=_route_observation(board),
                        ),
                    )
                )
            )
        )

        policy.choose(board, score_state=None)

        self.assertEqual(policy.pc_funnel.route_miss_defective, 3)
        self.assertEqual(policy.pc_funnel.route_commit, 0)

    def test_a_rejected_candidate_is_unresolvable_not_a_bail(self) -> None:
        # Two distinctions in one place. route_bail must mean "a live route was
        # abandoned mid-execution", and a candidate whose first target will not
        # resolve was never committed. Nor is it a coverage gap: the library DID
        # hold a route for this bag, and it would not replay on the board it was
        # keyed to. That is a correctness bug and gets its own counter.
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        dead = PcRoute(
            name="dead",
            targets=(
                PcTarget(
                    piece=lock.piece,
                    rot=lock.final_rot,
                    row=0,
                    col=lock.final_col,
                    cleared=0,
                    used_hold=lock.used_hold,
                ),
            ),
            start_observation=_route_observation(board),
        )
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(opener_route_library=PcTransitionLibrary((dead,)))
        )

        decision = policy.choose(board, score_state=None)

        self.assertTrue(decision is None or decision.source != "pc-route")
        self.assertEqual(policy.pc_funnel.route_bail, 0)
        self.assertEqual(policy.pc_funnel.route_miss_unresolvable, 1)
        # Not a coverage gap and not a malformed route.
        self.assertEqual(policy.pc_funnel.route_miss_setup, 0)
        self.assertEqual(policy.pc_funnel.route_miss_defective, 0)
        self.assertEqual(policy.pc_funnel.route_commit, 0)
        self.assertIsNone(policy._commitment_state.route)

    def test_unkeyed_route_is_not_committed(self) -> None:
        # PcTransitionLibrary files a start_observation=None route under
        # _unkeyed and hands it back for every lookup, so without this skip one
        # unkeyed route would be committed against bags it was never built for.
        board = _osilz_board()
        unkeyed = PcRoute(
            name="unkeyed",
            targets=_two_step_route(board).targets,
            start_observation=None,
        )
        self.assertEqual(
            PcTransitionLibrary((unkeyed,)).routes_for_observation(
                _route_observation(board)
            ),
            (unkeyed,),
        )
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(opener_route_library=PcTransitionLibrary((unkeyed,)))
        )

        decision = policy.choose(board, score_state=None)

        self.assertTrue(decision is None or decision.source != "pc-route")
        self.assertIsNone(policy._commitment_state.route)
        self.assertEqual(policy.pc_funnel.route_commit, 0)
        self.assertEqual(policy.pc_funnel.route_bail, 0)
        # A library defect is neither a coverage gap nor a replay failure, and
        # must not inflate either bucket.
        self.assertEqual(policy.pc_funnel.route_miss_setup, 0)
        self.assertEqual(policy.pc_funnel.route_miss_unresolvable, 0)
        self.assertEqual(policy.pc_funnel.route_miss_defective, 1)

    def test_no_matching_route_falls_through(self) -> None:
        board = _osilz_board()
        other = _parse_blitz_rust_boundary("S,-,ZJLIO,1")
        # Real targets, so the test discriminates: were the observation key
        # ignored, this route would commit and emit rather than being skipped.
        mismatched = PcRoute(
            name="elsewhere",
            targets=_two_step_route(board).targets,
            start_observation=PcRouteObservation(
                current=other[0],
                hold=None,
                preview=tuple(other[2]),
                next_queue_bag_index=other[3],
            ),
        )
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(opener_route_library=PcTransitionLibrary((mismatched,)))
        )

        decision = policy.choose(board, score_state=None)

        # Falls through to the existing hooks rather than erroring.
        self.assertTrue(decision is None or decision.source != "pc-route")
        self.assertIsNone(policy._commitment_state.route)
        self.assertEqual(policy.pc_funnel.route_commit, 0)
        self.assertEqual(policy.pc_funnel.route_miss_setup, 1)
        # A key that simply does not match is a coverage gap: an expected
        # outcome, not a malformed route and not a route that failed to replay.
        self.assertEqual(policy.pc_funnel.route_miss_defective, 0)
        self.assertEqual(policy.pc_funnel.route_miss_unresolvable, 0)

    def test_the_all_clear_reset_runs_before_a_new_commitment(self) -> None:
        # Ordering guard. Committing ahead of the empty-board reset returns
        # early and skips the reset entirely: the finished route goes uncounted
        # and the stale PC chain survives the all-clear. Both pieces still play,
        # so nothing else here notices.
        board = _osilz_board()
        route = _two_step_route(board)
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(opener_route_library=PcTransitionLibrary((route,)))
        )
        state = policy._commitment_state
        state.route = PcRoute(name="finished", targets=())
        state.active = True
        state.queued = ("stale",)

        decision = policy.choose(board, score_state=None)

        self.assertEqual(decision.source, "pc-route")
        self.assertIs(state.route, route)
        self.assertEqual(policy.pc_funnel.route_complete, 1)
        self.assertFalse(state.active)
        self.assertEqual(state.queued, ())

    def test_all_clear_counts_a_completed_route(self) -> None:
        state = _CommitmentState()
        state.route = PcRoute(name="done", targets=())
        state.route_index = 2

        _default_pc_hook(_osilz_board(), _cheap_pc(), state)

        self.assertEqual(state.funnel.route_complete, 1)
        self.assertIsNone(state.route)

    def test_all_clear_without_a_route_counts_nothing(self) -> None:
        state = _CommitmentState()

        _default_pc_hook(_osilz_board(), _cheap_pc(), state)

        self.assertEqual(state.funnel.route_complete, 0)


# Garbage standing in for the setup pieces bag 1 would have placed. Rows are
# listed top row first, the order _board_from_blitz_rust_boundary lays them in.
# One O drops into the notch at cols 8-9, completes the bottom row, and leaves
# a residue a single I empties -- a setup route and a completion route that
# genuinely perfect-clears, which is what stage 2 now demands before it commits.
_SETUP_RESIDUE_ROWS = ("XXXX......", "XXXXXXXX..")
# The same idea with a two-lock setup, so the stage boundary is exercised at a
# length no lock index could be hard-coded to.
_TWO_SETUP_RESIDUE_ROWS = ("XXXXXX....", "XXXXXX....", "XXXXXX....")
# An eight-deep one-column well: two I verticals empty it outright, so the
# route is live, while the stack is far too tall for the PC-able pre-filter.
_DEEP_WELL_ROWS = ("XXXXX.XXXX",) * 8
# _CLEARABLE_ROWS with two extra cells stacked clear of the gap. Same queue, so
# the same observation key, and the same I landing in the same place clearing
# the same one line -- but the board is not emptied. The only thing that tells
# it apart from the real residue is replaying the route all the way out.
_DECOY_ROWS = ("XX........", "XXX....XXX")


def _elsewhere_observation() -> PcRouteObservation:
    """An observation key that no board in this file matches."""
    current, hold, preview, bag_index = _parse_blitz_rust_boundary("S,-,ZJLIO,1")
    return PcRouteObservation(
        current=current,
        hold=hold,
        preview=tuple(preview),
        next_queue_bag_index=bag_index,
    )


def _filling_lock(board, max_height_after: int):
    """The first lock that fills the well rather than stacking on top of it.

    ``cached_legal_locks`` order does not care where a piece lands, and its
    first entry happily stacks on the garbage -- leaving a residue no
    completion route could empty. Bounding the resulting height with the
    module's own pre-filter picks the placement that fills the hole instead.
    """
    tight = _cheap_pc(pc_trigger_height=max_height_after)
    for lock in cached_legal_locks(board):
        if _board_is_pc_able(lock.board, tight):
            return lock
    raise AssertionError("no lock keeps the stack inside the well")


def _staged_routes(rows, boundary: str, stage_one_locks: int):
    """Return ``(board, setup route, completion route, residue)``.

    The completion replays to a genuinely empty board. The opener cannot be
    exercised end to end from a truly empty one: a perfect clear is 40 cells,
    so the shortest route from empty is ten pieces and only seven are ever
    visible there -- which is the whole reason the opener is split in two.
    Garbage stands in for the setup pieces bag 1 would have placed, and callers
    seed the setup route rather than committing it from an opener library,
    since stage 1 only ever fires at an empty board.
    """
    board = _garbage_board(rows, boundary)
    simulated = board
    targets = []
    for _ in range(stage_one_locks):
        lock = _filling_lock(simulated, len(rows))
        targets.append(target_from_lock(lock))
        simulated = lock.board
    finish = _clearing_lock(simulated)
    if finish is None:
        raise AssertionError("no single lock completes the residue")
    return (
        board,
        PcRoute(
            name="setup",
            targets=tuple(targets),
            start_observation=_route_observation(board),
        ),
        PcRoute(
            name="completion",
            targets=(target_from_lock(finish),),
            start_observation=_route_observation(simulated),
        ),
        simulated,
    )


def _deep_well_route(board) -> PcRoute:
    """Two I verticals down the eight-deep well: a genuine all-clear route."""
    first = next(
        lock for lock in cached_legal_locks(board) if lock.lines_cleared == 4
    )
    second = _clearing_lock(first.board)
    if second is None:
        raise AssertionError("the well does not empty in two locks")
    return PcRoute(
        name="deep-well",
        targets=(target_from_lock(first), target_from_lock(second)),
        start_observation=_route_observation(board),
    )


def _completion_route_for(board) -> PcRoute:
    """A one-lock completion keyed to ``board`` that genuinely empties it."""
    finish = _clearing_lock(board)
    if finish is None:
        raise AssertionError("board does not empty in one lock")
    return PcRoute(
        name="completion",
        targets=(target_from_lock(finish),),
        start_observation=_route_observation(board),
    )


class CompletionHandoffTest(unittest.TestCase):
    def test_completion_library_defaults_to_none(self) -> None:
        self.assertIsNone(RecoveryConfig().completion_route_library)

    def test_commits_a_completion_route_after_stage_one(self) -> None:
        board, setup, completion, _residue = _staged_routes(
            _SETUP_RESIDUE_ROWS, "O,-,ISLZT,1", 1
        )
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(completion_route_library=PcTransitionLibrary((completion,)))
        )
        _commit_route(policy._commitment_state, setup)

        first = policy.choose(board, score_state=None)
        self.assertEqual(first.source, "pc-route")
        # Seeded rather than looked up, so the setup contributes no commit and
        # the count below belongs entirely to the completion.
        self.assertEqual(policy.pc_funnel.route_commit, 0)

        second = policy.choose(first.lock.board, score_state=None)

        self.assertIsNotNone(second)
        self.assertEqual(second.source, "pc-route")
        self.assertTrue(board_is_empty(second.lock.board))
        self.assertEqual(policy.pc_funnel.route_commit, 1)
        self.assertEqual(policy.pc_funnel.route_pieces, 2)
        self.assertEqual(policy.pc_funnel.route_bail, 0)
        self.assertEqual(policy.pc_funnel.route_miss_completion, 0)

    def test_the_stage_boundary_is_the_route_length_not_a_lock_index(self) -> None:
        # A two-lock setup hands off on the third piece, not the second. Any
        # boundary read from a lock count instead of len(route.targets) would
        # cut a hold-I PCO (six setup locks) and a no-hold variant (seven) at
        # the same place, and one of the two would be wrong.
        board, setup, completion, _residue = _staged_routes(
            _TWO_SETUP_RESIDUE_ROWS, "O,-,OISLZ,1", 2
        )
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(completion_route_library=PcTransitionLibrary((completion,)))
        )
        _commit_route(policy._commitment_state, setup)

        first = policy.choose(board, score_state=None)
        second = policy.choose(first.lock.board, score_state=None)
        # Still stage 1: the second piece drains the live commitment, and the
        # completion library has not been consulted at all.
        self.assertEqual(second.source, "pc-route")
        self.assertEqual(policy.pc_funnel.route_commit, 0)
        self.assertEqual(policy.pc_funnel.route_miss_completion, 0)

        third = policy.choose(second.lock.board, score_state=None)

        self.assertIsNotNone(third)
        self.assertEqual(third.source, "pc-route")
        self.assertTrue(board_is_empty(third.lock.board))
        self.assertEqual(policy.pc_funnel.route_commit, 1)
        self.assertEqual(policy.pc_funnel.route_pieces, 3)

    def test_a_completion_coverage_gap_is_not_a_setup_miss(self) -> None:
        # The genuine ~15% failure rate of the PCO: bag 2 arrived in an
        # ordering the completion library holds no route for. Expected, and it
        # must not read as a stage-1 gap -- those two numbers drive opposite
        # fixes, one "generate more openers", one "nothing to fix".
        board, setup, _completion, residue = _staged_routes(
            _SETUP_RESIDUE_ROWS, "O,-,ISLZT,1", 1
        )
        elsewhere = PcRoute(
            name="elsewhere",
            targets=(target_from_lock(_clearing_lock(residue)),),
            start_observation=_elsewhere_observation(),
        )
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(completion_route_library=PcTransitionLibrary((elsewhere,)))
        )
        _commit_route(policy._commitment_state, setup)

        first = policy.choose(board, score_state=None)
        second = policy.choose(first.lock.board, score_state=None)

        self.assertTrue(second is None or second.source != "pc-route")
        self.assertEqual(policy.pc_funnel.route_miss_completion, 1)
        self.assertEqual(policy.pc_funnel.route_miss_setup, 0)
        self.assertEqual(policy.pc_funnel.route_miss_defective, 0)
        self.assertEqual(policy.pc_funnel.route_miss_unresolvable, 0)
        self.assertTrue(policy._commitment_state.completion_missed)

    def test_a_completion_gap_is_charged_once_per_residue(self) -> None:
        # route_miss_completion is a RATE, not a health signal: the final
        # report divides it against the commits to recover the opener's ~15%.
        # Nothing below the lookup clears the board or commits a route, so the
        # residue survives and the lookup re-fires on the next piece; charging
        # each time would scale the number with how long the residue lasted
        # rather than with how often the opener actually failed.
        board = _clearable_board()
        elsewhere = PcRoute(
            name="elsewhere",
            targets=(target_from_lock(_clearing_lock(board)),),
            start_observation=_elsewhere_observation(),
        )
        config = _cheap_pc(
            completion_route_library=PcTransitionLibrary((elsewhere,))
        )
        self.assertTrue(_board_is_pc_able(board, config))
        state = _CommitmentState()

        _default_pc_hook(board, config, state)
        self.assertEqual(state.funnel.route_miss_completion, 1)
        self.assertTrue(state.completion_missed)

        # The lookup itself is deliberately NOT suppressed -- a later piece may
        # match a completion this one does not -- only the charge is.
        _default_pc_hook(board, config, state)
        _default_pc_hook(board, config, state)

        self.assertEqual(state.funnel.route_miss_completion, 1)

    def test_the_latch_clears_at_the_empty_board(self) -> None:
        # The residue is gone, so the next one is entitled to its own charge.
        state = _CommitmentState()
        state.completion_missed = True

        _default_pc_hook(_osilz_board(), _cheap_pc(), state)

        self.assertFalse(state.completion_missed)

    def test_a_completion_commit_clears_the_latch(self) -> None:
        # A residue that went uncharted and then found its route mid-drain must
        # not leave the latch set behind it.
        residue = _clearable_board()
        route = _completion_route_for(residue)
        config = _cheap_pc(
            completion_route_library=PcTransitionLibrary((route,))
        )
        state = _CommitmentState()
        state.completion_missed = True

        result = _default_pc_hook(residue, config, state)

        self.assertEqual(result.source, "pc-route")
        self.assertFalse(state.completion_missed)

    def test_a_stage_one_gap_is_charged_every_time(self) -> None:
        # The latch belongs to stage 2 alone. A stage-1 gap is a coverage
        # report, not a rate, and suppressing repeats would hide how many
        # openings the library cannot answer.
        board = _osilz_board()
        config = _cheap_pc(opener_route_library=PcTransitionLibrary(()))
        state = _CommitmentState()

        _default_pc_hook(board, config, state)
        _default_pc_hook(board, config, state)

        self.assertEqual(state.funnel.route_miss_setup, 2)
        # The repeat above cannot see a stage-1 latch on its own, because the
        # empty-board reset clears the flag immediately before every stage-1
        # lookup. What a leaked latch would really cost is stage 2: a setup
        # gap would consume the charge window of a residue that has not even
        # formed yet, so the flag has to come back out untouched.
        self.assertFalse(state.completion_missed)

    def test_a_stage_one_gap_still_charges_the_setup_counter(self) -> None:
        # With both libraries wired, an empty-board gap must stay on
        # route_miss_setup. Shared logic that charged one counter for both
        # stages would pass the stage-2 test above and silently relabel every
        # stage-1 gap.
        board = _osilz_board()
        _b, _setup, completion, _residue = _staged_routes(
            _SETUP_RESIDUE_ROWS, "O,-,ISLZT,1", 1
        )
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(
                opener_route_library=PcTransitionLibrary(()),
                completion_route_library=PcTransitionLibrary((completion,)),
            )
        )

        decision = policy.choose(board, score_state=None)

        self.assertTrue(decision is None or decision.source != "pc-route")
        self.assertEqual(policy.pc_funnel.route_miss_setup, 1)
        self.assertEqual(policy.pc_funnel.route_miss_completion, 0)

    def test_a_route_that_would_not_empty_this_board_is_refused_and_reported(
        self,
    ) -> None:
        # The pre-filter guards frequency, not identity. PcRoute carries no
        # board key and routes_for_observation matches on the queue alone, so a
        # board that merely shares an observation reaches a route built for a
        # different one -- reachable when a setup route bails on its final
        # target, which leaves state.route None on that same piece. Committing
        # validates only targets[0], and here that resolves identically; only
        # replaying the whole route to empty tells the two boards apart.
        residue = _clearable_board()
        route = _completion_route_for(residue)
        decoy = _garbage_board(_DECOY_ROWS, "I,-,OSILZ,1")
        config = _cheap_pc(
            completion_route_library=PcTransitionLibrary((route,))
        )
        self.assertEqual(_route_observation(decoy), _route_observation(residue))
        self.assertTrue(_board_is_pc_able(decoy, config))
        # Everything the old check looked at says commit; only emptiness does not.
        self.assertIsNotNone(resolve_target(decoy, route.targets[0]))
        self.assertFalse(route_reaches_empty(decoy, route))
        state = _CommitmentState()

        result = _default_pc_hook(decoy, config, state)

        self.assertTrue(result is None or result.source != "pc-route")
        self.assertIsNone(state.route)
        self.assertEqual(state.funnel.route_commit, 0)
        self.assertEqual(state.funnel.route_bail, 0)
        # Refused, and REPORTED. The library held a keyed, well-formed route
        # for this observation and it will not run here, which is the one
        # signal stage 2 has that its residue is not the residue the library
        # was built for -- a setup that systematically lands a lock short
        # would otherwise show every counter at zero and read exactly like a
        # stage that never ran.
        self.assertEqual(state.funnel.route_miss_unresolvable, 1)
        # Not a coverage gap: the library was not thin, it was pointed at the
        # wrong board. And not malformed -- the route is well-formed.
        self.assertEqual(state.funnel.route_miss_completion, 0)
        self.assertEqual(state.funnel.route_miss_defective, 0)
        self.assertFalse(state.completion_missed)

    def test_the_same_route_commits_on_the_board_it_was_built_for(self) -> None:
        # The positive half of the identity check: without it, a validation
        # hard-wired to reject everything would pass the test above.
        residue = _clearable_board()
        route = _completion_route_for(residue)
        config = _cheap_pc(
            completion_route_library=PcTransitionLibrary((route,))
        )
        state = _CommitmentState()

        result = _default_pc_hook(residue, config, state)

        self.assertIsNotNone(result)
        self.assertEqual(result.source, "pc-route")
        self.assertTrue(board_is_empty(result.lock.board))
        self.assertEqual(state.funnel.route_commit, 1)
        self.assertEqual(state.funnel.route_bail, 0)

    def test_a_stacked_board_never_reaches_the_completion_lookup(self) -> None:
        # Without the pre-filter this lookup would re-key the library on every
        # piece for the rest of the game rather than only at the PCO residue.
        # The route here is live on this very board -- it replays to empty --
        # so the pre-filter is the only thing standing between it and a commit.
        board = _garbage_board(_DEEP_WELL_ROWS, "I,-,ISLZT,1")
        route = _deep_well_route(board)
        config = _cheap_pc(
            completion_route_library=PcTransitionLibrary((route,))
        )
        self.assertTrue(route_reaches_empty(board, route))
        self.assertFalse(_board_is_pc_able(board, config))
        state = _CommitmentState()

        result = _default_pc_hook(board, config, state)

        self.assertTrue(result is None or result.source != "pc-route")
        self.assertIsNone(state.route)
        self.assertEqual(state.funnel.route_commit, 0)
        # Not even a miss: the lookup never ran. Both counters, because a
        # lookup that ran and rejected its candidate also leaves the first 0.
        self.assertEqual(state.funnel.route_miss_completion, 0)
        self.assertEqual(state.funnel.route_miss_unresolvable, 0)
        self.assertFalse(state.completion_missed)

    def test_the_completion_library_is_not_consulted_at_the_empty_board(self) -> None:
        # Stage 2 is keyed to the residue. Consulting it at the empty board
        # would charge the opener a coverage gap for a lookup that was never
        # stage 2's to answer. The commit path cannot show this, because no
        # route reaches empty FROM empty inside the seven pieces visible there
        # -- so the gap charge is what discriminates.
        board = _osilz_board()
        elsewhere = PcRoute(
            name="elsewhere",
            targets=(target_from_lock(cached_legal_locks(board)[0]),),
            start_observation=_elsewhere_observation(),
        )
        config = _cheap_pc(
            completion_route_library=PcTransitionLibrary((elsewhere,))
        )
        self.assertTrue(_board_is_pc_able(board, config))
        state = _CommitmentState()

        result = _default_pc_hook(board, config, state)

        self.assertTrue(result is None or result.source != "pc-route")
        self.assertIsNone(state.route)
        self.assertEqual(state.funnel.route_commit, 0)
        self.assertEqual(state.funnel.route_miss_completion, 0)
        self.assertFalse(state.completion_missed)

    def test_a_defective_completion_route_is_never_committed(self) -> None:
        # PcTransitionLibrary hands _unkeyed back for EVERY lookup, so an
        # unkeyed completion route would otherwise be run against residues it
        # was never built for. The defect counter is shared with stage 1 and
        # means exactly the same thing here.
        board, setup, completion, _residue = _staged_routes(
            _SETUP_RESIDUE_ROWS, "O,-,ISLZT,1", 1
        )
        unkeyed = PcRoute(
            name="unkeyed", targets=completion.targets, start_observation=None
        )
        policy = RecoveryPolicy.with_defaults(
            _cheap_pc(completion_route_library=PcTransitionLibrary((unkeyed,)))
        )
        _commit_route(policy._commitment_state, setup)

        first = policy.choose(board, score_state=None)
        second = policy.choose(first.lock.board, score_state=None)

        self.assertTrue(second is None or second.source != "pc-route")
        self.assertEqual(policy.pc_funnel.route_miss_defective, 1)
        # A malformed route is neither a coverage gap nor a replay failure.
        self.assertEqual(policy.pc_funnel.route_miss_completion, 0)
        self.assertEqual(policy.pc_funnel.route_miss_setup, 0)
        self.assertEqual(policy.pc_funnel.route_miss_unresolvable, 0)
        self.assertEqual(policy.pc_funnel.route_commit, 0)

    def test_no_completion_library_leaves_the_residue_alone(self) -> None:
        # Strictly opt-in: with completion_route_library left at None, a setup
        # route exhausting falls through exactly as it did before this existed.
        board, setup, _completion, _residue = _staged_routes(
            _SETUP_RESIDUE_ROWS, "O,-,ISLZT,1", 1
        )
        policy = RecoveryPolicy.with_defaults(_cheap_pc())
        _commit_route(policy._commitment_state, setup)

        first = policy.choose(board, score_state=None)
        second = policy.choose(first.lock.board, score_state=None)

        self.assertTrue(second is None or second.source != "pc-route")
        self.assertEqual(policy.pc_funnel.route_commit, 0)
        self.assertEqual(policy.pc_funnel.route_miss_completion, 0)
        self.assertEqual(policy.pc_funnel.route_miss_setup, 0)
        self.assertFalse(policy._commitment_state.completion_missed)

    def test_the_shared_commit_clears_a_stale_lock_count(self) -> None:
        # route, index, and lock count have to move together: a lock count left
        # over from a previous route reads as a board that failed to advance
        # and bails the new route on its very first emit. Every path that
        # reaches this helper today happens to have zeroed the field already
        # -- the empty-board reset zeroes it for stage 1, and _drop_route
        # zeroes it when the setup route exhausts into stage 2 -- so nothing
        # else in this file would notice the call site dropping _commit_route
        # for a bare state.route = candidate. The helper must not lean on its
        # callers for that.
        board = _osilz_board()
        route = _two_step_route(board, name="fresh")
        state = _CommitmentState()
        state.route_lock_count = 99

        emitted, coverage_gap = _commit_library_route(
            board,
            state,
            _cheap_pc(),
            PcTransitionLibrary((route,)),
        )

        self.assertIsNotNone(emitted)
        self.assertFalse(coverage_gap)
        self.assertEqual(emitted.source, "pc-route")
        self.assertIs(state.route, route)
        self.assertEqual(state.funnel.route_commit, 1)
        self.assertEqual(state.funnel.route_bail, 0)


from build_opener_routes import BAG, added_cells, build_setup_route
from ttr.agent.blitz.patterns import (
    MIRRORED_PCO_HOLD_I,
    STANDARD_PCO_HOLD_I,
    board_matches_pattern,
)
from ttr.board import BOARD_COLS, BOARD_ROWS, Board

# I first so it goes straight to hold; the remaining six are then placed in
# queue order, because holding again would swap the I back out. Not every such
# order realises the pattern -- see the miss test below -- so this one is a
# measured value, not an obvious one.
_PCO_BAG_ORDER = "ISTZLOJ"
_MIRRORED_BAG_ORDER = "IZTSJOL"

# A two-piece pattern whose second landing is reachable only by tucking: the S
# leaves (39, 3) open beneath its own (38, 3), and an I dropped over columns
# 3-6 stops on top of that overhang. The bag order withholds the I until the S
# is down, so the generator cannot dodge the tuck by stacking bottom-up.
_TUCK_PATTERN = {
    "S": frozenset(((38, 2), (38, 3), (39, 1), (39, 2))),
    "I": frozenset(((39, 3), (39, 4), (39, 5), (39, 6))),
}
_TUCK_BAG_ORDER = "SJILOTZ"


def _pco_board(bag_order: str) -> Board:
    """The board ``build_setup_route`` builds for ``bag_order``."""
    return Board(list(bag_order) + list(BAG))


def _occupied_cells(board: Board) -> frozenset[tuple[int, int]]:
    return frozenset(
        (row, col)
        for row in range(BOARD_ROWS)
        for col in range(BOARD_COLS)
        if board.grid[row][col]
    )


class AddedCellsTest(unittest.TestCase):
    def test_added_cells_reports_exactly_the_new_cells(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        cells = added_cells(board.grid, lock.new_grid)
        self.assertEqual(len(cells), 4)
        # The board starts empty, so the four new cells are the only occupied
        # ones: this pins *which* cells, not merely how many.
        self.assertEqual(cells, _occupied_cells(lock.board))

    def test_added_cells_ignores_cells_that_were_already_filled(self) -> None:
        board = _osilz_board()
        first = cached_legal_locks(board)[0]
        second = cached_legal_locks(first.board)[0]
        cells = added_cells(first.board.grid, second.new_grid)
        self.assertEqual(len(cells), 4)
        self.assertFalse(any(first.board.grid[row][col] for row, col in cells))


class SetupRouteTest(unittest.TestCase):
    def test_known_pco_order_builds_a_six_target_route(self) -> None:
        route = build_setup_route(_PCO_BAG_ORDER)
        self.assertIsNotNone(route)
        self.assertEqual(len(route.targets), 6)
        self.assertNotIn("I", {target.piece for target in route.targets})
        self.assertEqual(
            {target.piece for target in route.targets},
            set(STANDARD_PCO_HOLD_I),
        )

    def test_no_setup_target_clears_a_line(self) -> None:
        # The pattern fills six of row 39's ten cells, so a stage-1 target that
        # claims a clear could never resolve on the real board.
        route = build_setup_route(_PCO_BAG_ORDER)
        self.assertEqual([target.cleared for target in route.targets], [0] * 6)

    def test_route_fills_exactly_the_pattern_cells(self) -> None:
        # Replayed through the same resolver the runtime uses, so this checks
        # the targets themselves rather than re-reading the pattern by piece.
        route = build_setup_route(_PCO_BAG_ORDER)
        expected = frozenset().union(*STANDARD_PCO_HOLD_I.values())
        self.assertEqual(len(expected), 24)

        final = replay_route(_pco_board(_PCO_BAG_ORDER), route)

        self.assertIsNotNone(final)
        self.assertEqual(_occupied_cells(final), expected)
        # Cell coverage alone would accept the right cells filled by the wrong
        # pieces; this pins the letter in every cell.
        self.assertTrue(board_matches_pattern(final, STANDARD_PCO_HOLD_I))

    def test_the_omitted_piece_ends_up_in_hold(self) -> None:
        route = build_setup_route(_PCO_BAG_ORDER)
        final = replay_route(_pco_board(_PCO_BAG_ORDER), route)
        self.assertEqual(final.hold, "I")

    def test_the_route_is_keyed_by_the_board_it_was_built_for(self) -> None:
        # An unkeyed route is filed under PcTransitionLibrary._unkeyed and then
        # returned for *every* lookup, so it would be committed against bags it
        # was never built for.
        route = build_setup_route(_PCO_BAG_ORDER)
        self.assertIsNotNone(route.start_observation)
        self.assertEqual(
            route.start_observation,
            _route_observation(_pco_board(_PCO_BAG_ORDER)),
        )
        library = PcTransitionLibrary((route,))
        self.assertIn(route, library.routes_for_board(_pco_board(_PCO_BAG_ORDER)))
        self.assertNotIn(route, library.routes_for_board(_osilz_board()))

    def test_the_pattern_is_a_parameter_not_a_constant(self) -> None:
        route = build_setup_route(_MIRRORED_BAG_ORDER, pattern=MIRRORED_PCO_HOLD_I)
        self.assertIsNotNone(route)
        final = replay_route(_pco_board(_MIRRORED_BAG_ORDER), route)
        self.assertIsNotNone(final)
        self.assertTrue(board_matches_pattern(final, MIRRORED_PCO_HOLD_I))
        self.assertEqual(
            _occupied_cells(final),
            frozenset().union(*MIRRORED_PCO_HOLD_I.values()),
        )
        # The mirrored stack is the standard one reflected, so the standard
        # ordering cannot build it.
        self.assertIsNone(build_setup_route(_PCO_BAG_ORDER, pattern=MIRRORED_PCO_HOLD_I))

    def test_a_landing_reachable_only_by_tucking_is_still_found(self) -> None:
        # patterns._target_locks -- the resolver this route is replayed through
        # at runtime -- enumerates soft drops, so the generator must search the
        # same universe or it silently misses routes the runtime could execute.
        route = build_setup_route(_TUCK_BAG_ORDER, pattern=_TUCK_PATTERN)

        self.assertIsNotNone(route)
        self.assertEqual([target.piece for target in route.targets], ["S", "I"])

        start = _pco_board(_TUCK_BAG_ORDER)
        after_s = resolve_target(start, route.targets[0])
        self.assertIsNotNone(after_s)
        hard_drop_only = {
            (lock.piece, lock.final_rot, lock.final_row, lock.final_col)
            for lock in cached_legal_locks(after_s.board, include_soft_drop=False)
        }
        tuck = route.targets[1]
        self.assertNotIn((tuck.piece, tuck.rot, tuck.row, tuck.col), hard_drop_only)

        final = replay_route(start, route)
        self.assertIsNotNone(final)
        self.assertEqual(
            _occupied_cells(final),
            frozenset().union(*_TUCK_PATTERN.values()),
        )

    def test_returns_none_when_the_pattern_is_unreachable(self) -> None:
        # A bag that cannot be a bag: duplicate pieces, no valid assignment.
        self.assertIsNone(build_setup_route("IIIIIII"))

    def test_returns_none_for_a_real_bag_the_stack_order_rejects(self) -> None:
        # A genuine permutation, not a degenerate one. With the I held on the
        # first piece the rest are placed in queue order, so the S and then the
        # Z go down before the T. The Z roofs column 0 at (36, 0) and column 1
        # at (37, 1), sealing the pocket the T needs -- (37, 0), (38, 0),
        # (39, 0), (38, 1) -- and no soft drop reaches into it.
        self.assertIsNone(build_setup_route("ISZLOTJ"))
