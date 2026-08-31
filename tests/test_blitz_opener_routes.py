from __future__ import annotations

import collections
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import build_opener_routes
import probe_pc_funnel
import ttr.agent.blitz.recovery as recovery_module

from build_opener_routes import (
    COMPLETION_PATH,
    COVERAGE_PATH,
    SETUP_PATH,
    _BAG2_FILLER,
    _COMBINATIONS,
    _HELD_PIECE,
    _combination_tilings,
    combination_pattern,
    _output_paths,
    _sweep_orderings,
    _sweep_setup_routes,
    added_cells,
    build_completion_routes,
    build_setup_route,
    completion_start_board,
    enumerate_tilings,
    pattern_cells,
    pattern_tilings,
    piece_placements,
    residue_board,
    residue_mask,
)
from ttr.agent.blitz.patterns import (
    MIRRORED_PCO_HOLD_I,
    STANDARD_PCO_HOLD_I,
    PC_REGION_LINES,
    PcRoute,
    PcRouteObservation,
    PcTarget,
    PcTransitionLibrary,
    _route_observation,
    board_matches_pattern,
    load_pc_routes_json,
    pc_route_from_data,
    pc_route_to_data,
    route_board_mask,
    save_pc_routes_json,
    pc_target_from_data,
    pc_target_to_data,
)
from ttr.agent.blitz.recovery import (
    RecoveryConfig,
    _board_admits_completion_lookup,
    _visible_grid,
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
from ttr.agent.blitz.pc_feasibility import pc_feasible
from ttr.agent.blitz.value_eval import covered_cells
from ttr.agent.heuristic import max_height
from ttr.agent.input_planner import cached_legal_locks, legal_locks
from ttr.board import BOARD_COLS, BOARD_ROWS, CELLS, Board, SpinKind
import ttr.cli
from ttr.agent.blitz.benchmark import (
    RecoveryBenchmarkSummary,
    RecoverySeedEvaluation,
    random_blitz_seeds,
)
from ttr.agent.blitz.opener_routes import (
    OPENER_COMPLETION_ROUTE_PATH,
    OPENER_ROUTE_COVERAGE_PATH,
    OPENER_SETUP_ROUTE_PATH,
    load_opener_route_libraries,
)
from ttr.agent.cost import DEFAULT_HANDLING, clone_board
from ttr.cli import (
    _board_from_blitz_rust_boundary,
    _parse_blitz_rust_boundary,
    _recovery_config_from_args,
    benchmark_recovery_seeds,
    parse_args,
)

# A summary with no evaluations: enough for the CLI command to format and
# print, and it keeps the entry-point tests from running real games. Every
# aggregate on RecoveryBenchmarkSummary guards the empty case, so this is a
# legal value rather than a mock that merely looks like one.
_EMPTY_RECOVERY_SUMMARY = RecoveryBenchmarkSummary(())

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


def _a_lock(board):
    """One legal lock on ``board``, chosen without depending on sort order.

    ``cached_legal_locks(board)[0]``, which this replaces, reads whichever lock
    the enumerator happens to emit first, so a change to the enumeration order
    -- a different rotation sweep, a new cost tie-break -- would silently
    re-point every test that used it at a different placement. The landing
    itself is the stable identity, so pick on that.
    """
    return min(
        cached_legal_locks(board),
        key=lambda lock: (
            lock.piece, lock.final_rot, lock.final_row, lock.final_col,
            lock.used_hold,
        ),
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


class SlimSerialisationTest(unittest.TestCase):
    """The route JSON omits optional fields that are None, and is not indented.

    ``expected_hard_drop_cells``, ``expected_soft_drop_cells`` and
    ``expected_score_delta`` are None on all 148,776 targets in the committed
    libraries. Writing them cost about a third of a 56 MB artefact; the
    indentation cost about half of what was left.

    The saving is only safe because omission is load-compatible in both
    directions -- ``pc_target_from_data`` reads them through ``data.get`` --
    and that is what these tests are for. A future change that starts writing
    them again is not a bug; one that starts *requiring* them is.
    """

    def test_optional_fields_are_omitted_when_none(self) -> None:
        data = pc_target_to_data(PcTarget(piece="I", rot=0, row=39, col=3, cleared=0))
        self.assertEqual(
            sorted(data), ["cleared", "col", "piece", "rot", "row", "used_hold"]
        )

    def test_an_optional_field_that_is_set_is_written_and_round_trips(self) -> None:
        # The omission must be conditional. A blanket drop would silently lose
        # data the moment any generator started producing it.
        target = PcTarget(
            piece="I", rot=0, row=39, col=3, cleared=1, expected_score_delta=800
        )
        data = pc_target_to_data(target)
        self.assertEqual(data["expected_score_delta"], 800)
        self.assertEqual(pc_target_from_data(data), target)

    def test_a_fat_legacy_payload_still_loads(self) -> None:
        # The other direction: a file written before the slimming must still
        # read, explicit nulls and all.
        target = PcTarget(piece="I", rot=0, row=39, col=3, cleared=0)
        fat = dict(pc_target_to_data(target))
        fat.update(
            expected_hard_drop_cells=None,
            expected_soft_drop_cells=None,
            expected_score_delta=None,
            expected_spin_kind=None,
        )
        self.assertEqual(pc_target_from_data(fat), target)

    def test_the_committed_libraries_are_written_compactly(self) -> None:
        # Pins the saving itself. An indented library reads identically and
        # would triple the artefact, so nothing else would notice.
        for path in (SETUP_PATH, COMPLETION_PATH):
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                self.assertEqual(text.count(chr(10)), 1, "should be one line")
                self.assertNotIn(", ", text)
                self.assertNotIn("expected_hard_drop_cells", text)
                self.assertNotIn("expected_soft_drop_cells", text)
                self.assertNotIn("expected_score_delta", text)

    def test_the_writer_itself_emits_compact_json(self) -> None:
        # Distinct from the committed-file check above, which would pass
        # against a fat writer for as long as nobody regenerated. This is the
        # one that fails the moment ``indent`` comes back.
        routes = _spread(load_pc_routes_json(SETUP_PATH), 6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "routes.json"
            save_pc_routes_json(tuple(routes), path)
            text = path.read_text(encoding="utf-8")
            self.assertEqual(text.count(chr(10)), 1, "should be one line")
            self.assertNotIn(", ", text)
            self.assertEqual(load_pc_routes_json(path), tuple(routes))


class ResolveTargetTest(unittest.TestCase):
    def test_resolves_a_lock_taken_from_the_same_board(self) -> None:
        board = _osilz_board()
        lock = _a_lock(board)
        resolved = resolve_target(board, target_from_lock(lock))
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.piece, lock.piece)
        self.assertEqual(resolved.final_rot, lock.final_rot)
        self.assertEqual(resolved.final_row, lock.final_row)
        self.assertEqual(resolved.final_col, lock.final_col)
        self.assertEqual(resolved.used_hold, lock.used_hold)

    def test_unreachable_target_returns_none(self) -> None:
        board = _osilz_board()
        lock = _a_lock(board)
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
        first = _a_lock(board)
        second = _a_lock(first.board)
        route = PcRoute(
            name="two-step",
            targets=(target_from_lock(first), target_from_lock(second)),
        )
        result = replay_route(board, route)
        self.assertIsNotNone(result)
        self.assertEqual(len(result.lock_history), len(board.lock_history) + 2)

    def test_returns_none_when_a_target_is_unreachable(self) -> None:
        board = _osilz_board()
        first = _a_lock(board)
        dead = PcTarget(piece=first.piece, rot=first.final_rot, row=0,
                        col=first.final_col, cleared=0, used_hold=first.used_hold)
        route = PcRoute(name="dead", targets=(target_from_lock(first), dead))
        self.assertIsNone(replay_route(board, route))


class TargetFromLockTest(unittest.TestCase):
    def test_records_cleared_and_spin_kind(self) -> None:
        board = _osilz_board()
        lock = _a_lock(board)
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
        lock = _a_lock(board)
        self.assertIs(lock.board.lock_metadata[-1].spin_kind, SpinKind.NONE)
        demands_spin = PcTarget(
            piece=lock.piece, rot=lock.final_rot, row=lock.final_row,
            col=lock.final_col, cleared=lock.lines_cleared,
            expected_spin_kind=SpinKind.FULL, used_hold=lock.used_hold,
        )
        self.assertIsNone(resolve_target(board, demands_spin))

    def test_cleared_mismatch_does_not_resolve(self) -> None:
        board = _osilz_board()
        lock = _a_lock(board)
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
        placed = _a_lock(board).board
        self.assertFalse(board_is_empty(placed))

    def test_route_that_does_not_clear_fails_the_gate(self) -> None:
        board = _osilz_board()
        lock = _a_lock(board)
        route = PcRoute(name="one-piece", targets=(target_from_lock(lock),))
        self.assertFalse(route_reaches_empty(board, route))

    def test_validate_routes_raises_on_a_non_clearing_route(self) -> None:
        board = _osilz_board()
        lock = _a_lock(board)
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
        first = _a_lock(board)
        second = _a_lock(first.board)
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
        lock = _a_lock(board)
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
        lock = _a_lock(board)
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
        first = _a_lock(board)
        second = _a_lock(first.board)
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
        lock = _a_lock(board)
        state = _CommitmentState()
        state.route = PcRoute(name="one", targets=(target_from_lock(lock),))
        self.assertIsNone(state.route_lock_count)
        self.assertIsNotNone(_emit_route(board, state, RecoveryConfig()))


class RouteAllClearResetTest(unittest.TestCase):
    def test_all_clear_clears_the_route_commitment(self) -> None:
        board = _osilz_board()
        lock = _a_lock(board)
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
    first = _a_lock(board)
    second = _a_lock(first.board)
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
        first = _a_lock(board)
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
        lock = _a_lock(board)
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
        lock = _a_lock(board)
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
        # And not a gate refusal either. This board is height 8 with no covered
        # cells, so the covered-cell budget is not what turned it away -- it is
        # simply not a residue. route_miss_gated exists to report a residue the
        # budget refused, and a call site that charged every refusal instead of
        # that one would be nonzero on most pieces of most games, which is the
        # whole of its diagnostic value gone.
        self.assertEqual(state.funnel.route_miss_gated, 0)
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
            targets=(target_from_lock(_a_lock(board)),),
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
    return Board(list(bag_order) + list(_BAG2_FILLER))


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
        lock = _a_lock(board)
        cells = added_cells(board.grid, lock.new_grid)
        self.assertEqual(len(cells), 4)
        # The board starts empty, so the four new cells are the only occupied
        # ones: this pins *which* cells, not merely how many.
        self.assertEqual(cells, _occupied_cells(lock.board))

    def test_added_cells_ignores_cells_that_were_already_filled(self) -> None:
        board = _osilz_board()
        first = _a_lock(board)
        second = _a_lock(first.board)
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
        #
        # require_hold=None because _TUCK_PATTERN places the I itself: the S
        # goes down, the J is held to reach the I, and the residue holds a J.
        # The default require_hold="I" is a statement about the two PCO
        # assignments, which withhold the I; it is not true of every pattern,
        # and forcing it here would reject the only realisation this fixture
        # has and turn a soft-drop test into a hold test.
        route = build_setup_route(
            _TUCK_BAG_ORDER, pattern=_TUCK_PATTERN, require_hold=None
        )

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


# A second bag-1 ordering the standard assignment also realises, found by the
# same sweep that produced _PCO_BAG_ORDER. Its only job is to prove the residue
# is a property of the pattern and not of the ordering that reached it.
_SECOND_PCO_BAG_ORDER = "ILOJSTZ"

# Two bag-2 orderings the standard residue completes, and one it does not. The
# first two share the prefix "OJLI", which is what the completion solve keys on:
# only the first four pieces of bag 2 can be locked, because four locks fill the
# sixteen free cells and the hold buffer reaches no further than the fourth.
_SOLVED_BAG2 = "OJLISTZ"
_SOLVED_BAG2_SIBLING = "OJLITSZ"
_UNSOLVED_BAG2 = "IJLZOST"
# Completes only when soft drops are enumerated: no hard-drop-only placement
# sequence fills the residue from I, J, L, O.
_SOFT_DROP_ONLY_BAG2 = "IJLOSTZ"


def _bottom_four_free_cells(board: Board) -> frozenset[tuple[int, int]]:
    return frozenset(
        (row, col)
        for row in range(BOARD_ROWS - 4, BOARD_ROWS)
        for col in range(BOARD_COLS)
        if not board.grid[row][col]
    )


class ResidueBoardTest(unittest.TestCase):
    def test_leaves_sixteen_free_cells_in_the_bottom_four_rows(self) -> None:
        # Forty cells in rows 36-39, twenty-four filled by the six pattern
        # pieces. The sixteen that remain are exactly four more tetrominoes,
        # which is why the completion is a four-lock lookup and not a search.
        self.assertEqual(len(_bottom_four_free_cells(residue_board(_PCO_BAG_ORDER))), 16)

    def test_leaves_everything_above_the_bottom_four_rows_empty(self) -> None:
        board = residue_board(_PCO_BAG_ORDER)
        self.assertFalse(any(any(board.grid[row]) for row in range(BOARD_ROWS - 4)))

    def test_the_residue_grid_is_exactly_the_pattern(self) -> None:
        self.assertTrue(
            board_matches_pattern(residue_board(_PCO_BAG_ORDER), STANDARD_PCO_HOLD_I)
        )

    def test_every_ordering_lands_on_the_same_residue(self) -> None:
        # The pattern is a fixed cell assignment, so the ordering only changes
        # the order the cells are filled in. This is what makes the completion
        # search one residue per pattern instead of one per covered ordering.
        self.assertEqual(
            _occupied_cells(residue_board(_PCO_BAG_ORDER)),
            _occupied_cells(residue_board(_SECOND_PCO_BAG_ORDER)),
        )

    def test_the_mirrored_pattern_lands_on_the_mirror_image_residue(self) -> None:
        standard = _occupied_cells(residue_board(_PCO_BAG_ORDER))
        mirrored = _occupied_cells(
            residue_board(_MIRRORED_BAG_ORDER, pattern=MIRRORED_PCO_HOLD_I)
        )
        self.assertEqual(
            mirrored,
            frozenset((row, BOARD_COLS - 1 - col) for row, col in standard),
        )

    def test_raises_for_an_ordering_that_cannot_realise_the_pattern(self) -> None:
        # Loudly, not as None: a caller that treats a miss as a residue would
        # solve completions against an empty board and emit routes for it.
        with self.assertRaises(RouteValidationError):
            residue_board("ISZLOTJ")

    def test_the_bag_two_ordering_reaches_the_residue_queue(self) -> None:
        observation = _route_observation(residue_board(_PCO_BAG_ORDER, bag2=_SOLVED_BAG2))
        self.assertEqual(observation.current, _SOLVED_BAG2[0])
        self.assertEqual(observation.hold, "I")
        self.assertEqual(observation.preview, tuple(_SOLVED_BAG2[1:6]))


class CompletionStartBoardTest(unittest.TestCase):
    def test_matches_the_board_the_setup_route_actually_leaves(self) -> None:
        # Generation solves and validates against the reconstructed residue
        # rather than replaying the six-lock setup 5040 times. That is only
        # sound while the reconstruction is indistinguishable from the replay,
        # in both the grid and the observation the library is keyed on.
        cases = (
            (_PCO_BAG_ORDER, STANDARD_PCO_HOLD_I),
            (_MIRRORED_BAG_ORDER, MIRRORED_PCO_HOLD_I),
        )
        for bag1, pattern in cases:
            for bag2 in (_SOLVED_BAG2, "TZSOIJL"):
                with self.subTest(bag1=bag1, bag2=bag2):
                    replayed = residue_board(bag1, pattern=pattern, bag2=bag2)
                    rebuilt = completion_start_board(replayed, bag2)
                    self.assertEqual(
                        _occupied_cells(rebuilt), _occupied_cells(replayed)
                    )
                    self.assertEqual(
                        _route_observation(rebuilt), _route_observation(replayed)
                    )


class BuildCompletionRoutesTest(unittest.TestCase):
    def test_emits_a_four_lock_route_that_empties_the_residue(self) -> None:
        residue = residue_board(_PCO_BAG_ORDER)
        routes, _coverage = build_completion_routes(residue, (_SOLVED_BAG2,))
        self.assertEqual(len(routes), 1)
        self.assertEqual(len(routes[0].targets), 4)
        self.assertEqual(sum(target.cleared for target in routes[0].targets), 4)
        self.assertTrue(
            route_reaches_empty(completion_start_board(residue, _SOLVED_BAG2), routes[0])
        )

    def test_every_emitted_route_carries_a_start_observation(self) -> None:
        # A route with none is filed under PcTransitionLibrary._unkeyed and
        # handed back from EVERY lookup, so it would be committed against
        # boards it was never built for.
        residue = residue_board(_PCO_BAG_ORDER)
        routes, _coverage = build_completion_routes(
            residue, (_SOLVED_BAG2, _SOLVED_BAG2_SIBLING)
        )
        self.assertTrue(routes)
        for route in routes:
            self.assertIsNotNone(route.start_observation)

    def test_the_route_key_is_what_the_runtime_observes_at_the_residue(self) -> None:
        # The runtime looks the completion library up with the full five-piece
        # preview a real queue shows. A route keyed on the four pieces the
        # solve happens to need is filed under a key no board ever produces,
        # and the library then misses every lookup while looking well-formed.
        residue = residue_board(_PCO_BAG_ORDER, bag2=_SOLVED_BAG2)
        routes, _coverage = build_completion_routes(residue, (_SOLVED_BAG2,))
        library = PcTransitionLibrary(routes)
        self.assertEqual(
            library.routes_for_observation(_route_observation(residue)), routes
        )

    def test_solves_completions_that_need_a_soft_drop(self) -> None:
        # 365 of the 840 bag-2 prefixes complete by hard drop alone; 717 do
        # once soft drops are enumerated. The runtime resolves targets through
        # patterns._target_locks, which enumerates them, so solving the
        # hard-drop-only universe would throw half the library away for
        # nothing -- and would look like a genuine PCO coverage gap.
        residue = residue_board(_PCO_BAG_ORDER)
        routes, _coverage = build_completion_routes(residue, (_SOFT_DROP_ONLY_BAG2,))
        self.assertEqual(len(routes), 1)
        self.assertTrue(
            route_reaches_empty(
                completion_start_board(residue, _SOFT_DROP_ONLY_BAG2), routes[0]
            )
        )

    def test_an_unsolvable_bag_two_ordering_yields_no_route(self) -> None:
        residue = residue_board(_PCO_BAG_ORDER)
        routes, coverage = build_completion_routes(residue, (_UNSOLVED_BAG2,))
        self.assertEqual(routes, ())
        self.assertEqual(coverage["orderings_solved"], 0)

    def test_coverage_counts_prefixes_and_orderings_separately(self) -> None:
        # Orderings are the library keys; prefixes are the solves. Reporting
        # only one of them hides either the file size or the real PCO rate.
        residue = residue_board(_PCO_BAG_ORDER)
        routes, coverage = build_completion_routes(
            residue, (_SOLVED_BAG2, _SOLVED_BAG2_SIBLING, _UNSOLVED_BAG2)
        )
        self.assertEqual(len(routes), 2)
        self.assertEqual(coverage["orderings_tested"], 3)
        self.assertEqual(coverage["orderings_solved"], 2)
        self.assertEqual(coverage["prefixes_tested"], 2)
        self.assertEqual(coverage["prefixes_solved"], 1)
        self.assertEqual(coverage["bridge_failures"], 0)

    def test_siblings_of_one_prefix_get_their_own_keys(self) -> None:
        # Two bag-2 orderings sharing a prefix have the same locks but
        # different previews, so they are two library entries, not one.
        residue = residue_board(_PCO_BAG_ORDER)
        routes, _coverage = build_completion_routes(
            residue, (_SOLVED_BAG2, _SOLVED_BAG2_SIBLING)
        )
        self.assertEqual(len(routes), 2)
        self.assertEqual(routes[0].targets, routes[1].targets)
        self.assertNotEqual(
            routes[0].start_observation.preview, routes[1].start_observation.preview
        )

    def test_the_two_patterns_collide_on_one_key(self) -> None:
        # Both residues are reached with the same hold and the same queue, so
        # they are indistinguishable to the library index. Only replaying to
        # empty tells them apart -- which is why the stage-2 lookup passes
        # require_all_clear and the stage-1 lookup does not.
        standard = residue_board(_PCO_BAG_ORDER, bag2=_SOLVED_BAG2)
        mirrored = residue_board(
            _MIRRORED_BAG_ORDER, pattern=MIRRORED_PCO_HOLD_I, bag2=_SOLVED_BAG2
        )
        standard_routes, _ = build_completion_routes(
            standard, (_SOLVED_BAG2,), name="pco-completion-standard"
        )
        mirrored_routes, _ = build_completion_routes(
            mirrored, (_SOLVED_BAG2,), name="pco-completion-mirrored"
        )
        library = PcTransitionLibrary(standard_routes + mirrored_routes)

        candidates = library.routes_for_observation(_route_observation(standard))

        self.assertEqual(len(candidates), 2)
        self.assertTrue(route_reaches_empty(standard, standard_routes[0]))
        self.assertTrue(route_reaches_empty(mirrored, mirrored_routes[0]))


class SweepSetupRoutesTest(unittest.TestCase):
    def test_keeps_the_orderings_the_pattern_realises_and_drops_the_rest(self) -> None:
        routes, covered, keyable, _residue, stats = _sweep_setup_routes(
            STANDARD_PCO_HOLD_I,
            "standard",
            (_PCO_BAG_ORDER, "ISZLOTJ", _SECOND_PCO_BAG_ORDER),
        )
        self.assertEqual(covered, (_PCO_BAG_ORDER, _SECOND_PCO_BAG_ORDER))
        self.assertEqual(len(routes), 2)
        self.assertEqual(stats["orderings_tested"], 3)
        self.assertEqual(stats["orderings_solved"], 2)
        # Covered and keyable coincide only when no route stranded its residue.
        # They are reported separately because the opener rate is computed from
        # the second, and the committed sweep found 41 that differ.
        self.assertEqual(keyable, covered)
        self.assertEqual(stats["orderings_keyable"], 2)
        self.assertEqual(stats["orderings_stranded"], 0)

    def test_reports_the_one_residue_its_routes_all_land_on(self) -> None:
        # The completion search rests on this: one residue per pattern, so one
        # solve per bag-2 prefix instead of one per covered ordering. It is
        # measured over the sweep, not assumed, and the reported mask is the
        # one the completions are actually solved against.
        _routes, _covered, _keyable, residue, stats = _sweep_setup_routes(
            STANDARD_PCO_HOLD_I, "standard", (_PCO_BAG_ORDER, _SECOND_PCO_BAG_ORDER)
        )
        self.assertEqual(stats["distinct_residues"], 1)
        self.assertEqual(stats["residue_mask"], residue_mask(residue))
        # And it is a residue stage 2 can key. Taking it from a stranded route
        # would key all 4302 completions to an observation no hold-using setup
        # route can present -- the whole stage-2 library unreachable, generated
        # over two and a half hours, with nothing raising.
        observation = _route_observation(residue)
        self.assertEqual((observation.hold, observation.next_queue_bag_index), ("I", 1))

    def test_raises_when_no_ordering_realises_the_pattern(self) -> None:
        # Returning an empty sweep would hand main() no residue and it would
        # go on to solve completions against whatever it had.
        with self.assertRaises(RouteValidationError):
            _sweep_setup_routes(STANDARD_PCO_HOLD_I, "standard", ("ISZLOTJ",))


class ResiduePcGateTest(unittest.TestCase):
    """The gate that decides whether stage 2 ever looks the library up.

    The completion library is only consulted when the stage-2 gate admits the
    board, and that gate is a property of RecoveryConfig, not of the library, so
    the two can each be correct and still do nothing together. They did: the
    shared ``pc_trigger_max_covered`` is 0 and the PCO residue carries exactly
    one covered cell by construction, so a fully generated library was refused
    on every residue and, because the gate short-circuits ahead of
    ``_commit_library_route``, charged no counter on the way past.
    """

    def _residues(self):
        return (
            ("standard", residue_board(_PCO_BAG_ORDER, bag2=_SOLVED_BAG2)),
            (
                "mirrored",
                residue_board(
                    _MIRRORED_BAG_ORDER,
                    pattern=MIRRORED_PCO_HOLD_I,
                    bag2=_SOLVED_BAG2,
                ),
            ),
        )

    def _completion_library(self, residue, name):
        routes, _coverage = build_completion_routes(
            residue, (_SOLVED_BAG2,), name=name
        )
        self.assertTrue(routes)
        return PcTransitionLibrary(routes)

    def test_the_residue_has_exactly_one_covered_cell(self) -> None:
        # The PCO pocket: the cell under the S at (39, 3), mirrored at (39, 6).
        # It is not incidental -- the pattern puts it there -- so a covered-cell
        # budget of zero is unsatisfiable for this board at any tuning.
        for label, residue in self._residues():
            with self.subTest(pattern=label):
                grid = _visible_grid(residue, RecoveryConfig())
                self.assertEqual(covered_cells(grid), 1)

    def test_the_completion_gate_admits_the_residue_by_default(self) -> None:
        self.assertEqual(RecoveryConfig().completion_trigger_max_covered, 1)
        for label, residue in self._residues():
            with self.subTest(pattern=label):
                self.assertEqual(
                    _board_admits_completion_lookup(residue, RecoveryConfig()),
                    (True, False),
                )

    def test_the_shared_pc_gate_is_left_alone_and_still_refuses(self) -> None:
        # Deliberate: pc_trigger_max_covered also gates the re-entry screen, and
        # widening it to serve the opener would move a whole-agent parameter
        # that the value layer's measured baseline depends on. The scoped budget
        # is the only thing that changed.
        self.assertEqual(RecoveryConfig().pc_trigger_max_covered, 0)
        for label, residue in self._residues():
            with self.subTest(pattern=label):
                self.assertFalse(_board_is_pc_able(residue, RecoveryConfig()))

    def test_a_zero_budget_refuses_the_residue_and_says_which_clause(self) -> None:
        config = RecoveryConfig(completion_trigger_max_covered=0)
        for label, residue in self._residues():
            with self.subTest(pattern=label):
                self.assertEqual(
                    _board_admits_completion_lookup(residue, config), (False, True)
                )

    def test_a_board_that_is_no_residue_is_not_reported_as_gated(self) -> None:
        # Seven rows of holed garbage: refused, but by height, not by the
        # budget. Reporting these would fire on most pieces of most games and
        # leave the counter nonzero everywhere and diagnostic nowhere.
        board = _garbage_board(
            (".X..X..X.X", "XX.XX.XX.X", "XXXX.XXXXX", "X.XXXXXXXX",
             "XXXXXX.XXX", "XXX.XXXXXX", "XXXXXXXX.X"),
            "T,-,OSILZ,1",
        )
        self.assertEqual(
            _board_admits_completion_lookup(board, RecoveryConfig()), (False, False)
        )

    def test_nothing_but_the_budget_rejects_the_residue(self) -> None:
        # Height and piece count both pass, so the covered-cell budget was the
        # only blocker -- worth pinning, because a second one would make the
        # scoped fix look like it had done nothing.
        for label, residue in self._residues():
            with self.subTest(pattern=label):
                config = RecoveryConfig()
                grid = _visible_grid(residue, config)
                self.assertLessEqual(max_height(grid), config.pc_trigger_height)
                self.assertTrue(
                    pc_feasible(
                        sum(1 for row in grid for cell in row if cell),
                        max_height(grid),
                        7,  # current + hold + five preview
                        config.pc_feasibility_mode,
                    )
                )

    def test_a_refused_residue_charges_the_gate_counter_and_nothing_else(self) -> None:
        # The whole point of the counter: without it this run is indistinguish-
        # able from one with no library configured at all.
        for label, residue in self._residues():
            with self.subTest(pattern=label):
                config = RecoveryConfig(
                    completion_trigger_max_covered=0,
                    completion_route_library=self._completion_library(residue, label),
                )
                state = _CommitmentState()

                self.assertIsNone(_default_pc_hook(residue, config, state))

                self.assertEqual(state.funnel.route_miss_gated, 1)
                self.assertEqual(state.funnel.route_miss_completion, 0)
                self.assertEqual(state.funnel.route_miss_unresolvable, 0)
                self.assertEqual(state.funnel.route_miss_defective, 0)

    def test_the_default_gate_lets_the_completion_route_commit(self) -> None:
        for label, residue in self._residues():
            with self.subTest(pattern=label):
                config = RecoveryConfig(
                    completion_route_library=self._completion_library(residue, label)
                )
                state = _CommitmentState()

                emitted = _default_pc_hook(residue, config, state)

                self.assertIsNotNone(emitted)
                self.assertEqual(emitted.source, "pc-route")
                self.assertEqual(state.funnel.route_miss_gated, 0)
                self.assertEqual(state.funnel.route_commit, 1)

    def test_no_library_configured_charges_no_gate_refusal(self) -> None:
        # The counter reports a library that was refused, not the absence of one.
        for label, residue in self._residues():
            with self.subTest(pattern=label):
                state = _CommitmentState()
                _default_pc_hook(
                    residue,
                    RecoveryConfig(completion_trigger_max_covered=0),
                    state,
                )
                self.assertEqual(state.funnel.route_miss_gated, 0)


class SmokeRunTest(unittest.TestCase):
    """A truncated run must be cheap, and must not be able to pass for the real one."""

    def test_a_full_run_writes_the_committed_paths(self) -> None:
        self.assertEqual(
            _output_paths(None), (SETUP_PATH, COMPLETION_PATH, COVERAGE_PATH)
        )

    def test_a_truncated_run_writes_none_of_the_committed_paths(self) -> None:
        # The coverage JSON's ``truncated`` flag is not enough on its own: it
        # lands in a third file, so a truncated setup library sitting at the
        # committed path looks exactly like the real one. The run that produces
        # it is the one someone reaches for after a long sweep dies, so the
        # canonical paths are refused outright rather than flagged.
        paths = _output_paths(60)
        for path in paths:
            with self.subTest(path=path.name):
                self.assertTrue(path.name.endswith(".smoke.json"))
        self.assertEqual(
            set(paths) & {SETUP_PATH, COMPLETION_PATH, COVERAGE_PATH}, set()
        )

    def test_a_full_run_sweeps_every_ordering_at_both_stages(self) -> None:
        bag1, bag2 = _sweep_orderings(None)
        self.assertEqual(len(bag1), 5040)
        self.assertEqual(len(bag2), 5040)

    def test_the_limit_truncates_stage_two_as_well(self) -> None:
        # Stage 2's cost is the bag-2 key space, not the bag-1 sweep. Limiting
        # stage 1 alone leaves the documented two-minute smoke run solving and
        # validating 10080 completions -- about an hour.
        bag1, bag2 = _sweep_orderings(60)
        self.assertEqual(len(bag1), 60)
        self.assertEqual(len(bag2), 60)


class MainWiringTest(unittest.TestCase):
    """What main() hands down to the writers and the sweeps.

    SmokeRunTest pins _sweep_orderings and _output_paths in isolation, which
    leaves the call site that consumes them unguarded: main() reverting to the
    module constants, or passing _BAG_ORDERINGS to build_completion_routes,
    would pass every other test in this file. That gap is worth closing here
    rather than deferring, because the failure it guards is irreversible -- a
    truncated run landing on the canonical paths destroys a two-and-a-half-hour
    artefact, and the run that does it is the one someone reaches for after a
    long sweep dies.

    The sweeps and the writers are patched out, so this is seconds, not hours:
    the wiring is the whole subject.
    """

    def _run(self, argv, root: Path):
        """Run main() with the sweeps stubbed; return what it handed down."""
        saved: list[Path] = []
        swept: list[tuple[str, ...]] = []
        completed: list[tuple[str, ...]] = []

        def fake_sweep(pattern, pattern_name, orderings, held=_HELD_PIECE):
            swept.append(tuple(orderings))
            return (), ("IJLOSTZ",), ("IJLOSTZ",), None, {"orderings_solved": 1}

        def fake_completions(residue, orderings, *, name, held=_HELD_PIECE):
            completed.append(tuple(orderings))
            return (), {"orderings_rate": 0.5}

        with (
            mock.patch.object(build_opener_routes, "SETUP_PATH", root / "setup.json"),
            mock.patch.object(
                build_opener_routes, "COMPLETION_PATH", root / "completion.json"
            ),
            mock.patch.object(
                build_opener_routes, "COVERAGE_PATH", root / "coverage.json"
            ),
            mock.patch.object(build_opener_routes, "_sweep_setup_routes", fake_sweep),
            mock.patch.object(
                build_opener_routes, "build_completion_routes", fake_completions
            ),
            mock.patch.object(
                build_opener_routes,
                "save_pc_routes_json",
                lambda routes, path: saved.append(Path(path)),
            ),
        ):
            self.assertEqual(build_opener_routes.main(argv), 0)
        return saved, swept, completed

    def test_a_full_run_writes_the_canonical_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved, swept, completed = self._run([], root)

            self.assertEqual(saved, [root / "setup.json", root / "completion.json"])
            self.assertTrue((root / "coverage.json").exists())

    def test_a_full_run_sweeps_every_ordering_at_both_stages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _saved, swept, completed = self._run([], Path(tmp))

            self.assertEqual([len(o) for o in swept], [5040] * len(_COMBINATIONS))
            self.assertEqual(
                [len(o) for o in completed], [5040] * len(_COMBINATIONS)
            )

    def test_a_truncated_run_cannot_touch_the_canonical_paths(self) -> None:
        # The irreversible one. Not just "it wrote the smoke paths" but "the
        # committed files were never opened".
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved, _swept, _completed = self._run(["--bag1-limit", "60"], root)

            self.assertEqual(
                saved, [root / "setup.smoke.json", root / "completion.smoke.json"]
            )
            self.assertTrue((root / "coverage.smoke.json").exists())
            for name in ("setup.json", "completion.json", "coverage.json"):
                with self.subTest(name=name):
                    self.assertFalse((root / name).exists())

    def test_a_truncated_run_truncates_both_stages(self) -> None:
        # Stage 2 reading _BAG_ORDERINGS instead of the truncated set is the
        # difference between a two-minute smoke run and an hour-long one.
        with tempfile.TemporaryDirectory() as tmp:
            _saved, swept, completed = self._run(["--bag1-limit", "60"], Path(tmp))

            self.assertEqual([len(o) for o in swept], [60] * len(_COMBINATIONS))
            self.assertEqual([len(o) for o in completed], [60] * len(_COMBINATIONS))

    def test_a_full_size_limit_still_writes_smoke_paths(self) -> None:
        # --bag1-limit 5040 truncates nothing, so the flag name suggests it is
        # a real run. Passing the flag at all is what redirects the output.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved, swept, _completed = self._run(["--bag1-limit", "5040"], root)

            self.assertEqual([len(o) for o in swept], [5040] * len(_COMBINATIONS))
            self.assertEqual(
                saved, [root / "setup.smoke.json", root / "completion.smoke.json"]
            )
            self.assertFalse((root / "setup.json").exists())


# The bag-1 ordering the standard pattern covers, and its mirror image. Both
# are real entries in the committed setup library; "ISZLOTJ" (which the plan
# named) is not -- the standard assignment cannot realise it.
_STANDARD_BAG1 = "ISTZLOJ"
_MIRRORED_BAG1 = "IZTSJOL"

# Every (shape, withheld piece) combination the generator emits, in its
# emission order. Two shapes x two withheld pieces since the Z/S pair was
# added; the two hold-I ones keep the bare names the first library used,
# because route names embed them and _route_pattern_and_bag splits on them.
_PATTERNS = {name: combination_pattern(name) for name, _held in _COMBINATIONS}
_HELD = dict(_COMBINATIONS)
# One bag-1 ordering each combination covers -- the first, found by sweeping.
# Used to rebuild a residue without replaying the library.
_BAG1 = {
    # The 4x6 block, which withholds the T: a balanced residue can spare only
    # that piece, so this is the one combination whose residue holds one.
    "block": "IJLOSZT",
    "standard": _STANDARD_BAG1,
    "mirrored": _MIRRORED_BAG1,
    "standardZ": "IJLOSTZ",
    "mirroredS": "IJLOSZT",
    "standardO": "IJLSTZO",
    "mirroredO": "IJLSOZT",
}


def _route_pattern_and_bag(route: PcRoute) -> tuple[str, str]:
    """``pco-<stage>-<pattern>-<bag order>`` split into its last two fields."""
    parts = route.name.split("-")
    return parts[2], parts[3]


def _spread(routes, count):
    """``count`` routes spanning the whole library, not its first page.

    The file is written pattern by pattern and bag order by bag order, so a
    leading slice samples one pattern and a handful of adjacent orderings. A
    stride reaches both patterns and the whole ordering space, and it is
    deterministic, so a failure is reproducible.
    """
    stride = max(1, len(routes) // count)
    return routes[::stride][:count]


class GeneratedLibraryTest(unittest.TestCase):
    """Gates on the committed JSON itself, not on a freshly built route.

    Everything else in this file builds its routes in-process. These read
    ``data/blitz/pco_*_routes.json`` -- the artefact the runtime actually loads
    -- and prove it still empties a board. A regeneration that silently changed
    the coordinate convention, or a serialisation round-trip that lost a field,
    shows up only here.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.setups = load_pc_routes_json(SETUP_PATH)
        cls.completions = load_pc_routes_json(COMPLETION_PATH)
        cls.residues = {
            name: residue_board(_BAG1[name], pattern=pattern, held=_HELD[name])
            for name, pattern in _PATTERNS.items()
        }

    def test_the_committed_libraries_are_not_empty(self) -> None:
        self.assertTrue(self.setups)
        self.assertTrue(self.completions)

    def test_no_committed_route_is_defective(self) -> None:
        # This is the precondition on reading the funnel at all: the runtime
        # charges route_miss_defective for a route that is unkeyed or has no
        # targets, and while that counter is nonzero no coverage rate computed
        # from the funnel means anything. Checked over every route in both
        # libraries, not a sample -- one bad entry is enough to poison it.
        for label, routes in (("setup", self.setups), ("completion", self.completions)):
            for route in routes:
                if route.start_observation is None or not route.targets:
                    self.fail(f"{label} route {route.name!r} is defective")

    def test_committed_setup_routes_leave_the_residue_and_nothing_else(self) -> None:
        """The 24 cells, filled by one coherent tiling, and nothing above them.

        This used to demand ``board_matches_pattern(result, pattern)`` -- the
        rigid assignment, letter for letter. Stage 1 now searches for the
        residue SHAPE, so a route may fill the same cells with the J, L and O
        of the second tiling and that route is exactly as good: stage 2 solves
        against the mask, which cannot see a letter. Cell coverage alone would
        be weaker than what was here before, so the letters are still pinned --
        against the tiling set rather than against one member of it.
        """
        sample = _spread(self.setups, 24)
        # The file is standard routes then mirrored ones, so a leading slice
        # would leave half the library unchecked. Assert the sample spans both
        # before trusting what it says about "the committed setup routes".
        self.assertEqual(
            {_route_pattern_and_bag(r)[0] for r in sample}, set(_PATTERNS)
        )
        checked = 0
        for route in sample:
            pattern_name, bag_order = _route_pattern_and_bag(route)
            pattern = _PATTERNS[pattern_name]
            tilings = _combination_tilings(pattern, _HELD[pattern_name])
            expected = pattern_cells(pattern)

            start = Board(list(bag_order) + list(_BAG2_FILLER))
            result = replay_route(start, route)
            self.assertIsNotNone(result, f"{route.name} did not replay")
            self.assertEqual(
                _occupied_cells(result), expected, f"{route.name} left other cells"
            )
            self.assertTrue(
                any(board_matches_pattern(result, tiling) for tiling in tilings),
                f"{route.name} filled the residue with no tiling of it",
            )
            checked += 1
        self.assertEqual(checked, 24)

    def test_committed_completion_routes_actually_perfect_clear(self) -> None:
        sample = _spread(self.completions, 24)
        self.assertEqual(
            {_route_pattern_and_bag(r)[0] for r in sample}, set(_PATTERNS)
        )
        checked = 0
        for route in sample:
            pattern_name, bag2 = _route_pattern_and_bag(route)
            start = completion_start_board(
                self.residues[pattern_name], bag2, held=_HELD[pattern_name]
            )
            result = replay_route(start, route)
            self.assertIsNotNone(result, f"{route.name} did not replay")
            self.assertTrue(board_is_empty(result), f"{route.name} did not clear")
            checked += 1
        self.assertEqual(checked, 24)

    def test_which_mirror_pairs_collide_at_stage_two_and_which_do_not(self) -> None:
        """A structural difference between the three pairs, worth knowing.

        A pair collides when both halves withhold the SAME piece: their
        residues then differ only in the board, and the stage-2 key never reads
        the board, so every lookup returns both and ``require_all_clear`` has
        to pick.

        * ``standard`` / ``mirrored`` both withhold the ``I``. They collide.
        * ``standardO`` / ``mirroredO`` both withhold the ``O``. They collide.
        * ``standardZ`` / ``mirroredS`` do **not**. The mirror map swaps S and
          Z, so the mirror image of "withhold Z" is "withhold S" -- different
          holds, and the observation carries the hold, so their keys separate
          on their own.

        The chiral pair is therefore the only unambiguous one, and it is the
        one whose behaviour the obvious guess gets backwards. Adding the Z/S
        pair did not double the stage-2 ambiguity; adding the O pair did add to
        it.
        """
        library = PcTransitionLibrary(self.completions)
        # A bag-2 ordering EVERY combination completes, so an absent candidate
        # means the keys separated rather than that a route was never built.
        # Without this the O combinations, which convert 46.190%, make the
        # collision look absent when it is only uncovered.
        by_bag: dict[str, set[str]] = {}
        for route in self.completions:
            combination, bag2 = _route_pattern_and_bag(route)
            by_bag.setdefault(bag2, set()).add(combination)
        every = {name for name, _held in _COMBINATIONS}
        shared_bag = next(bag for bag, names in by_bag.items() if names == every)

        seen = {}
        for name, held in _COMBINATIONS:
            start = completion_start_board(
                self.residues[name], shared_bag, held=held
            )
            candidates = library.routes_for_observation(_route_observation(start))
            seen[name] = {_route_pattern_and_bag(c)[0] for c in candidates}

        # Same withheld piece -> collides.
        self.assertIn("mirrored", seen["standard"])
        self.assertIn("standard", seen["mirrored"])
        self.assertIn("mirroredO", seen["standardO"])
        self.assertIn("standardO", seen["mirroredO"])
        # Different withheld pieces -> does not.
        self.assertNotIn("mirroredS", seen["standardZ"])
        self.assertNotIn("standardZ", seen["mirroredS"])
        # And the rule is exactly "same withheld piece", not something weaker.
        # Every same-hold sibling is present -- which is meaningful only because
        # shared_bag is one every combination completes, so no sibling is
        # missing merely for want of a route.
        for name, held in _COMBINATIONS:
            siblings = {
                other for other, other_held in _COMBINATIONS if other_held == held
            }
            self.assertLessEqual(siblings, seen[name], name)

    def test_both_committed_libraries_chain_from_an_empty_board_to_an_empty_board(
        self,
    ) -> None:
        """Stage 1 then stage 2, through the lookups the runtime actually uses.

        The two per-stage tests above each start where the other stops; only
        this one proves the residue stage 1 leaves is a board stage 2 has a key
        for, and that the runtime picks the right route once it is there.

        The stage-2 key cannot tell two residues on the SAME withheld piece
        apart. ``_route_observation`` reads the queue -- current, hold, preview,
        bag index -- and the standard and mirrored residues differ only in the
        board, so a hold-I lookup returns both mirrors' completions and exactly
        one of them runs. ``_commit_library_route``'s ``require_all_clear``
        filter is the only thing separating them, and this pins it: committing
        the wrong mirror would place a piece or two and then bail.

        Combinations on DIFFERENT withheld pieces mostly key apart, because the
        observation carries the hold -- see
        ``test_which_mirror_pairs_collide_at_stage_two_and_which_do_not``. So
        the collision is asserted where it exists rather than everywhere.

        Bag-2 orderings are taken from the library rather than hardcoded. The
        Z/S combinations convert 68.690% of them, so a fixed pair chosen to
        suit hold-I lands on a genuine stage-2 miss for the others -- which is
        coverage, not a chaining failure, and would make this test lie about
        which.
        """
        setup_library = PcTransitionLibrary(self.setups)
        completion_library = PcTransitionLibrary(self.completions)
        completed_bags: dict[str, list[str]] = {}
        for route in self.completions:
            combination, bag2 = _route_pattern_and_bag(route)
            completed_bags.setdefault(combination, []).append(bag2)
        cleared = 0
        for pattern_name, bag1 in _BAG1.items():
            bags = completed_bags[pattern_name]
            for bag2 in (bags[0], bags[len(bags) // 2]):
                with self.subTest(pattern=pattern_name, bag2=bag2):
                    board = Board(list(bag1) + list(bag2))
                    setup_routes = setup_library.routes_for_observation(
                        _route_observation(board)
                    )
                    # Not the only one any more: several combinations can
                    # cover one bag-1 ordering and they all key here. Which of
                    # them the runtime picks is ValueOrderedLibraryTest's
                    # subject; this test follows a named one through.
                    wanted = f"pco-setup-{pattern_name}-{bag1}"
                    self.assertIn(wanted, [r.name for r in setup_routes])
                    route = next(r for r in setup_routes if r.name == wanted)
                    residue = replay_route(board, route)
                    self.assertIsNotNone(residue)
                    self.assertFalse(board_is_empty(residue))

                    candidates = completion_library.routes_for_observation(
                        _route_observation(residue)
                    )
                    # Every combination sharing this one's withheld piece
                    # keys here, because only the board tells them apart and
                    # the key never reads the board. Computed from _HELD rather
                    # than hardcoded: for hold-I that is two mirrors, for the
                    # chiral pair it is one, and asserting the count is what
                    # makes the require_all_clear assertion below mean
                    # something on the two-candidate case.
                    self.assertIn(
                        f"pco-completion-{pattern_name}-{bag2}",
                        [r.name for r in candidates],
                    )
                    # Every combination that shares this one's withheld
                    # piece AND has a route for this bag-2 ordering keys here,
                    # because only the board tells them apart and the key never
                    # reads the board. The coverage condition is not pedantry:
                    # the O combinations convert 46.190%, so a sibling with no
                    # route for this bag has nothing to key and its absence is
                    # coverage, not a lookup failure.
                    have_a_route = {
                        _route_pattern_and_bag(r)[0]
                        for r in self.completions
                        if _route_pattern_and_bag(r)[1] == bag2
                    }
                    sharing = {
                        name
                        for name, held in _COMBINATIONS
                        if held == _HELD[pattern_name] and name in have_a_route
                    }
                    keyed_here = {_route_pattern_and_bag(c)[0] for c in candidates}
                    self.assertLessEqual(sharing, keyed_here)
                    # A superset, not an equality, and the extra members are
                    # not noise: ``transition_key`` sorts (current, hold), so a
                    # hold-Z residue whose current is the I keys identically to
                    # a hold-I residue whose current is the Z. Observed in the
                    # committed library at standardZ / bag2 "IJLTOSZ", where a
                    # ``mirrored`` completion keys onto a hold-Z residue. It is
                    # safe -- ``require_all_clear`` below discards it -- but it
                    # is why the membership list cannot be asserted exactly.
                    self.assertTrue(keyed_here >= sharing)
                    runnable = [
                        candidate
                        for candidate in candidates
                        if route_reaches_empty(residue, candidate, allow_hold=True)
                    ]
                    self.assertEqual(
                        [r.name for r in runnable],
                        [f"pco-completion-{pattern_name}-{bag2}"],
                        "exactly the matching combination should run here",
                    )

                    # And the runtime resolves the collision the same way,
                    # without charging a miss for the mirror it discarded.
                    state = _CommitmentState()
                    config = RecoveryConfig(
                        completion_route_library=completion_library
                    )
                    emitted, coverage_gap = _commit_library_route(
                        residue,
                        state,
                        config,
                        completion_library,
                        require_all_clear=True,
                    )
                    self.assertIsNotNone(emitted, "runtime committed nothing")
                    self.assertFalse(coverage_gap)
                    # Which route it committed, not merely that it committed
                    # one: without the all-clear filter the wrong mirror emits
                    # a first lock quite happily and derails a piece later.
                    self.assertIsNotNone(state.route)
                    self.assertEqual(
                        state.route.name, f"pco-completion-{pattern_name}-{bag2}"
                    )
                    self.assertEqual(state.funnel.route_miss_unresolvable, 0)
                    self.assertEqual(state.funnel.route_miss_defective, 0)
                    cleared += 1
        self.assertEqual(cleared, 2 * len(_BAG1))


class ProbeHarnessTest(unittest.TestCase):
    """Gates on probe_pc_funnel, the harness the next measurement will reuse.

    It is the thing that prints the coverage rates, so the rule that no rate is
    computable while ``route_miss_defective`` is nonzero has to live in it as
    code. A report saying so protects nobody who reruns the sweep.
    """

    _FUNNEL = (
        ("route_commit", 2),
        ("route_pieces", 10),
        ("route_complete", 1),
        ("route_miss_defective", 0),
    )

    def _run(self, argv, *, defective=0):
        funnel = tuple(
            (name, defective if name == "route_miss_defective" else value)
            for name, value in self._FUNNEL
        )
        evaluation = mock.Mock(
            score=1, pc_count=1, longest_pc_streak=1, wall_seconds=0.0,
            source_counts=(), pc_funnel=funnel,
        )
        buffer = io.StringIO()
        with (
            mock.patch.object(
                probe_pc_funnel, "evaluate_recovery_seed", return_value=evaluation
            ),
            contextlib.redirect_stdout(buffer),
        ):
            code = probe_pc_funnel.main(argv)
        return code, buffer.getvalue()

    def test_a_trailing_flag_names_itself_instead_of_dying_on_an_index(self) -> None:
        # Hours into a detached sweep, an IndexError traceback in a log nobody
        # is watching is the worst way to learn the command line was wrong.
        with self.assertRaises(SystemExit) as raised:
            probe_pc_funnel._pop_value(["--seeds"], "--seeds", int)
        self.assertIn("--seeds", str(raised.exception))

    def test_a_clean_run_reports_its_rates(self) -> None:
        code, out = self._run(["probe", "--seeds", "3", "parity_piececount"])

        self.assertEqual(code, 0)
        self.assertIn("route_commit>0", out)
        self.assertIn("route_complete>0", out)

    def test_a_defective_library_suppresses_every_rate(self) -> None:
        code, out = self._run(
            ["probe", "--seeds", "3", "parity_piececount"], defective=1
        )

        self.assertEqual(code, 1)
        self.assertIn("route_miss_defective = 3", out)
        # The rates must be absent, not merely accompanied by a warning: a
        # reader who skims to the percentages would trust them.
        self.assertNotIn("route_commit>0", out)
        self.assertNotIn("route_complete>0", out)
        self.assertNotIn("pc_count>0", out)

    def test_the_summed_funnel_still_prints_when_the_gate_trips(self) -> None:
        # Suppressing the diagnosis along with the rates would leave the
        # operator with a failure and nothing to act on.
        _code, out = self._run(
            ["probe", "--seeds", "3", "parity_piececount"], defective=1
        )

        self.assertIn("summed funnel:", out)


class NoStrandedSetupRouteTest(unittest.TestCase):
    """Every committed setup route leaves a residue stage 2 can key.

    This was ``HoldFreeSetupRouteDefectTest``, which pinned the opposite: 41 of
    the then 2128 setup routes realised their pattern without ever picking the I up,
    leaving a residue observed as ``(current='I', hold=None,
    next_queue_bag_index=0)`` while all 8604 completion routes carry
    ``(hold='I', bag_index=1)``. ``_compatible_start_observation`` compares
    ``next_queue_bag_index`` for equality, so those routes ran all six of their
    pieces and converted at stage 2 with probability zero -- worth 0.69 points
    of opener PC rate.

    ``build_setup_route``'s DFS now refuses that realisation at its base case
    and backtracks to the hold-using one, which all 41 orderings had. The
    library was regenerated; the completion library did not change, because
    stage 2's only inputs are the residue mask and its bag index and neither
    moved.

    **If any of these fails, the generator regressed or the library was
    rebuilt from a generator that had.** The stranded routes are silent in
    every counter the funnel exposes: they commit, they emit six targets, and
    then the residue simply matches nothing.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.setups = load_pc_routes_json(SETUP_PATH)
        cls.completions = load_pc_routes_json(COMPLETION_PATH)

    def _hold_free(self):
        return [
            route
            for route in self.setups
            if not any(target.used_hold for target in route.targets)
        ]

    def test_no_committed_setup_route_is_hold_free(self) -> None:
        # The fast proxy for "the residue holds the I". Replaying all 3780
        # routes to read each residue takes half an hour; the two were shown to
        # identify the same set, and the sampled replay below keeps the proxy
        # honest.
        self.assertEqual([route.name for route in self._hold_free()], [])

    def test_every_completion_route_expects_its_withheld_piece_in_hold(self) -> None:
        # The other half of what used to be a mismatch: a completion has to be
        # keyed to the hold its own stage-1 combination leaves, or the setup
        # route runs its six locks and converts at zero. One key per withheld
        # piece now, and each is the key its combination's setup routes
        # present -- checked per route, not as a set, so a completion filed
        # under another combination's hold cannot hide in the union.
        for route in self.completions:
            combination, _bag2 = _route_pattern_and_bag(route)
            with self.subTest(route=route.name):
                self.assertEqual(
                    (
                        route.start_observation.hold,
                        route.start_observation.next_queue_bag_index,
                    ),
                    (_HELD[combination], 1),
                )

    def test_sampled_setup_routes_leave_a_residue_a_completion_answers(self) -> None:
        # Replay, not the used_hold proxy, and through the same lookup the
        # runtime performs. Spread across the file so both patterns are covered:
        # it is written standard-first, and a leading slice would check half.
        library = PcTransitionLibrary(self.completions)
        sample = _spread(self.setups, 24)
        self.assertEqual(
            {_route_pattern_and_bag(route)[0] for route in sample}, set(_PATTERNS)
        )
        for route in sample:
            combination, bag_order = _route_pattern_and_bag(route)
            with self.subTest(route=route.name):
                residue = replay_route(
                    Board(list(bag_order) + list(_BAG2_FILLER)), route
                )
                self.assertIsNotNone(residue)
                observation = _route_observation(residue)
                self.assertEqual(
                    (observation.hold, observation.next_queue_bag_index),
                    (_HELD[combination], 1),
                )
                # _BAG2_FILLER is one specific bag-2 ordering, so this could
                # only ever assert a completion exists for THAT tail; the
                # population claim is the coverage metadata's. It is no longer
                # even that: the Z/S combinations convert 68.690% of bag-2
                # orderings, so a keyed miss here is coverage, not a defect.
                # What must still hold is that any route returned is one built
                # for THIS combination's hold -- a lookup answering with
                # another combination's completion would be the stranding bug
                # in a new costume.
                for candidate in library.routes_for_observation(observation):
                    self.assertEqual(
                        candidate.start_observation.hold, _HELD[combination]
                    )

    def test_the_coverage_metadata_records_no_stranded_routes(self) -> None:
        coverage = json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))
        self.assertEqual(coverage["stage1_stranded_routes"], 0)
        self.assertFalse(coverage["truncated"])
        for pattern_name in _PATTERNS:
            stage1 = coverage["stage1"][pattern_name]
            self.assertEqual(stage1["orderings_stranded"], 0)
            self.assertEqual(stage1["orderings_keyable"], stage1["orderings_solved"])

    def test_the_opener_rate_is_the_product_the_metadata_reports(self) -> None:
        # Recomputed from the parts rather than trusted: opener_pc_rate is the
        # headline number every later measurement is compared against, and it
        # is written by the same run that wrote the parts.
        #
        # It cannot be collapsed to one multiplication any more. Each ordering
        # converts at the stage-2 rate of the combination the RUNTIME will
        # commit for it -- the first in emission order that covers it -- and
        # those rates now differ (85.357% withholding the I, 68.690%
        # withholding the chiral piece). So the sum is over combinations,
        # weighted by how many orderings each is the committed one for.
        coverage = json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))
        combined = coverage["stage1"]["combined"]
        attributed = {
            name: coverage["stage1"][name]["orderings_attributed"]
            for name, _held in _COMBINATIONS
        }
        # The attribution must partition the keyable orderings, or the weights
        # are being counted twice or lost.
        self.assertEqual(sum(attributed.values()), combined["orderings_keyable"])
        product = (
            sum(
                attributed[name] * coverage["stage2"][name]["orderings_rate"]
                for name, _held in _COMBINATIONS
            )
            / combined["orderings_tested"]
        )
        self.assertAlmostEqual(coverage["opener_pc_rate"], product, places=9)
        # And the mirror pair still agrees with itself, which is the
        # independent check on the second sweep of each shape.
        self.assertEqual(
            coverage["stage2"]["standard"]["orderings_rate"],
            coverage["stage2"]["mirrored"]["orderings_rate"],
        )
        self.assertEqual(
            coverage["stage2"]["standardZ"]["orderings_rate"],
            coverage["stage2"]["mirroredS"]["orderings_rate"],
        )
        # 0.3279 before stage 1 started searching for the residue SHAPE rather
        # than one assignment of letters to it. Stage 2 is untouched by that
        # change -- the completion library came out byte identical -- so the
        # whole of the difference is stage 1's 38.41% -> 43.49%.
        # 0.32788 rigid; 0.37124 once stage 1 searched the residue SHAPE;
        # 0.54296 with the Z/S combinations; 0.61995 with the O pair as well;
        # 0.69062 with the 4x6 block, the first BALANCED residue and so the
        # first combination able to withhold a T.
        # Stage 2 for hold-I is untouched throughout -- 4302/5040 in all five.
        self.assertAlmostEqual(coverage["opener_pc_rate"], 0.6906, places=4)
        self.assertEqual(coverage["stage2"]["standard"]["orderings_solved"], 4302)


# A bag-1 ordering the standard assignment realises whose *first* DFS solution
# places the six pattern pieces in arrival order and therefore never picks the
# I up. One of the 41 the pre-fix generator stranded; it also admits a
# hold-using solution, which is what makes the fix free.
_STRANDED_BAG_ORDER = "LOJTZSI"


class SetupRouteHoldRequirementTest(unittest.TestCase):
    """``require_hold`` is a search constraint, not a post-filter.

    A six-lock realisation that never picks the held piece up leaves a residue
    observed as ``(current='I', hold=None, next_queue_bag_index=0)``. Every one
    of the 8604 completion routes is keyed ``(hold='I', bag_index=1)``, and
    ``_compatible_start_observation`` compares ``next_queue_bag_index`` for
    equality, so such a route runs all six of its pieces and then converts at
    stage 2 with probability zero.

    Rejecting it at the DFS base case rather than after the search returns is
    the whole fix: ``walk`` backtracks and finds the hold-using realisation
    instead. A post-filter would drop the ordering entirely and cost coverage.
    """

    def test_the_unconstrained_search_still_finds_the_hold_free_route(self) -> None:
        # The negative half. Without this the constrained result below could be
        # the only route that ever existed and the test would prove nothing.
        route = build_setup_route(_STRANDED_BAG_ORDER, require_hold=None)
        self.assertIsNotNone(route)
        self.assertFalse(any(target.used_hold for target in route.targets))
        residue = replay_route(
            Board(list(_STRANDED_BAG_ORDER) + list(_BAG2_FILLER)), route
        )
        observation = _route_observation(residue)
        self.assertEqual(
            (observation.current, observation.hold, observation.next_queue_bag_index),
            ("I", None, 0),
        )

    def test_the_constraint_backtracks_to_a_keyable_route(self) -> None:
        route = build_setup_route(_STRANDED_BAG_ORDER)
        self.assertIsNotNone(route, "the constraint must backtrack, not reject")
        self.assertTrue(any(target.used_hold for target in route.targets))
        residue = replay_route(
            Board(list(_STRANDED_BAG_ORDER) + list(_BAG2_FILLER)), route
        )
        observation = _route_observation(residue)
        self.assertEqual((observation.hold, observation.next_queue_bag_index), ("I", 1))
        # Same six cells: the constraint chooses between realisations of the
        # pattern, it does not relax the pattern.
        self.assertTrue(board_matches_pattern(residue, STANDARD_PCO_HOLD_I))

    def test_the_keyable_route_reaches_a_completion_the_stranded_one_cannot(
        self,
    ) -> None:
        # The point of the whole exercise, asserted against the committed
        # stage-2 library through the lookup the runtime uses.
        library = PcTransitionLibrary(load_pc_routes_json(COMPLETION_PATH))
        board = Board(list(_STRANDED_BAG_ORDER) + list(_BAG2_FILLER))
        stranded = _route_observation(
            replay_route(board, build_setup_route(_STRANDED_BAG_ORDER, require_hold=None))
        )
        keyable = _route_observation(
            replay_route(board, build_setup_route(_STRANDED_BAG_ORDER))
        )
        self.assertEqual(library.routes_for_observation(stranded), ())
        self.assertNotEqual(library.routes_for_observation(keyable), ())

    def test_an_ordering_whose_first_solution_already_holds_is_untouched(self) -> None:
        # 2087 of the then 2128 committed routes were in this case. The
        # constraint is satisfied by the first solution the DFS reaches, so it
        # returns the same targets and that regeneration was a 41-route change,
        # not a 2128.
        with_hold = build_setup_route(_PCO_BAG_ORDER)
        without = build_setup_route(_PCO_BAG_ORDER, require_hold=None)
        self.assertEqual(with_hold.targets, without.targets)

    def test_residue_board_inherits_the_constraint(self) -> None:
        # residue_board keys the entire stage-2 library. Built from a stranded
        # route it would key all 4302 completions to an observation no
        # hold-using setup route can ever present -- a silently empty opener,
        # generated over two and a half hours.
        observation = _route_observation(residue_board(_STRANDED_BAG_ORDER))
        self.assertEqual((observation.hold, observation.next_queue_bag_index), ("I", 1))

    def test_an_ordering_the_pattern_cannot_realise_is_still_a_miss(self) -> None:
        # The constraint must not turn a miss into a crash or a false positive.
        self.assertIsNone(build_setup_route("ISZLOTJ"))
        self.assertIsNone(build_setup_route("ISZLOTJ", require_hold=None))


def _brute_force_tilings(cells, pieces):
    """Every exact cover of ``cells``, found without the lowest-cell pivot.

    A deliberately different algorithm from ``enumerate_tilings``: it walks the
    pieces in a fixed order and tries every placement of each, so a bug in the
    pivot logic -- the thing that makes the real one fast and makes it emit
    each tiling exactly once -- cannot be present in both.
    """
    pieces = tuple(pieces)
    found = []

    def walk(index, uncovered, acc):
        if index == len(pieces):
            if not uncovered:
                found.append(dict(acc))
            return
        piece = pieces[index]
        for placement in piece_placements(piece, cells):
            if placement <= uncovered:
                acc[piece] = placement
                walk(index + 1, uncovered - placement, acc)
                del acc[piece]

    walk(0, frozenset(cells), {})
    return found


def _is_a_real_placement(piece, placement):
    """True when ``placement`` is some rotation of ``piece``, translated."""
    placement = frozenset(placement)
    for offsets in CELLS[piece].values():
        for anchor_row, anchor_col in placement:
            shifted = frozenset(
                (anchor_row + drow, anchor_col + dcol) for drow, dcol in offsets
            )
            if shifted == placement:
                return True
    return False


class PieceShapeEnumerationTest(unittest.TestCase):
    """``piece_placements`` -- the shape half, which knows nothing about drops."""

    def test_every_placement_is_four_cells_inside_the_region(self) -> None:
        cells = pattern_cells(STANDARD_PCO_HOLD_I)
        for piece in "IJLOSTZ":
            for placement in piece_placements(piece, cells):
                self.assertEqual(len(placement), 4, piece)
                self.assertLessEqual(placement, cells, piece)

    def test_every_placement_is_a_real_rotation_of_the_piece(self) -> None:
        cells = pattern_cells(STANDARD_PCO_HOLD_I)
        for piece in "IJLOSTZ":
            for placement in piece_placements(piece, cells):
                self.assertTrue(
                    _is_a_real_placement(piece, placement),
                    f"{piece} {sorted(placement)} is not a rotation of {piece}",
                )

    def test_the_canonical_landings_are_among_the_placements(self) -> None:
        # The floor: whatever else the enumeration finds, it must at least
        # rediscover the six landings the committed library already executes.
        cells = pattern_cells(STANDARD_PCO_HOLD_I)
        for piece, placement in STANDARD_PCO_HOLD_I.items():
            self.assertIn(placement, piece_placements(piece, cells))

    def test_rotations_that_coincide_collapse(self) -> None:
        # O has four rotations and one shape. Four entries here would multiply
        # the tiling count by four with no new tiling in it.
        square = frozenset(((38, 0), (38, 1), (39, 0), (39, 1)))
        self.assertEqual(piece_placements("O", square), (square,))

    def test_a_piece_that_does_not_fit_yields_nothing(self) -> None:
        square = frozenset(((38, 0), (38, 1), (39, 0), (39, 1)))
        self.assertEqual(piece_placements("I", square), ())

    def test_an_empty_region_yields_nothing(self) -> None:
        self.assertEqual(piece_placements("O", frozenset()), ())


class TilingEnumerationTest(unittest.TestCase):
    """``enumerate_tilings`` -- every way the residue shape can be filled.

    The central claim of the retiling work, and the one that turned out much
    weaker than hoped: the PCO residue is nearly rigid. Enumerating its tilings
    adds one arrangement per shape, not dozens.
    """

    def test_the_standard_residue_admits_exactly_two_tilings(self) -> None:
        # 24 cells, six named pieces, one each. Measured, not assumed: the left
        # staircase has a unique S/T/Z tiling and the right 3x4 rectangle has
        # two J/L/O arrangements, one the 180-degree turn of the other.
        self.assertEqual(len(pattern_tilings(STANDARD_PCO_HOLD_I)), 2)

    def test_the_mirrored_residue_admits_exactly_two_tilings(self) -> None:
        self.assertEqual(len(pattern_tilings(MIRRORED_PCO_HOLD_I)), 2)

    def test_the_canonical_assignment_is_the_first_tiling(self) -> None:
        # Load-bearing: the DFS tries tilings in this order, so an ordering the
        # rigid assignment already realised keeps the route the committed
        # library carries, and retiling can only ever ADD orderings.
        for pattern in (STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I):
            self.assertEqual(pattern_tilings(pattern)[0], pattern)

    def test_every_tiling_fills_exactly_the_same_cells(self) -> None:
        # This is what makes retiling free of a stage-2 regeneration: the
        # completion library is solved against the residue MASK, and a mask
        # cannot see which letter filled a cell.
        for pattern in (STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I):
            expected = pattern_cells(pattern)
            for tiling in pattern_tilings(pattern):
                self.assertEqual(pattern_cells(tiling), expected)

    def test_every_tiling_uses_each_piece_exactly_once_without_overlap(self) -> None:
        for pattern in (STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I):
            for tiling in pattern_tilings(pattern):
                self.assertEqual(set(tiling), set(pattern))
                cells = [cell for placement in tiling.values() for cell in placement]
                self.assertEqual(len(cells), len(set(cells)), "tiles overlap")

    def test_every_tile_is_a_real_rotation_of_its_piece(self) -> None:
        for pattern in (STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I):
            for tiling in pattern_tilings(pattern):
                for piece, placement in tiling.items():
                    self.assertTrue(_is_a_real_placement(piece, placement))

    def test_it_agrees_with_a_brute_force_over_the_real_residue(self) -> None:
        # Checked against a second implementation that does not use the
        # lowest-uncovered-cell pivot, on the region that matters.
        for pattern in (STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I):
            cells = pattern_cells(pattern)
            mine = [
                tuple(sorted((p, tuple(sorted(c))) for p, c in tiling.items()))
                for tiling in enumerate_tilings(cells, sorted(pattern))
            ]
            theirs = [
                tuple(sorted((p, tuple(sorted(c))) for p, c in tiling.items()))
                for tiling in _brute_force_tilings(cells, sorted(pattern))
            ]
            self.assertEqual(set(mine), set(theirs))
            self.assertEqual(len(mine), len(set(mine)), "a tiling was emitted twice")

    def test_it_agrees_with_a_brute_force_on_a_region_with_more_tilings(self) -> None:
        # The PCO residue is nearly rigid, so agreeing on it is weak evidence.
        # The right 3x4 rectangle taken alone is the richer case: three
        # different distinct-piece triples tile it, two ways each.
        rectangle = frozenset(
            (row, col) for row in range(36, 40) for col in range(7, 10)
        )
        for pieces in (("J", "L", "O"), ("J", "L", "S"), ("J", "L", "Z")):
            mine = [
                tuple(sorted((p, tuple(sorted(c))) for p, c in tiling.items()))
                for tiling in enumerate_tilings(rectangle, pieces)
            ]
            theirs = [
                tuple(sorted((p, tuple(sorted(c))) for p, c in tiling.items()))
                for tiling in _brute_force_tilings(rectangle, pieces)
            ]
            self.assertEqual(set(mine), set(theirs))
            self.assertEqual(len(mine), 2, pieces)

    def test_a_region_the_pieces_cannot_fill_admits_nothing(self) -> None:
        rectangle = frozenset(
            (row, col) for row in range(36, 40) for col in range(7, 10)
        )
        # T is the only checkerboard-unbalanced tetromino and a 3x4 rectangle
        # is balanced, so exactly one T among three pieces cannot tile it
        # whatever the other two are.
        self.assertEqual(enumerate_tilings(rectangle, ("T", "J", "O")), ())

    def test_a_region_of_the_wrong_size_admits_nothing(self) -> None:
        self.assertEqual(
            enumerate_tilings(pattern_cells(STANDARD_PCO_HOLD_I), "JLO"), ()
        )
        self.assertEqual(enumerate_tilings(frozenset(), ("O",)), ())

    def test_pattern_cells_is_the_union_and_is_twenty_four_cells(self) -> None:
        for pattern in (STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I):
            self.assertEqual(len(pattern_cells(pattern)), 24)
            self.assertEqual(
                pattern_cells(pattern), frozenset().union(*pattern.values())
            )


# Two bag-1 orderings the RIGID assignment already covers, and whose retiled
# DFS reaches a tiling-two landing before the canonical one if candidates are
# preferred by lock enumeration order rather than by which tiling they belong
# to. They are two of the 238 routes the first cut of this change silently
# rewrote, found by rebuilding the whole committed library and diffing it.
#
# A stride sample of the library does not contain them, so it does not catch
# that regression -- measured, after the stride sample let the mutation
# through. These are named fixtures for exactly that reason.
_RETILING_ORDER_TRAPS = (("standard", "JTSZLOI"), ("mirrored", "LTJSOIZ"))


class SetupRouteRetilingTest(unittest.TestCase):
    """``build_setup_route`` searches for the residue SHAPE, not one assignment.

    The rigid search is still reachable with ``tilings=(pattern,)``, which is
    what the "this ordering is a miss" claims are measured against.
    """

    def test_a_rigid_search_is_still_available(self) -> None:
        route = build_setup_route(_PCO_BAG_ORDER, tilings=(STANDARD_PCO_HOLD_I,))
        self.assertIsNotNone(route)
        self.assertEqual(route.targets, build_setup_route(_PCO_BAG_ORDER).targets)

    def test_an_ordering_the_rigid_search_already_covered_is_untouched(self) -> None:
        # The committed library's routes must not be rewritten by retiling: the
        # canonical assignment is tried first, so the DFS reaches the same
        # solution it always did.
        for order in (_PCO_BAG_ORDER, _SECOND_PCO_BAG_ORDER, _STRANDED_BAG_ORDER):
            rigid = build_setup_route(order, tilings=(STANDARD_PCO_HOLD_I,))
            retiled = build_setup_route(order)
            self.assertIsNotNone(rigid, order)
            self.assertEqual(rigid.targets, retiled.targets, order)

    def test_an_ordering_whose_alternate_landing_is_enumerated_first(self) -> None:
        """The canonical route wins even when a tiling-two landing is nearer.

        The narrow version of the test below, and the one that actually kills
        the regression: these two orderings are covered by the rigid search and
        the retiled DFS must return the rigid search's route for them, not the
        equally valid tiling-two route it reaches first in lock order.
        """
        for pattern_name, order in _RETILING_ORDER_TRAPS:
            pattern = _PATTERNS[pattern_name]
            with self.subTest(order=order):
                rigid = build_setup_route(order, pattern=pattern, tilings=(pattern,))
                retiled = build_setup_route(order, pattern=pattern)
                self.assertIsNotNone(rigid, "fixture must be covered rigidly")
                self.assertIsNotNone(retiled)
                self.assertEqual(rigid.targets, retiled.targets)

    def test_retiling_is_additive_across_a_spread_of_the_library(self) -> None:
        """Wherever the rigid search has a route, retiling returns that route.

        Three hand-picked orderings do not test this: the first cut of the
        retiled DFS preferred whichever landing the lock enumeration reached
        first, whatever tiling it belonged to, and rewrote 238 of the 2128
        committed routes with equivalent realisations. All three fixtures above
        happened to be among the 1890 it left alone. This samples both patterns
        across the whole library and is what failed on that cut.

        Not circular: the comparison is against a search restricted to the
        rigid assignment, computed here, not against the committed file.
        """
        # Only the hold-I combinations: "the rigid assignment" is
        # STANDARD_PCO_HOLD_I and its mirror, and a standardZ route has no
        # rigid predecessor to preserve -- the whole combination is new.
        routes = [
            route
            for route in load_pc_routes_json(SETUP_PATH)
            if _HELD[_route_pattern_and_bag(route)[0]] == "I"
        ]
        sample = _spread(routes, 30)
        self.assertEqual(
            {_route_pattern_and_bag(route)[0] for route in sample},
            {name for name, held in _COMBINATIONS if held == "I"},
        )
        compared = 0
        for route in sample:
            pattern_name, bag_order = _route_pattern_and_bag(route)
            pattern = _PATTERNS[pattern_name]
            with self.subTest(route=route.name):
                rigid = build_setup_route(
                    bag_order,
                    pattern=pattern,
                    name=f"pco-setup-{pattern_name}",
                    tilings=(pattern,),
                )
                if rigid is None:
                    # A retiling-only ordering: the rigid search has nothing to
                    # preserve, which is the whole point of the change.
                    continue
                compared += 1
                self.assertEqual(rigid.targets, route.targets)
        # Guard against the sample degenerating into all retiling-only
        # orderings, which would make the loop above assert nothing.
        self.assertGreaterEqual(compared, 10)

    def test_every_route_fills_the_residue_shape_and_holds_the_i(self) -> None:
        for order in (_PCO_BAG_ORDER, _SECOND_PCO_BAG_ORDER, _STRANDED_BAG_ORDER):
            route = build_setup_route(order)
            final = replay_route(_pco_board(order), route)
            self.assertIsNotNone(final, order)
            self.assertEqual(_occupied_cells(final), pattern_cells(STANDARD_PCO_HOLD_I))
            self.assertEqual(final.hold, "I")

    def test_a_retiled_route_leaves_the_committed_residue_mask(self) -> None:
        # The whole reason the completion library survives this change: stage 2
        # is solved against this integer and nothing else about the board.
        committed = json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))
        expected = committed["stage1"]["standard"]["residue_mask"]
        route = build_setup_route(_PCO_BAG_ORDER)
        self.assertEqual(
            residue_mask(replay_route(_pco_board(_PCO_BAG_ORDER), route)), expected
        )

    def test_the_six_targets_are_one_coherent_tiling(self) -> None:
        # A DFS that narrowed its candidates wrongly could mix two tilings and
        # leave cells uncovered. Checked piece by piece against the tiling set.
        route = build_setup_route(_PCO_BAG_ORDER)
        placed: dict[str, frozenset] = {}
        state = _pco_board(_PCO_BAG_ORDER)
        for target in route.targets:
            resolved = resolve_target(state, target)
            self.assertIsNotNone(resolved)
            placed[target.piece] = added_cells(state.grid, resolved.new_grid)
            state = resolved.board
        self.assertIn(placed, [dict(t) for t in pattern_tilings(STANDARD_PCO_HOLD_I)])

    def test_a_bag_that_is_not_a_bag_is_still_a_miss(self) -> None:
        self.assertIsNone(build_setup_route("IIIIIII"))

    def test_some_bags_build_neither_residue_however_they_are_tiled(self) -> None:
        """"PCO is buildable from any bag-1 ordering" is false. Named cases.

        That claim reached this project as an established fact about PCO and it
        is not one -- not for a fixed residue shape played in forced queue
        order. Exhaustively, 748 of the 5040 bag-1 orderings (one in 6.7) build
        neither mirror under ANY of the six (shape, withheld piece)
        combinations. These three are members of that set.

        The condition tested is deliberately more generous than anything the
        shipped library can execute: both mirrors, every tiling of each, and
        any of the three pieces a tiling can withhold -- not just the I. So a
        failure here means a bag that was unbuildable has become buildable,
        which would be a real and welcome result, not a broken test.
        """
        unbuildable = ("OTISJLZ", "ITZOSLJ", "ZOSTLIJ")
        combinations = []
        for pattern in (STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I):
            region = pattern_cells(pattern)
            for held in "IJLOSTZ":
                tilings = enumerate_tilings(
                    region, [piece for piece in "IJLOSTZ" if piece != held]
                )
                if tilings:
                    combinations.append((held, tilings))
        # Six: three withheld pieces per mirror. Asserted so that a change
        # narrowing the enumeration cannot make this test pass vacuously.
        self.assertEqual(len(combinations), 6)

        for order in unbuildable:
            for held, tilings in combinations:
                with self.subTest(order=order, held=held):
                    self.assertIsNone(
                        build_setup_route(
                            order,
                            pattern=tilings[0],
                            tilings=tilings,
                            require_hold=held,
                        )
                    )

    def test_the_bag_the_hold_i_search_rejects_is_not_an_unbuildable_bag(self) -> None:
        # ISZLOTJ is what test_returns_none_for_a_real_bag_the_stack_order_rejects
        # pins, and it is easy to quote as an example of a bag PCO cannot be
        # built from. It is not one: withhold the O or the chiral piece and
        # both mirrors go up. The distinction matters because the two facts
        # support completely different conclusions about the ceiling.
        built = []
        for pattern in (STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I):
            region = pattern_cells(pattern)
            for held in "IJLOSTZ":
                tilings = enumerate_tilings(
                    region, [piece for piece in "IJLOSTZ" if piece != held]
                )
                if not tilings:
                    continue
                route = build_setup_route(
                    "ISZLOTJ", pattern=tilings[0], tilings=tilings, require_hold=held
                )
                if route is not None:
                    built.append(held)
        self.assertIsNone(build_setup_route("ISZLOTJ"), "the I search must still miss")
        self.assertNotIn("I", built)
        self.assertEqual(sorted(set(built)), ["O", "S", "Z"])

    def test_an_empty_tiling_set_is_a_miss_not_a_crash(self) -> None:
        self.assertIsNone(build_setup_route(_PCO_BAG_ORDER, tilings=()))


class ValueOrderedLibraryTest(unittest.TestCase):
    """The setup library must be written best-stage-2-rate first.

    Every combination shares one stage-1 key: the empty board observes
    ``(current=bag1[0], hold=None, preview=bag1[1:6], bag_index=1)`` whatever
    the route intends to withhold. So a bag covered by both a hold-``I``
    combination and a hold-``Z``/``S`` one offers two candidates under one key,
    and ``_commit_library_route`` commits the first that resolves -- in library
    order. The choice is made at the empty board, before bag 2 is visible, so
    it cannot be made on the board and has to be made at generation time.

    Getting it wrong costs the difference between two families' stage-2 rates
    on every contested ordering, and **nothing in the funnel says so**: both
    routes commit, both emit six targets, both leave a residue a completion is
    keyed to. Only the conversion rate differs.

    The invariant is "the best-converting family that covers this ordering is
    the one that commits", NOT "hold-I wins". Those were the same statement
    while the hold-I families were the best; the 4x6 block converts at 88.57%
    and they are not any more.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.setups = load_pc_routes_json(SETUP_PATH)
        cls.library = PcTransitionLibrary(cls.setups)
        cls.rank = {name: index for index, (name, _held) in enumerate(_COMBINATIONS)}
        cls.hold_i = {name for name, held in _COMBINATIONS if held == "I"}
        coverage = json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))
        cls.stage2 = {
            name: coverage["stage2"][name]["orderings_rate"]
            for name, _held in _COMBINATIONS
        }
        cls.by_order: dict[str, list[str]] = {}
        for route in cls.setups:
            combination, bag_order = _route_pattern_and_bag(route)
            cls.by_order.setdefault(bag_order, []).append(combination)

    def _contested(self) -> list[str]:
        """Orderings two families with DIFFERENT stage-2 rates both cover.

        Two families on the same rate are not contested in any way that
        matters: whichever commits, the ordering converts identically. Before
        the block was added this was spelled "a hold-I and a non-hold-I", which
        meant the same thing only because the hold-I pair was the top rate.
        """
        return sorted(
            order
            for order, names in self.by_order.items()
            if len({self.stage2[name] for name in names}) > 1
        )

    def _best(self, order: str) -> float:
        return max(self.stage2[name] for name in self.by_order[order])

    def test_the_file_is_written_in_descending_stage_two_value_order(self) -> None:
        # The cheap guard. Necessary but nowhere near sufficient on its own --
        # it says the file is sorted, not that sorting is what protects the
        # rate. The runtime tests below say that.
        ranks = [
            self.rank[_route_pattern_and_bag(route)[0]] for route in self.setups
        ]
        self.assertEqual(ranks, sorted(ranks))
        self.assertEqual(set(ranks), set(self.rank.values()))

    def test_the_runtime_commits_the_best_converting_route(self) -> None:
        contested = self._contested()
        # Guard against the sample degenerating: if retiling ever made the
        # hold-I combinations cover everything the others do, there would be
        # no contested orderings and the loop would assert nothing.
        self.assertGreater(len(contested), 100)
        for bag_order in _spread(contested, 8):
            with self.subTest(bag_order=bag_order):
                state = _CommitmentState()
                board = Board(list(bag_order) + list(_BAG2_FILLER))

                emitted, gap = _commit_library_route(
                    board, state, _cheap_pc(), self.library
                )

                self.assertIsNotNone(emitted)
                self.assertFalse(gap)
                committed, _order = _route_pattern_and_bag(state.route)
                self.assertEqual(
                    self.stage2[committed], self._best(bag_order),
                    "committed the cheaper route",
                )

    def test_the_committed_route_holds_the_best_family_piece(self) -> None:
        # The same claim one level down, in the units the value order is about:
        # not "which route name" but "which piece the residue is holding",
        # which is what decides which completion library the residue can reach.
        held_by = dict(_COMBINATIONS)
        for bag_order in _spread(self._contested(), 8):
            with self.subTest(bag_order=bag_order):
                state = _CommitmentState()
                board = Board(list(bag_order) + list(_BAG2_FILLER))
                _commit_library_route(board, state, _cheap_pc(), self.library)

                residue = replay_route(
                    Board(list(bag_order) + list(_BAG2_FILLER)), state.route
                )

                self.assertIsNotNone(residue)
                committed, _order = _route_pattern_and_bag(state.route)
                self.assertEqual(
                    _route_observation(residue).hold, held_by[committed]
                )
                self.assertEqual(
                    self.stage2[committed], self._best(bag_order)
                )

    def test_a_wrongly_ordered_library_commits_the_lower_value_route(self) -> None:
        """The positive control: file order is what decides, so it must be right.

        Without this the two tests above could pass because a hold-I route
        happens to be the only executable one, and the ordering would be doing
        no work. This feeds the runtime the identical routes in the opposite
        order and shows it takes the other one -- which is the failure mode
        being guarded against, reproduced on demand.
        """
        reversed_library = PcTransitionLibrary(
            tuple(
                sorted(
                    self.setups,
                    key=lambda route: -self.rank[_route_pattern_and_bag(route)[0]],
                )
            )
        )
        flipped = 0
        for bag_order in _spread(self._contested(), 8):
            state = _CommitmentState()
            board = Board(list(bag_order) + list(_BAG2_FILLER))

            emitted, _gap = _commit_library_route(
                board, state, _cheap_pc(), reversed_library
            )

            if emitted is None:
                continue
            committed, _order = _route_pattern_and_bag(state.route)
            if self.stage2[committed] < self._best(bag_order):
                flipped += 1
                residue = replay_route(
                    Board(list(bag_order) + list(_BAG2_FILLER)), state.route
                )
                # And the residue is holding a different piece, so it reaches a
                # lower-converting completion library instead.
                self.assertEqual(
                    _route_observation(residue).hold, dict(_COMBINATIONS)[committed]
                )
        self.assertGreater(
            flipped, 0, "reversing the library changed nothing -- order is not load-bearing?"
        )


class OpenerRouteLibraryLoaderTest(unittest.TestCase):
    """``ttr.agent.blitz.opener_routes`` -- the play-time half of the libraries.

    The generator writes them; this is where anything that plays finds them.
    Before it existed the only loader lived in ``probe_pc_funnel.py`` and read
    the paths out of the build script, so nothing shipping could switch the
    opener on without importing a generator.
    """

    def test_the_generator_writes_where_the_play_path_reads(self) -> None:
        # One set of literals, not two. If these ever diverge the sweep writes
        # a library nothing loads, and the only symptom is a silent coverage
        # zero three hours after the run started.
        self.assertIs(SETUP_PATH, OPENER_SETUP_ROUTE_PATH)
        self.assertIs(COMPLETION_PATH, OPENER_COMPLETION_ROUTE_PATH)
        self.assertIs(COVERAGE_PATH, OPENER_ROUTE_COVERAGE_PATH)

    def test_loads_both_committed_libraries(self) -> None:
        setup, completion = load_opener_route_libraries()
        self.assertIsInstance(setup, PcTransitionLibrary)
        self.assertIsInstance(completion, PcTransitionLibrary)
        self.assertEqual(len(setup.routes), len(load_pc_routes_json(SETUP_PATH)))
        self.assertEqual(
            len(completion.routes), len(load_pc_routes_json(COMPLETION_PATH))
        )
        self.assertTrue(setup.routes)
        self.assertTrue(completion.routes)

    def test_explicit_paths_are_used_instead_of_the_committed_ones(self) -> None:
        # Kills a loader that accepts the arguments and ignores them -- which
        # would look correct on every call that passes no paths, i.e. all of
        # them until someone actually needs an override.
        route = build_setup_route(_PCO_BAG_ORDER)
        with tempfile.TemporaryDirectory() as directory:
            elsewhere = Path(directory) / "one_route.json"
            save_pc_routes_json((route,), elsewhere)
            setup, completion = load_opener_route_libraries(elsewhere, elsewhere)
        self.assertEqual(len(setup.routes), 1)
        self.assertEqual(len(completion.routes), 1)
        self.assertEqual(setup.routes[0].name, route.name)

    def test_one_path_can_be_overridden_without_the_other(self) -> None:
        route = build_setup_route(_PCO_BAG_ORDER)
        with tempfile.TemporaryDirectory() as directory:
            elsewhere = Path(directory) / "one_route.json"
            save_pc_routes_json((route,), elsewhere)
            setup, completion = load_opener_route_libraries(setup_path=elsewhere)
        self.assertEqual(len(setup.routes), 1)
        self.assertEqual(
            len(completion.routes), len(load_pc_routes_json(COMPLETION_PATH))
        )


def _cli_args(*argv: str):
    """``ttr.cli.parse_args()`` for a command line, without touching argv."""
    with mock.patch.object(sys, "argv", ["ttr", *argv]):
        return parse_args()


class RecoveryCliEntryPointTest(unittest.TestCase):
    """``--blitz-recovery-benchmark`` and the ``--blitz-opener-routes`` switch.

    The recovery agent had no command line at all before this: ``RecoveryConfig``
    was constructed only inside ``benchmark.py`` and a handful of probe scripts,
    so the committed opener could be turned on only by editing code. These pin
    the switch and, more importantly, pin that it stays OFF.
    """

    def test_the_opener_is_off_without_the_flag(self) -> None:
        config = _recovery_config_from_args(_cli_args("--blitz-recovery-benchmark", "1"))
        self.assertIsNone(config.opener_route_library)
        self.assertIsNone(config.completion_route_library)

    def test_a_flagless_config_is_exactly_the_default_recovery_config(self) -> None:
        # The hard gate, as a test rather than as a procedure someone remembers
        # to run. Every recorded recovery baseline -- 845,188 and 785,786, and
        # probe_default_regression.py's fingerprint against ec9645d -- was
        # measured on RecoveryConfig(). A CLI whose no-flag run differed in ANY
        # field would make all of them unreproducible from the command line,
        # and the difference would not show up as an error anywhere.
        self.assertEqual(
            _recovery_config_from_args(_cli_args("--blitz-recovery-benchmark", "1")),
            RecoveryConfig(),
        )

    def test_the_handling_flags_are_deliberately_not_threaded_in(self) -> None:
        # --das defaults to 4.6 in this CLI and to 10 in DEFAULT_HANDLING, so
        # forwarding the handling flags would silently move every recovery
        # number on a run that passed no flags at all. Pinned so that "wire the
        # handling up, it is obviously an oversight" cannot land without
        # someone reading why it is not.
        args = _cli_args("--blitz-recovery-benchmark", "1", "--das", "9.5")
        self.assertEqual(_recovery_config_from_args(args).handling, DEFAULT_HANDLING)
        self.assertNotEqual(args.das, DEFAULT_HANDLING.das)

    def test_the_flag_loads_both_committed_libraries(self) -> None:
        config = _recovery_config_from_args(
            _cli_args("--blitz-recovery-benchmark", "1", "--blitz-opener-routes")
        )
        self.assertIsNotNone(config.opener_route_library)
        self.assertIsNotNone(config.completion_route_library)
        self.assertEqual(
            len(config.opener_route_library.routes),
            len(load_pc_routes_json(SETUP_PATH)),
        )
        self.assertEqual(
            len(config.completion_route_library.routes),
            len(load_pc_routes_json(COMPLETION_PATH)),
        )

    def test_either_path_override_implies_the_switch(self) -> None:
        # Passing a library path and getting no library would be the worst kind
        # of quiet: the run reports zero coverage and the operator concludes the
        # library is bad rather than that the flag did nothing.
        route = build_setup_route(_PCO_BAG_ORDER)
        with tempfile.TemporaryDirectory() as directory:
            elsewhere = Path(directory) / "one_route.json"
            save_pc_routes_json((route,), elsewhere)
            for flag in ("--blitz-opener-route-json", "--blitz-completion-route-json"):
                with self.subTest(flag=flag):
                    config = _recovery_config_from_args(
                        _cli_args("--blitz-recovery-benchmark", "1", flag, str(elsewhere))
                    )
                    self.assertIsNotNone(config.opener_route_library)
                    self.assertIsNotNone(config.completion_route_library)

    def test_no_hold_disables_hold_and_warns_that_the_opener_cannot_complete(
        self,
    ) -> None:
        args = _cli_args(
            "--blitz-recovery-seeds", "1", "--blitz-opener-routes", "--no-hold"
        )
        self.assertFalse(_recovery_config_from_args(args).allow_hold)
        stderr = io.StringIO()
        with mock.patch(
            "ttr.agent.blitz.benchmark.run_recovery_benchmark"
        ) as benchmark, contextlib.redirect_stderr(
            stderr
        ), contextlib.redirect_stdout(io.StringIO()):
            benchmark.return_value = _EMPTY_RECOVERY_SUMMARY
            benchmark_recovery_seeds(args)
        self.assertIn("--no-hold", stderr.getvalue())

    def test_the_command_runs_the_seeds_it_was_given_with_the_config_it_built(
        self,
    ) -> None:
        # End-to-end wiring without a real game: the point is that the libraries
        # reach run_recovery_benchmark, which is the one thing a config built
        # correctly and then dropped on the floor would still pass.
        args = _cli_args(
            "--blitz-recovery-seeds", "11,22", "--blitz-opener-routes",
            "--blitz-recovery-max-pieces", "12",
        )
        with mock.patch(
            "ttr.agent.blitz.benchmark.run_recovery_benchmark"
        ) as benchmark, contextlib.redirect_stdout(io.StringIO()):
            benchmark.return_value = _EMPTY_RECOVERY_SUMMARY
            self.assertEqual(benchmark_recovery_seeds(args), 1)
        seeds, = benchmark.call_args.args
        self.assertEqual(seeds, (11, 22))
        self.assertEqual(benchmark.call_args.kwargs["max_pieces"], 12)
        config = benchmark.call_args.kwargs["config"]
        self.assertIsNotNone(config.opener_route_library)
        self.assertIsNotNone(config.completion_route_library)

    def test_a_seed_count_draws_deterministic_seeds(self) -> None:
        args = _cli_args("--blitz-recovery-benchmark", "3")
        with mock.patch(
            "ttr.agent.blitz.benchmark.run_recovery_benchmark"
        ) as benchmark, contextlib.redirect_stdout(io.StringIO()):
            benchmark.return_value = _EMPTY_RECOVERY_SUMMARY
            benchmark_recovery_seeds(args)
        seeds, = benchmark.call_args.args
        self.assertEqual(len(seeds), 3)
        self.assertEqual(seeds, random_blitz_seeds(3, rng_seed=args.blitz_benchmark_rng_seed))

    def test_a_seed_list_that_parses_to_nothing_is_refused(self) -> None:
        # "--blitz-recovery-seeds ,," is truthy enough to dispatch and parses to
        # no seeds. Without the guard run_recovery_benchmark would be handed an
        # empty tuple and the command would print a report of nothing and exit 0.
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = benchmark_recovery_seeds(_cli_args("--blitz-recovery-seeds", ",,"))
        self.assertEqual(code, 2)
        self.assertIn("--blitz-recovery-seeds", stderr.getvalue())

    def test_a_defective_library_fails_the_run_loudly(self) -> None:
        # route_miss_defective is charged for a route that is unkeyed or has no
        # targets, and such a route is dropped BEFORE either miss bucket, so a
        # malformed library reads exactly like a coverage gap. probe_pc_funnel
        # refuses to print rates in that case; this command has no rates to
        # suppress, so it says so and exits non-zero instead.
        summary = RecoveryBenchmarkSummary(
            (
                RecoverySeedEvaluation(
                    seed=1, score=0, level=1, pieces_placed=1, total_frames=1,
                    pc_count=0, longest_pc_streak=0, bag_pc_fraction=0.0,
                    bridge_overhead=0.0, wall_seconds=0.0, source_counts=(),
                    pc_funnel=(("route_miss_defective", 3),),
                ),
            )
        )
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch(
            "ttr.agent.blitz.benchmark.run_recovery_benchmark", return_value=summary
        ), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = benchmark_recovery_seeds(_cli_args("--blitz-recovery-seeds", "1"))
        self.assertEqual(code, 1)
        self.assertIn("route_miss_defective=3", stderr.getvalue())

    def test_a_clean_run_exits_zero(self) -> None:
        # The negative half: without it the gate above could be an unconditional
        # failure and both tests would still pass.
        summary = RecoveryBenchmarkSummary(
            (
                RecoverySeedEvaluation(
                    seed=1, score=0, level=1, pieces_placed=1, total_frames=1,
                    pc_count=0, longest_pc_streak=0, bag_pc_fraction=0.0,
                    bridge_overhead=0.0, wall_seconds=0.0, source_counts=(),
                    pc_funnel=(("route_miss_defective", 0), ("route_commit", 2)),
                ),
            )
        )
        with mock.patch(
            "ttr.agent.blitz.benchmark.run_recovery_benchmark", return_value=summary
        ), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                benchmark_recovery_seeds(_cli_args("--blitz-recovery-seeds", "1")), 0
            )

    def test_main_dispatches_to_the_recovery_benchmark(self) -> None:
        # The flag existing and the flag being reachable are different facts.
        for argv in (
            ("--blitz-recovery-benchmark", "1"),
            ("--blitz-recovery-seeds", "12345"),
        ):
            with self.subTest(argv=argv):
                with mock.patch.object(
                    ttr.cli, "benchmark_recovery_seeds", return_value=0
                ) as command, mock.patch.object(sys, "argv", ["ttr", *argv]):
                    self.assertEqual(ttr.cli.main(), 0)
                command.assert_called_once()

    def test_main_does_not_dispatch_to_it_without_those_flags(self) -> None:
        with mock.patch.object(
            ttr.cli, "benchmark_recovery_seeds", return_value=0
        ) as command, mock.patch.object(sys, "argv", ["ttr"]), contextlib.redirect_stderr(
            io.StringIO()
        ):
            ttr.cli.main()
        command.assert_not_called()


_MASK_OBSERVATION = PcRouteObservation("I", "O", ("J", "L", "S", "T", "Z"), 1)
_MASK_TARGET = PcTarget("I", 0, BOARD_ROWS - 1, 0, 0)


class RouteBoardMaskTest(unittest.TestCase):
    """``route_board_mask`` reads the region the way the Rust bridge does."""

    def test_an_empty_board_is_zero_not_none(self) -> None:
        # Zero and None are different answers and the difference is
        # load-bearing: a setup route carries mask 0, meaning "the empty
        # board", while a route carrying None means "any board at all".
        self.assertEqual(route_board_mask(Board(list("IJLOSTZ"))), 0)

    def test_it_agrees_with_the_rust_bridge_on_a_real_residue(self) -> None:
        from ttr.agent.blitz.rust_core import _bottom_region_mask

        residue = residue_board(_STANDARD_BAG1)
        self.assertEqual(
            route_board_mask(residue),
            _bottom_region_mask(residue, PC_REGION_LINES),
        )

    def test_a_cell_above_the_region_makes_it_none(self) -> None:
        from ttr.agent.blitz.rust_core import _bottom_region_mask

        board = Board(list("IJLOSTZ"))
        board.grid[BOARD_ROWS - PC_REGION_LINES - 1][0] = "X"
        self.assertIsNone(route_board_mask(board))
        self.assertIsNone(_bottom_region_mask(board, PC_REGION_LINES))

    def test_the_bit_layout_is_row_major_from_the_top_of_the_region(self) -> None:
        board = Board(list("IJLOSTZ"))
        board.grid[BOARD_ROWS - 1][3] = "X"
        board.grid[BOARD_ROWS - PC_REGION_LINES][0] = "X"
        self.assertEqual(
            route_board_mask(board),
            (1 << ((PC_REGION_LINES - 1) * BOARD_COLS + 3)) | 1,
        )


class RouteMaskSerialisationTest(unittest.TestCase):
    def test_a_mask_round_trips(self) -> None:
        route = PcRoute("r", (_MASK_TARGET,), _MASK_OBSERVATION, 970545045379)
        self.assertEqual(pc_route_from_data(pc_route_to_data(route)), route)

    def test_zero_is_written_and_is_not_confused_with_absent(self) -> None:
        route = PcRoute("r", (_MASK_TARGET,), _MASK_OBSERVATION, 0)
        data = pc_route_to_data(route)
        self.assertEqual(data["start_mask"], 0)
        self.assertEqual(pc_route_from_data(data).start_mask, 0)

    def test_an_absent_mask_is_omitted_and_loads_as_none(self) -> None:
        # The same discipline the optional target fields keep: a library
        # written before this field existed must load, and must behave as it
        # did -- which for selection means matching every board.
        route = PcRoute("r", (_MASK_TARGET,), _MASK_OBSERVATION)
        data = pc_route_to_data(route)
        self.assertNotIn("start_mask", data)
        self.assertIsNone(pc_route_from_data(data).start_mask)


class RoutesForBoardTest(unittest.TestCase):
    """The lookup narrows on cells, and only on cells."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.standard = residue_board(_STANDARD_BAG1)
        cls.mirrored = residue_board(_MIRRORED_BAG1, pattern=MIRRORED_PCO_HOLD_I)
        cls.standard_mask = route_board_mask(cls.standard)
        cls.mirrored_mask = route_board_mask(cls.mirrored)

    def _route(self, name, board, mask):
        return PcRoute(name, (_MASK_TARGET,), _route_observation(board), mask)

    def test_the_two_residues_have_different_masks(self) -> None:
        # The premise of everything below. If the mirrors shared a mask the
        # key would be no better than the observation.
        self.assertNotEqual(self.standard_mask, self.mirrored_mask)

    def test_only_the_matching_mask_comes_back(self) -> None:
        library = PcTransitionLibrary((
            self._route("std", self.standard, self.standard_mask),
            self._route("mir", self.standard, self.mirrored_mask),
        ))
        self.assertEqual(
            [route.name for route in library.routes_for_board(self.standard)],
            ["std"],
        )

    def test_the_observation_lookup_still_returns_both(self) -> None:
        # The hazard stated as a fact rather than as a worry: the queue key
        # genuinely cannot tell these two boards apart, so every caller that
        # uses it is exposed and only the board lookup is not.
        library = PcTransitionLibrary((
            self._route("std", self.standard, self.standard_mask),
            self._route("mir", self.standard, self.mirrored_mask),
        ))
        self.assertEqual(
            sorted(
                route.name
                for route in library.routes_for_observation(
                    _route_observation(self.standard)
                )
            ),
            ["mir", "std"],
        )

    def test_a_route_with_no_mask_matches_every_board(self) -> None:
        library = PcTransitionLibrary((self._route("any", self.standard, None),))
        self.assertEqual(
            [route.name for route in library.routes_for_board(self.standard)],
            ["any"],
        )

    def test_a_board_outside_the_region_matches_only_unkeyed_routes(self) -> None:
        # Cloned before mutating. ``residue_board`` ends at a ``LegalLock``
        # taken from ``cached_legal_locks``, and that cache hands out the SAME
        # Board object every time, so writing into the result of a second call
        # corrupts the fixture the other tests in this class are using.
        stacked = clone_board(residue_board(_STANDARD_BAG1))
        stacked.grid[BOARD_ROWS - PC_REGION_LINES - 1][0] = "X"
        library = PcTransitionLibrary((
            self._route("masked", self.standard, self.standard_mask),
            self._route("any", self.standard, None),
        ))
        self.assertEqual(
            [route.name for route in library.routes_for_board(stacked)], ["any"]
        )


class MaskSeparatesTheMirrorsTest(unittest.TestCase):
    """The mask is what picks the right mirror -- proved by disabling the proxy.

    ``standard`` and ``mirrored`` both withhold the ``I``, so their residues
    share every field of the stage-2 key and differ only in cells. Before
    ``start_mask`` the only thing choosing between them was
    ``require_all_clear``: replay each candidate to an empty board and commit
    the one that gets there. That works, and it is a proxy -- it answers "does
    this route clear this board", not "is this route for this board".

    These tests neutralise the proxy rather than remove it. With
    ``route_reaches_empty`` stubbed to True, the all-clear filter admits
    everything and cannot be doing the choosing; whatever still picks the right
    route is the thing under test. The control below strips the masks under the
    same stub and shows the wrong mirror committing, which is the hazard
    reproduced on demand rather than argued about.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.completions = load_pc_routes_json(COMPLETION_PATH)
        cls.residues = {
            name: residue_board(_BAG1[name], pattern=_PATTERNS[name], held=_HELD[name])
            for name in ("standard", "mirrored")
        }
        by_bag: dict[str, dict[str, PcRoute]] = {}
        for route in cls.completions:
            combination, bag2 = _route_pattern_and_bag(route)
            if combination in ("standard", "mirrored"):
                by_bag.setdefault(bag2, {})[combination] = route
        # A bag both mirrors complete: with only one of them keyed there is
        # nothing to choose between and the test would pass vacuously.
        cls.bag2, cls.pair = next(
            (bag, routes) for bag, routes in by_bag.items() if len(routes) == 2
        )

    def _start(self, name):
        return completion_start_board(self.residues[name], self.bag2, held="I")

    def _commit(self, library, board):
        state = _CommitmentState()
        emitted, gap = _commit_library_route(
            board, state, _cheap_pc(), library, require_all_clear=True
        )
        return emitted, gap, state

    def test_both_mirrors_are_keyed_at_the_same_observation(self) -> None:
        # The premise. If the keys had separated on their own there would be
        # no ambiguity for the mask to resolve.
        self.assertEqual(
            _route_observation(self._start("standard")),
            _route_observation(self._start("mirrored")),
        )
        self.assertNotEqual(
            route_board_mask(self._start("standard")),
            route_board_mask(self._start("mirrored")),
        )

    def test_the_lookup_returns_one_route_per_board_not_two(self) -> None:
        library = PcTransitionLibrary(tuple(self.pair.values()))
        for name in ("standard", "mirrored"):
            with self.subTest(residue=name):
                board = self._start(name)
                self.assertEqual(
                    len(library.routes_for_observation(_route_observation(board))), 2
                )
                self.assertEqual(
                    [_route_pattern_and_bag(r)[0] for r in library.routes_for_board(board)],
                    [name],
                )

    def test_the_right_mirror_commits_with_the_all_clear_check_neutralised(
        self,
    ) -> None:
        library = PcTransitionLibrary(tuple(self.pair.values()))
        for name in ("standard", "mirrored"):
            with self.subTest(residue=name):
                board = self._start(name)
                with mock.patch.object(
                    recovery_module, "route_reaches_empty", lambda *a, **k: True
                ):
                    emitted, gap, state = self._commit(library, board)
                self.assertIsNotNone(emitted)
                self.assertFalse(gap)
                self.assertEqual(_route_pattern_and_bag(state.route)[0], name)
                # And it is the right route in the sense that matters: it
                # actually empties the board, checked outside the stub.
                self.assertTrue(route_reaches_empty(board, state.route))

    def test_without_the_mask_the_wrong_mirror_commits(self) -> None:
        """The positive control -- the hazard, on demand.

        Same routes, same boards, masks stripped so selection falls back to
        the observation alone. With the all-clear proxy neutralised there is
        nothing left to choose on, and the library order decides: one of the
        two boards commits the other board's route, which then places a piece
        or two and bails.
        """
        stripped = PcTransitionLibrary(tuple(
            PcRoute(route.name, route.targets, route.start_observation)
            for route in self.pair.values()
        ))
        wrong = 0
        for name in ("standard", "mirrored"):
            board = self._start(name)
            with mock.patch.object(
                recovery_module, "route_reaches_empty", lambda *a, **k: True
            ):
                emitted, _gap, state = self._commit(stripped, board)
            if emitted is None:
                continue
            if _route_pattern_and_bag(state.route)[0] != name:
                wrong += 1
                self.assertFalse(route_reaches_empty(board, state.route))
        self.assertGreater(
            wrong, 0, "stripping the mask changed nothing -- is it load-bearing?"
        )

    def test_the_board_lookup_narrows_what_the_queue_lookup_cannot(self) -> None:
        """The replays the mask retires, counted rather than asserted.

        Every stage-2 lookup used to replay each candidate to an empty board to
        find out which one it was for. The mask decides it in the index, so the
        saving is exactly the ambiguity it removes: how many candidates the
        queue key returns that the board key does not.

        It does not remove all of it, and the residue is worth naming.
        ``_normalized_current_hold`` sorts the pair, so a route for
        ``(current=I, hold=Z)`` and one for ``(current=Z, hold=I)`` share a key
        — and they also share a *board*, so no board key could separate them.
        That ambiguity is about the queue, not the cells.
        """
        library = PcTransitionLibrary(self.completions)
        by_observation = 0
        by_board = 0
        narrowed = 0
        for route in _spread(self.completions, 40):
            observation = route.start_observation
            board = ttr.cli._board_from_blitz_rust_boundary(
                observation.current,
                observation.hold,
                "".join(observation.preview),
                observation.next_queue_bag_index,
                initial_mask=route.start_mask,
                mask_lines=PC_REGION_LINES,
            )
            queue_hits = library.routes_for_observation(observation)
            board_hits = library.routes_for_board(board)
            self.assertLessEqual(len(board_hits), len(queue_hits))
            # Never zero: a route is always keyed to its own board.
            self.assertGreaterEqual(len(board_hits), 1, route.name)
            by_observation += len(queue_hits)
            by_board += len(board_hits)
            narrowed += len(board_hits) < len(queue_hits)
        self.assertGreater(
            narrowed, 0, "no sampled residue was narrowed -- nothing retired"
        )
        self.assertLess(by_board, by_observation)

    def test_what_the_mask_leaves_ambiguous_is_the_current_hold_swap(self) -> None:
        """And the runtime settles it on the first target, not on a replay.

        A swapped candidate's targets carry ``used_hold`` flags for the other
        orientation, so its first target cannot resolve -- which is why
        skipping the all-clear replay for a mask-keyed route is safe. The cost
        of the residual ambiguity is one lock enumeration, not a whole board.
        """
        library = PcTransitionLibrary(self.completions)
        checked = 0
        for route in _spread(self.completions, 40):
            observation = route.start_observation
            board = ttr.cli._board_from_blitz_rust_boundary(
                observation.current,
                observation.hold,
                "".join(observation.preview),
                observation.next_queue_bag_index,
                initial_mask=route.start_mask,
                mask_lines=PC_REGION_LINES,
            )
            candidates = library.routes_for_board(board)
            resolvable = [
                candidate for candidate in candidates
                if resolve_target(board, candidate.targets[0]) is not None
            ]
            self.assertEqual(len(resolvable), 1, route.name)
            self.assertTrue(route_reaches_empty(board, resolvable[0]), route.name)
            if len(candidates) > 1:
                checked += 1
                for candidate in candidates:
                    start = candidate.start_observation
                    self.assertEqual(
                        {start.current, start.hold},
                        {observation.current, observation.hold},
                        candidate.name,
                    )
        self.assertGreater(
            checked, 0, "no sampled residue kept two candidates -- nothing tested"
        )

    def test_the_committed_libraries_all_carry_a_mask(self) -> None:
        for label, routes in (
            ("setup", load_pc_routes_json(SETUP_PATH)),
            ("completion", self.completions),
        ):
            missing = [r.name for r in routes if r.start_mask is None]
            self.assertEqual(missing[:3], [], f"{label}: {len(missing)} unmasked")

    def test_every_committed_setup_route_starts_from_the_empty_board(self) -> None:
        for route in _spread(load_pc_routes_json(SETUP_PATH), 40):
            self.assertEqual(route.start_mask, 0, route.name)


class IntermediateStageRouteTest(unittest.TestCase):
    """A stage-2 route no longer has to empty the board by itself.

    ``require_all_clear`` was doing two jobs: identifying the board, and --
    incidentally -- refusing anything that is not a whole completion. The
    second was never intended. It is what makes a three-stage chain
    unexpressible: a bridge, or a no-clear setup, is exactly the right route
    for its board and clears nothing on its own, so the proxy rejects it while
    the board key accepts it.

    The refusal survives for a route with no mask, which is the only case where
    the proxy is still the best identity check available.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.residue = residue_board(_STANDARD_BAG1)
        cls.mask = route_board_mask(cls.residue)
        completion = next(
            route for route in load_pc_routes_json(COMPLETION_PATH)
            if _route_pattern_and_bag(route)[0] == "standard"
        )
        cls.bag2 = _route_pattern_and_bag(completion)[1]
        cls.board = completion_start_board(cls.residue, cls.bag2, held="I")
        # The first two targets of a real completion: replayable on this board,
        # and nowhere near emptying it.
        cls.partial = completion.targets[:2]

    def _library(self, mask):
        return PcTransitionLibrary((
            PcRoute("chain-setup", self.partial, _route_observation(self.board), mask),
        ))

    def test_the_partial_route_replays_but_does_not_empty_the_board(self) -> None:
        # The premise: it is executable, so a refusal can only be about the
        # all-clear rule and not about the route being broken.
        landed = replay_route(self.board, PcRoute("p", self.partial))
        self.assertIsNotNone(landed)
        self.assertFalse(board_is_empty(landed))

    def test_a_mask_keyed_partial_route_commits_at_stage_two(self) -> None:
        state = _CommitmentState()
        emitted, gap = _commit_library_route(
            self.board, state, _cheap_pc(), self._library(self.mask),
            require_all_clear=True,
        )
        self.assertIsNotNone(emitted)
        self.assertFalse(gap)
        self.assertEqual(state.route.name, "chain-setup")
        self.assertEqual(state.funnel.route_commit, 1)
        self.assertEqual(state.funnel.route_miss_unresolvable, 0)

    def test_the_same_route_without_a_mask_is_still_refused(self) -> None:
        state = _CommitmentState()
        emitted, gap = _commit_library_route(
            self.board, state, _cheap_pc(), self._library(None),
            require_all_clear=True,
        )
        self.assertIsNone(emitted)
        self.assertFalse(gap)
        self.assertEqual(state.funnel.route_miss_unresolvable, 1)

    def test_a_mask_that_does_not_match_is_a_coverage_gap_not_a_commit(self) -> None:
        state = _CommitmentState()
        emitted, gap = _commit_library_route(
            self.board, state, _cheap_pc(), self._library(self.mask ^ 1),
            require_all_clear=True,
        )
        self.assertIsNone(emitted)
        self.assertTrue(gap)
        self.assertEqual(state.funnel.route_miss_unresolvable, 0)


class PreviewPrefixIndexTest(unittest.TestCase):
    """A route may declare how much of the preview it reads.

    ``transition_key`` keys on all five slots because that is what the board
    shows. A route that consumes fewer pieces is then keyed to one arbitrary
    completion of the slots it never reads, and covering the rest costs a copy
    per completion -- 210 of them for a three-placement route at bag phase 5.
    Declaring the depth indexes it under the prefix instead.
    """

    OBSERVATION = PcRouteObservation("I", "O", ("J", "L", "S", "T", "Z"), 5)

    def _route(self, name, preview, depth=None):
        return PcRoute(
            name,
            (_MASK_TARGET,),
            PcRouteObservation("I", "O", preview, 5),
            None,
            depth,
        )

    def test_a_prefix_route_matches_any_completion_of_the_slots_it_skips(self) -> None:
        library = PcTransitionLibrary(
            (self._route("bridge", ("J", "L", "S", "T", "Z"), 2),)
        )
        for tail in (("O", "O", "O"), ("Z", "T", "S"), ("I", "I", "I")):
            with self.subTest(tail=tail):
                observation = PcRouteObservation("I", "O", ("J", "L", *tail), 5)
                self.assertEqual(
                    [r.name for r in library.routes_for_observation(observation)],
                    ["bridge"],
                )

    def test_it_does_not_match_a_different_prefix(self) -> None:
        library = PcTransitionLibrary(
            (self._route("bridge", ("J", "L", "S", "T", "Z"), 2),)
        )
        observation = PcRouteObservation("I", "O", ("J", "S", "S", "T", "Z"), 5)
        self.assertEqual(library.routes_for_observation(observation), ())

    def test_it_does_not_match_a_different_bag_phase(self) -> None:
        library = PcTransitionLibrary(
            (self._route("bridge", ("J", "L", "S", "T", "Z"), 2),)
        )
        observation = PcRouteObservation("I", "O", ("J", "L", "S", "T", "Z"), 1)
        self.assertEqual(library.routes_for_observation(observation), ())

    def test_an_exact_route_outranks_a_prefix_route(self) -> None:
        # The commit order is the lookup order, so this is what stops a
        # three-placement bridge displacing a whole route keyed to the same
        # board.
        library = PcTransitionLibrary((
            self._route("bridge", ("J", "L", "S", "T", "Z"), 2),
            self._route("exact", ("J", "L", "S", "T", "Z")),
        ))
        self.assertEqual(
            [r.name for r in library.routes_for_observation(self.OBSERVATION)],
            ["exact", "bridge"],
        )

    def test_a_prefix_route_is_not_also_in_the_exact_index(self) -> None:
        # Indexed under the prefix INSTEAD of the exact key: an exact entry
        # would match one board in 210 and mean nothing.
        library = PcTransitionLibrary(
            (self._route("bridge", ("J", "L", "S", "T", "Z"), 2),)
        )
        self.assertEqual(library._indexed, {})
        self.assertEqual(len(library._prefix_indexed), 1)

    def test_the_depth_round_trips_and_is_omitted_when_absent(self) -> None:
        with_depth = self._route("bridge", ("J", "L", "S", "T", "Z"), 2)
        self.assertEqual(pc_route_to_data(with_depth)["preview_depth"], 2)
        self.assertEqual(pc_route_from_data(pc_route_to_data(with_depth)), with_depth)
        without = self._route("plain", ("J", "L", "S", "T", "Z"))
        self.assertNotIn("preview_depth", pc_route_to_data(without))
        self.assertIsNone(pc_route_from_data(pc_route_to_data(without)).preview_depth)

    def test_the_committed_libraries_declare_no_depth(self) -> None:
        # So the opener's selection is untouched by this index existing: with
        # no prefix routes the lookup skips the whole branch.
        for path in (SETUP_PATH, COMPLETION_PATH):
            library = PcTransitionLibrary(load_pc_routes_json(path))
            self.assertEqual(library._prefix_depths, ())
            self.assertEqual(library._prefix_indexed, {})


class PreferredLandingHoldTest(unittest.TestCase):
    """Which piece the completion leaves behind is chosen, not incidental.

    Four of five available pieces are placed and the fifth is the board's hold
    when the opener lands. The second PC converts 39% against 15% on whether
    that piece -- with the tail of bag 2 -- includes a ``T``, and until this
    existed it was whatever the solver returned first.

    The load-bearing property is that choosing cannot cost coverage: the
    preference only reorders plans that already clear.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.residue = residue_board(_STANDARD_BAG1)
        cls.mask = route_board_mask(cls.residue)

    def _targets(self, bag2, prefer):
        start = completion_start_board(self.residue, bag2, held="I")
        return build_opener_routes._completion_targets(
            start, self.mask, bag2[:4], "I", prefer
        )

    def test_the_leftover_is_the_piece_the_locks_do_not_place(self) -> None:
        locks = [PcTarget(piece, 0, 39, 0, 0) for piece in "IJLO"]
        self.assertEqual(
            build_opener_routes.completion_leftover("I", "JLOS", locks), "S"
        )

    def test_a_repeated_letter_is_counted_as_a_multiset(self) -> None:
        # The withheld letter also appears in bag 2, so "the piece not placed"
        # is a multiset difference and not a set difference.
        locks = [PcTarget(piece, 0, 39, 0, 0) for piece in "IJLO"]
        self.assertEqual(
            build_opener_routes.completion_leftover("I", "IJLO", locks), "I"
        )

    def test_preferring_does_not_change_which_prefixes_solve(self) -> None:
        """The condition the whole change rests on: coverage is identical.

        A preference that could turn a solved prefix into an unsolved one would
        move ``opener_pc_rate``, which is the anchor every measurement on this
        branch is compared against.
        """
        for bag2 in _spread(
            [route.name.rsplit("-", 1)[-1] for route in load_pc_routes_json(
                COMPLETION_PATH
            ) if _route_pattern_and_bag(route)[0] == "standard"],
            6,
        ):
            with self.subTest(bag2=bag2):
                plain, plain_bridged = self._targets(bag2, None)
                preferred, preferred_bridged = self._targets(bag2, "T")
                self.assertEqual(plain is None, preferred is None)
                self.assertEqual(plain_bridged, preferred_bridged)

    def test_a_preferred_plan_is_taken_when_one_exists(self) -> None:
        """And when none does, the first plan is returned unchanged."""
        checked = collections.Counter()
        for bag2 in _spread(
            [route.name.rsplit("-", 1)[-1] for route in load_pc_routes_json(
                COMPLETION_PATH
            ) if _route_pattern_and_bag(route)[0] == "standard"],
            10,
        ):
            plain, _ = self._targets(bag2, None)
            preferred, _ = self._targets(bag2, "T")
            if plain is None:
                continue
            left_plain = build_opener_routes.completion_leftover(
                "I", bag2[:4], plain
            )
            left_preferred = build_opener_routes.completion_leftover(
                "I", bag2[:4], preferred
            )
            if left_preferred == "T":
                checked["preferred"] += 1
            else:
                # No plan left a T, so nothing may have changed.
                checked["fell back"] += 1
                self.assertEqual(plain, preferred, bag2)
                self.assertEqual(left_plain, left_preferred)
        self.assertTrue(checked, "no prefix solved -- nothing tested")

    def test_the_default_is_the_piece_the_chain_needs(self) -> None:
        self.assertEqual(build_opener_routes._PREFERRED_LANDING_HOLD, "T")


class WithholdablePiecesTest(unittest.TestCase):
    """Which pieces a combination CAN withhold was never a design choice.

    A setup route never clears a line, so its six placements are six real
    tetrominoes tiling the residue's 24 cells. The residue is checkerboard
    unbalanced by two, and a tetromino covers two of each colour except the
    ``T``, which covers three and one -- so the six must contain an ODD number
    of ``T``s. One bag supplies one, so **the ``T`` is always placed and can
    never be the withheld piece.**

    That is why no ``T`` combination exists, and why the second PC starts with
    a ``T`` in hold on 3 of 240 landings. It is a property of the shape, not a
    gap in the generator, and it can only be changed by changing the shape.
    """

    def _imbalance(self, pattern) -> int:
        cells = pattern_cells(pattern)
        black = sum(1 for row, col in cells if (row + col) % 2 == 0)
        return black - (len(cells) - black)

    def test_the_residue_is_checkerboard_unbalanced(self) -> None:
        for name in ("standard", "mirrored"):
            with self.subTest(pattern=name):
                self.assertEqual(abs(self._imbalance(combination_pattern(name))), 2)

    def test_no_combination_can_withhold_the_t(self) -> None:
        for name in ("standard", "mirrored"):
            with self.subTest(pattern=name):
                self.assertEqual(
                    _combination_tilings(combination_pattern(name), "T"), ()
                )

    def test_the_combination_list_is_exactly_what_the_shape_can_spare(self) -> None:
        """Not a subset of it, and not a preference over it -- all of it.

        If this ever fails because a piece became withholdable, the combination
        list is leaving coverage on the table; if it fails the other way, a
        combination is being generated that cannot exist.
        """
        for name in ("standard", "mirrored"):
            with self.subTest(pattern=name):
                pattern = combination_pattern(name)
                spare = {
                    piece for piece in "IJLOSTZ"
                    if _combination_tilings(pattern, piece)
                }
                built = {
                    held for combination, held in _COMBINATIONS
                    if combination_pattern(combination) == pattern
                }
                self.assertEqual(built, spare)

    def test_the_t_is_withheld_only_by_a_balanced_shape(self) -> None:
        """The dual, and the reason the block was swept at all.

        A `T` is withheld by exactly the combinations whose residue is
        checkerboard BALANCED, and by no combination whose residue is not. It
        was never that the `T` is a poor piece to hold -- stage 2 holding one
        converts at 88.57%, the best on this branch -- it was that an
        unbalanced residue cannot spare it.
        """
        for name, held in _COMBINATIONS:
            with self.subTest(combination=name):
                balanced = self._imbalance(combination_pattern(name)) == 0
                self.assertEqual(held == "T", balanced)

    def test_a_balanced_residue_can_spare_only_the_t(self) -> None:
        # And the other half of the dual: drop a non-T piece from a balanced
        # region and the remaining six contain exactly one T, which is odd,
        # which it refuses.
        for name, held in _COMBINATIONS:
            if self._imbalance(combination_pattern(name)):
                continue
            with self.subTest(combination=name):
                pattern = combination_pattern(name)
                spare = {
                    piece for piece in "IJLOSTZ"
                    if _combination_tilings(pattern, piece)
                }
                self.assertEqual(spare, {"T"})
