"""The 4 + 6 per-leftover chain generator.

Gates on the reasoning rather than on a swept artefact: the sweep is tens of
hours and a test that took tens of hours would not be run. What is pinned here
is the structure -- where each stage commits and what it can see -- because
that is what makes the library able to capture the ceiling at all.
"""

from __future__ import annotations

import unittest
from collections import Counter

from build_chain_routes import build_stage_route, multiset_tilings
from build_leftover_routes import (
    _BAG3_HEAD_SLOT,
    _BOUNDARY_PHASE,
    _LANDING_PHASE,
    _STAGE_A_LOCKS,
    _STAGE_A_PREVIEW_DEPTH,
    _STAGE_B_LOCKS,
    mask_cells,
)
from build_chain_routes import _stage_board
from ttr.agent.blitz.patterns import PcRoute, _route_observation, route_board_mask
from ttr.agent.blitz.route_exec import replay_route

# The best converter the screen found: 16 cells, no overhang, and 50/50 bag-3
# orderings solved at the cheap budget.
SHAPE = 1083389575680
# Keys this shape builds for under the piece-multiset and final-swap
# constraints, found by sweeping rather than guessed.
BUILDS = (("I", "ILT"), ("I", "JOT"), ("I", "LIT"), ("I", "LOT"))
# Keys an UNCONSTRAINED walk builds for and a constrained one does not -- the
# ones where the walk was reaching past the four leftovers.
LOOSE_ONLY = (("I", "JLT"), ("I", "JTL"), ("I", "LJT"))


class LeftoverStructureTest(unittest.TestCase):
    """Four placements past the landing, all of bag 3 is in view.

    This is the fact the whole design rests on, and the reason the published
    tables can key on the leftover multiset. It is arithmetic about the queue,
    so it is checked on a board rather than argued.
    """

    def test_the_boundary_is_bag_phase_two(self) -> None:
        board = _stage_board("I", "J", "LO", _LANDING_PHASE, 0)
        self.assertEqual(
            (_LANDING_PHASE + _STAGE_A_LOCKS) % 7, _BOUNDARY_PHASE
        )
        self.assertEqual(
            _route_observation(board).next_queue_bag_index, _LANDING_PHASE
        )

    def test_the_ten_placements_are_four_lines(self) -> None:
        self.assertEqual(_STAGE_A_LOCKS + _STAGE_B_LOCKS, 10)
        self.assertEqual(bin(SHAPE).count("1"), 4 * _STAGE_A_LOCKS)

    def test_stage_b_sees_every_piece_of_bag_three(self) -> None:
        """Hold plus current plus a five-deep preview is seven pieces.

        Stage B places six of them, so nothing it needs is hidden -- which is
        why it can be keyed on the whole bag-3 ordering and solved offline.
        """
        board = _stage_board("I", "J", "LO", _LANDING_PHASE, 0)
        observation = _route_observation(board)
        visible = 1 + 1 + len(observation.preview)
        self.assertEqual(visible, 7)
        self.assertGreaterEqual(visible - 1, _STAGE_B_LOCKS)


class StageAConstraintTest(unittest.TestCase):
    """Stage A may place only the four leftovers, and that has two teeth."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cells = mask_cells(SHAPE)
        cls.tilings = multiset_tilings(cls.cells, _STAGE_A_LOCKS)

    def _build(self, hold, tail, **kwargs):
        board = _stage_board(tail[0], hold, tail[1:], _LANDING_PHASE, 0)
        built = build_stage_route(
            board, self.cells, self.tilings, filled=frozenset(),
            name="probe", locks=_STAGE_A_LOCKS,
            preview_depth=_STAGE_A_PREVIEW_DEPTH, **kwargs,
        )
        return board, built

    def test_the_shape_admits_a_four_piece_tiling(self) -> None:
        self.assertTrue(self.tilings)
        for tiling in self.tilings[:3]:
            cells = [cell for _piece, shape in tiling for cell in shape]
            self.assertEqual(len(cells), 16)
            self.assertEqual(frozenset(cells), self.cells)

    def test_an_unconstrained_walk_reaches_past_the_leftovers(self) -> None:
        """Why the constraint exists, reproduced rather than asserted.

        The queue advances on every placement, so by the fourth the current
        piece is already bag3[0]. Left alone the walk will place it, and the
        route then depends on a preview slot its declared depth says it never
        reads.
        """
        for hold, tail in LOOSE_ONLY:
            with self.subTest(key=hold + tail):
                board, built = self._build(hold, tail)
                self.assertIsNotNone(built, "fixture no longer builds at all")
                landed = replay_route(board, built[0])
                self.assertIsNotNone(landed)
                # It reached the shape, and it did so by spending bag3[0].
                self.assertEqual(route_board_mask(landed), SHAPE)
                self.assertNotEqual(
                    landed.hold,
                    _route_observation(board).preview[_BAG3_HEAD_SLOT],
                )
                # And the constrained walk refuses it, which is the point.
                _b, strict = self._build(
                    hold, tail,
                    pieces=Counter(hold + tail), final_uses_hold=True,
                )
                self.assertIsNone(strict)

    def test_the_constraint_leaves_bag3_zero_in_the_buffer(self) -> None:
        checked = 0
        for hold, tail in BUILDS:
            board, built = self._build(
                hold, tail,
                pieces=Counter(hold + tail), final_uses_hold=True,
            )
            self.assertIsNotNone(built, hold + tail)
            route, _left = built
            landed = replay_route(board, route)
            self.assertIsNotNone(landed)
            observation = _route_observation(board)
            self.assertEqual(
                landed.hold, observation.preview[_BAG3_HEAD_SLOT]
            )
            self.assertEqual(
                _route_observation(landed).next_queue_bag_index,
                _BOUNDARY_PHASE,
            )
            self.assertEqual(route_board_mask(landed), SHAPE)
            self.assertTrue(route.targets[-1].used_hold)
            checked += 1
        self.assertGreater(checked, 0, "no route built -- nothing tested")

    def test_the_route_replays_whatever_the_unread_slots_hold(self) -> None:
        hold, tail = BUILDS[0]
        board, built = self._build(
            hold, tail, pieces=Counter(hold + tail), final_uses_hold=True,
        )
        self.assertIsNotNone(built)
        route, _left = built
        for filler in ("IJLOSTZ", "ZTSOLJI", "OOOOOOO"):
            with self.subTest(filler=filler):
                probe = _stage_board(
                    tail[0], hold, tail[1:] + filler, _LANDING_PHASE, 0
                )
                landed = replay_route(probe, route)
                self.assertIsNotNone(landed)
                self.assertEqual(route_board_mask(landed), SHAPE)


class UsedHoldIsNotPortableTest(unittest.TestCase):
    """A ``used_hold`` target cannot resolve when the buffer matches the current piece.

    Swapping a piece for one of the same letter produces an identical
    placement, so ``cached_legal_locks`` deduplicates it and returns **no**
    lock with ``used_hold`` set. A route that ends on a swap therefore replays
    on the board it was built for and not on one whose unread preview slot
    happens to collide -- which is why the stage-A sweep validates its declared
    preview depth against real boards and drops the routes that fail, rather
    than trusting the structural argument alone.
    """

    def _locks(self, current: str, hold: str):
        from ttr.agent.input_planner import cached_legal_locks
        from ttr.cli import _board_from_blitz_rust_boundary

        board = _board_from_blitz_rust_boundary(
            current, hold, "TSOLJI", _LANDING_PHASE,
            initial_mask=0, mask_lines=4,
        )
        return cached_legal_locks(board, allow_hold=True, include_soft_drop=True)

    def test_matching_letters_yield_no_hold_locks(self) -> None:
        locks = self._locks("Z", "Z")
        self.assertTrue(locks)
        self.assertEqual([lock for lock in locks if lock.used_hold], [])

    def test_different_letters_do(self) -> None:
        locks = self._locks("Z", "J")
        self.assertTrue(any(lock.used_hold for lock in locks))

    def test_so_a_swap_target_is_unresolvable_there(self) -> None:
        from ttr.agent.blitz.patterns import PcTarget
        from ttr.agent.blitz.route_exec import resolve_target
        from ttr.cli import _board_from_blitz_rust_boundary

        sample = next(lock for lock in self._locks("Z", "J") if lock.used_hold)
        target = PcTarget(
            sample.piece, sample.final_rot, sample.final_row, sample.final_col,
            sample.lines_cleared,
            sample.board.lock_metadata[-1].spin_kind, used_hold=True,
        )
        same = _board_from_blitz_rust_boundary(
            "Z", "Z", "TSOLJI", _LANDING_PHASE, initial_mask=0, mask_lines=4
        )
        self.assertIsNone(resolve_target(same, target))


class DeclaredDepthMissesOneBagHeadTest(unittest.TestCase):
    """A validated stage-A route still fails for exactly one ``bag3[0]``.

    Stage A ends on a swap, and the piece it swaps OUT is the letter sitting in
    the buffer at that moment. When ``bag3[0]`` happens to carry that same
    letter the swap produces an identical placement, ``cached_legal_locks``
    deduplicates it, and the ``used_hold`` target cannot resolve. Every route
    holds some letter at its closing swap, so every route has such a letter --
    the depth-2 key it is filed under covers seven equally likely values of
    ``bag3[0]`` and the route answers six of them.

    ``_validate_stage_a`` probes two bag heads, ``IJLOSTZ`` and ``ZTSOLJI``, so
    it catches only the routes that close holding an ``I`` or a ``Z`` and emits
    the rest. That is not a bug in the validator so much as the wrong depth:
    the honest declaration for a stage that reads ``bag3[0]`` through a swap is
    3, and at depth 2 the sweep's coverage figure has to be multiplied by 6/7.

    Pinned because the correction is worth fourteen percent of the whole chain
    and because it is invisible from any single board.
    """

    def _broken_heads(self, hold, tail, depth, head=""):
        """Bag heads a route built at ``depth`` cannot replay against."""
        cells = mask_cells(SHAPE)
        tilings = multiset_tilings(cells, _STAGE_A_LOCKS)
        board = _stage_board(
            tail[0], hold, tail[1:] + head, _LANDING_PHASE, 0
        )
        built = build_stage_route(
            board, cells, tilings, filled=frozenset(), name="probe",
            locks=_STAGE_A_LOCKS, preview_depth=depth,
            pieces=Counter(hold + tail), final_uses_hold=True,
        )
        self.assertIsNotNone(built, "fixture no longer builds")
        route = built[0]
        broken = []
        for probe_head in "IJLOSTZ":
            probe = _stage_board(
                tail[0], hold, tail[1:] + probe_head + "IJLOSTZ",
                _LANDING_PHASE, 0,
            )
            landed = replay_route(probe, route)
            if landed is None or route_board_mask(landed) != SHAPE:
                broken.append(probe_head)
        return route, broken

    def test_at_depth_two_exactly_one_bag_head_breaks(self) -> None:
        for hold, tail in BUILDS:
            with self.subTest(key=hold + tail):
                route, broken = self._broken_heads(hold, tail, 2)
                # One, never none. A depth-2 key covers seven bag heads and the
                # route answers six, so the library serves it to a board it
                # cannot finish on.
                self.assertEqual(len(broken), 1, f"{hold}{tail}: {broken}")
                # And it is the letter the closing swap puts down, which makes
                # the loss predictable rather than incidental.
                self.assertEqual(broken[0], route.targets[-1].piece)
                self.assertTrue(route.targets[-1].used_hold)

    def test_the_two_probe_heads_do_not_catch_it(self) -> None:
        """Why it was invisible: the validator probes two of the seven."""
        from build_leftover_routes import _validate_stage_a

        cells = mask_cells(SHAPE)
        tilings = multiset_tilings(cells, _STAGE_A_LOCKS)
        survived = 0
        for hold, tail in BUILDS:
            board = _stage_board(tail[0], hold, tail[1:], _LANDING_PHASE, 0)
            built = build_stage_route(
                board, cells, tilings, filled=frozenset(), name="probe",
                locks=_STAGE_A_LOCKS, preview_depth=2,
                pieces=Counter(hold + tail), final_uses_hold=True,
            )
            route = built[0]
            broken = self._broken_heads(hold, tail, 2)[1]
            if set(broken) & {"I", "Z"}:
                continue  # the two heads the validator does probe
            survived += 1
            try:
                _validate_stage_a(route, board, SHAPE)
            except Exception as exc:  # noqa: BLE001
                self.fail(f"{hold}{tail} rejected for the wrong reason: {exc}")
        self.assertTrue(
            survived, "no fixture route closes on a head the validator misses"
        )

    def test_at_depth_three_none_do(self) -> None:
        """The fix, and it needed no change to the walk.

        The DFS enumerates locks on the board it is given, so on a board whose
        bag3[0] collides with the piece it would have swapped out it simply
        closes on a different leftover instead.
        """
        for hold, tail in BUILDS:
            for head in "IJLOSTZ":
                with self.subTest(key=hold + tail + head):
                    route, broken = self._broken_heads(hold, tail, 3, head)
                    self.assertNotIn(head, broken)
                    self.assertEqual(
                        _STAGE_A_PREVIEW_DEPTH, 3,
                        "the sweep must file these at the depth they honour",
                    )


class ChainWiringTest(unittest.TestCase):
    """The chain is opt-in, and it cannot reach a lookup the opener answers.

    Two claims, and the second is the one the anchor rests on. With both chain
    libraries ``None`` the policy is the policy it was; and when they are set,
    the bag phase in the observation key keeps the four libraries in disjoint
    parts of the key space, so consulting the chain cannot change which opener
    route is committed or whether one is.
    """

    def test_the_config_defaults_to_no_chain(self) -> None:
        from ttr.agent.blitz.recovery import RecoveryConfig

        config = RecoveryConfig()
        self.assertIsNone(config.chain_stage_a_library)
        self.assertIsNone(config.chain_stage_b_library)

    def test_a_library_keyed_to_another_phase_answers_nothing(self) -> None:
        """The mechanism the partition relies on, on synthetic routes.

        Cheap on purpose: the real libraries are 38 MB and the property is
        about ``routes_for_board``, not about their contents. The committed
        phases are checked against the artefacts in
        ``scratch/probe_wired_chain.py``.
        """
        from ttr.agent.blitz.patterns import PcRoute, PcTransitionLibrary
        from build_chain_routes import _stage_board

        # Two empty boards that differ only in bag phase -- the opener's first
        # board and the one the chain lands on.
        opener_board = _stage_board("I", "J", "LOSTZ", 1, 0)
        chain_board = _stage_board("I", "J", "LOSTZ", 5, 0)
        chain_route = PcRoute(
            name="chain-a",
            targets=(),
            start_observation=_route_observation(chain_board),
            start_mask=0,
        )
        library = PcTransitionLibrary((chain_route,))
        # It answers the board it was keyed to...
        self.assertEqual(len(library.routes_for_board(chain_board)), 1)
        # ...and says nothing about the opener's, which is the whole guarantee.
        self.assertEqual(library.routes_for_board(opener_board), ())

    def test_the_committed_stage_a_library_is_phase_five_throughout(self) -> None:
        """And the opener's setup library is phase one throughout.

        The disjointness above is only worth anything if the artefacts really
        sit either side of it, so that is read off the committed files rather
        than assumed. Stage A is 4 MB; stage B's 34 MB are left to the probe.
        """
        import pathlib

        from ttr.agent.blitz.opener_routes import (
            LEFTOVER_STAGE_A_ROUTE_PATH,
            OPENER_SETUP_ROUTE_PATH,
        )
        from ttr.agent.blitz.patterns import load_pc_routes_json

        for path, expected in (
            (LEFTOVER_STAGE_A_ROUTE_PATH, 5),
            (OPENER_SETUP_ROUTE_PATH, 1),
        ):
            if not pathlib.Path(path).exists():
                self.skipTest(f"{path} not built")
            phases = {
                route.start_observation.next_queue_bag_index
                for route in load_pc_routes_json(path)
            }
            with self.subTest(path=str(path)):
                self.assertEqual(phases, {expected})
