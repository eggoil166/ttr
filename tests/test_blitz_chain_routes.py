"""The chain libraries: a second perfect clear from the bag-phase-5 landing.

These are gates on the generator's reasoning rather than on its output. The
committed artefact is checked by ``ChainLibraryTest`` at the end; everything
before it builds a route or two in process, because the whole sweep is hours
and a test that took hours would not be run.
"""

from __future__ import annotations

import unittest

from build_chain_routes import (
    _COMPLETION_HOLDS,
    _COMPLETION_PREVIEW_DEPTH,
    _LANDING_PHASE,
    _STAGE_LOCKS,
    _STAGE_PREVIEW_DEPTH,
    _stage_board,
    boundary_phases,
    bridge_family,
    build_stage_route,
    cells_to_mask,
    multiset_tilings,
    parts,
    region_cells,
    setup_family,
    value_order_bridges,
)
from ttr.agent.blitz.patterns import (
    MIRRORED_PCO_HOLD_I,
    STANDARD_PCO_HOLD_I,
    PcRoute,
    PcTransitionLibrary,
    _route_observation,
    route_board_mask,
)
from ttr.agent.blitz.route_exec import replay_route

_RESIDUE = region_cells(STANDARD_PCO_HOLD_I)
_BOUNDARY_ONE_PHASE, _BOUNDARY_TWO_PHASE = boundary_phases(_LANDING_PHASE)


class ResidueSplitTest(unittest.TestCase):
    """The residue is two disconnected parts, which is why 3 + 3 works."""

    def test_it_splits_into_two_twelve_cell_components(self) -> None:
        halves = parts(_RESIDUE)
        self.assertEqual(sorted(len(half) for half in halves), [12, 12])

    def test_no_tetromino_can_span_the_gap(self) -> None:
        # Three empty columns between the staircase and the rectangle. This is
        # the structural fact the whole split rests on: if a piece could span
        # them, a three-lock stage could not be given one part to fill.
        left, right = sorted(parts(_RESIDUE), key=lambda half: min(c for _r, c in half))
        self.assertGreaterEqual(
            min(col for _row, col in right) - max(col for _row, col in left), 4
        )

    def test_the_part_tilings_multiply_out_to_the_whole(self) -> None:
        # 9 x 23 = 207. The arithmetic checking itself: if the parts were not
        # independent the product would not be the total.
        halves = parts(_RESIDUE)
        counts = [len(multiset_tilings(half, _STAGE_LOCKS)) for half in halves]
        self.assertEqual(
            counts[0] * counts[1], len(multiset_tilings(_RESIDUE, 2 * _STAGE_LOCKS))
        )

    def test_the_mirrored_residue_splits_the_same_way(self) -> None:
        self.assertEqual(
            sorted(len(half) for half in parts(region_cells(MIRRORED_PCO_HOLD_I))),
            [12, 12],
        )


class MultisetTilingTest(unittest.TestCase):
    """A letter may be used twice, which the opener's tiler cannot express."""

    def test_a_repeated_letter_is_found(self) -> None:
        halves = parts(_RESIDUE)
        multisets = {
            "".join(sorted(piece for piece, _cells in tiling))
            for half in halves
            for tiling in multiset_tilings(half, _STAGE_LOCKS)
        }
        repeated = {m for m in multisets if len(set(m)) < len(m)}
        self.assertTrue(repeated, "no multiset repeats a letter -- tiler is one-of-each?")

    def test_the_opener_tiler_cannot_express_those(self) -> None:
        """Why this module has its own tiler, on a tiling both can be asked for.

        The 4x3 rectangle is three vertical ``I``s, one per column.
        ``enumerate_tilings`` returns a ``Pattern`` -- a dict keyed by piece --
        so the second and third overwrite the first and it finds nothing. Named
        rather than searched for, so this fails if the shape stops admitting it
        instead of passing vacuously.
        """
        from build_opener_routes import enumerate_tilings

        rectangle = max(parts(_RESIDUE), key=lambda half: min(c for _r, c in half))

        self.assertEqual(enumerate_tilings(rectangle, "III"), ())
        found = [
            tiling for tiling in multiset_tilings(rectangle, _STAGE_LOCKS)
            if "".join(sorted(piece for piece, _cells in tiling)) == "III"
        ]
        self.assertEqual(len(found), 1)
        self.assertEqual(
            sorted(sorted(cells) for _piece, cells in found[0]),
            [[(0, 7), (1, 7), (2, 7), (3, 7)],
             [(0, 8), (1, 8), (2, 8), (3, 8)],
             [(0, 9), (1, 9), (2, 9), (3, 9)]],
        )

    def test_every_tile_is_disjoint_and_covers_the_part(self) -> None:
        for half in parts(_RESIDUE):
            for tiling in multiset_tilings(half, _STAGE_LOCKS)[:5]:
                cells = [cell for _piece, shape in tiling for cell in shape]
                self.assertEqual(len(cells), 12)
                self.assertEqual(frozenset(cells), half)

    def test_a_region_of_the_wrong_size_admits_nothing(self) -> None:
        self.assertEqual(multiset_tilings(_RESIDUE, _STAGE_LOCKS), ())


class ChainStageRouteTest(unittest.TestCase):
    """One bridge, built in process, and what it is allowed to claim."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.halves = parts(_RESIDUE)
        cls.rect = max(cls.halves, key=lambda half: min(c for _r, c in half))
        cls.stair = _RESIDUE - cls.rect
        cls.board = _stage_board("I", "J", "JL", _LANDING_PHASE, 0)
        built = build_stage_route(
            cls.board, cls.rect, multiset_tilings(cls.rect, _STAGE_LOCKS),
            filled=frozenset(), name="chain-bridge-standard-JIJL-"
                                     f"{cells_to_mask(cls.rect)}",
        )
        assert built is not None, "the fixture bridge stopped building"
        cls.route, cls.left = built

    def test_it_places_exactly_three_pieces_and_clears_nothing(self) -> None:
        self.assertEqual(len(self.route.targets), _STAGE_LOCKS)
        self.assertEqual([t.cleared for t in self.route.targets], [0, 0, 0])

    def test_it_leaves_the_half_and_nothing_else(self) -> None:
        landed = replay_route(self.board, self.route)
        self.assertIsNotNone(landed)
        self.assertEqual(route_board_mask(landed), cells_to_mask(self.rect))

    def test_it_is_keyed_on_the_empty_board_it_started_from(self) -> None:
        self.assertEqual(self.route.start_mask, 0)
        self.assertEqual(
            self.route.start_observation, _route_observation(self.board)
        )
        self.assertEqual(
            self.route.start_observation.next_queue_bag_index, _LANDING_PHASE
        )

    def test_the_piece_it_leaves_is_the_one_still_in_hold(self) -> None:
        landed = replay_route(self.board, self.route)
        self.assertEqual(landed.hold, self.left)

    def test_the_boundary_it_leaves_is_bag_phase_one(self) -> None:
        # Three placements from phase 5. This is the whole reason the bridge is
        # three long: it is what puts a complete fresh bag in view.
        landed = replay_route(self.board, self.route)
        self.assertEqual(
            _route_observation(landed).next_queue_bag_index, _BOUNDARY_ONE_PHASE
        )


class ChainPreviewDepthTest(unittest.TestCase):
    """The declared depth is structural, and checked against real boards.

    Three targets advance the queue three times, so a three-lock stage can only
    ever read the current piece and two preview slots -- whatever it does with
    hold, because a swap against a full buffer deals nothing. That is the
    argument the generator relies on when it declares ``preview_depth = 2`` and
    spot-checks rather than proves per route.
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.rect = max(parts(_RESIDUE), key=lambda half: min(c for _r, c in half))
        cls.board = _stage_board("I", "J", "JL", _LANDING_PHASE, 0)
        built = build_stage_route(
            cls.board, cls.rect, multiset_tilings(cls.rect, _STAGE_LOCKS),
            filled=frozenset(), name="probe",
        )
        assert built is not None
        cls.route = built[0]

    def test_a_three_lock_stage_consumes_three_queue_pieces(self) -> None:
        landed = replay_route(self.board, self.route)
        self.assertEqual(landed.pieces_dealt - self.board.pieces_dealt, _STAGE_LOCKS)

    def test_the_declared_depth_matches_the_locks(self) -> None:
        # current + (depth) preview slots = the pieces a stage can reach past
        # the buffer, and the buffer is the fourth. Read as: the constant is
        # not free to drift from the lock count.
        self.assertEqual(self.route.preview_depth, _STAGE_PREVIEW_DEPTH)
        self.assertEqual(_STAGE_LOCKS, _STAGE_PREVIEW_DEPTH + 1)

    def test_it_replays_whatever_the_unread_slots_hold(self) -> None:
        expected = replay_route(self.board, self.route)
        for tail in ("IJLOSTZ", "ZTSOLJI", "OOOOOOO", "TTTTTTT"):
            with self.subTest(tail=tail):
                probe = _stage_board("I", "J", "JL" + tail, _LANDING_PHASE, 0)
                landed = replay_route(probe, self.route)
                self.assertIsNotNone(landed)
                self.assertEqual(
                    route_board_mask(landed), route_board_mask(expected)
                )

    def test_the_library_returns_it_for_every_such_board(self) -> None:
        library = PcTransitionLibrary((self.route,))
        for tail in (("O", "O", "O"), ("Z", "T", "S")):
            observation = _route_observation(
                _stage_board("I", "J", "JL" + "".join(tail), _LANDING_PHASE, 0)
            )
            self.assertEqual(
                [r.name for r in library.routes_for_observation(observation)],
                ["probe"],
            )


class BridgeValueOrderTest(unittest.TestCase):
    """The bridge library is written best-downstream-conversion first.

    Every bridge under one key leaves a different half and a different piece in
    hold, and ``_commit_library_route`` commits the first that resolves. The
    choice is made at the bag-phase-5 empty board, before bag 3 is visible, so
    it cannot be made on the board -- it has to be made at generation time, and
    the only honest input is what the setup stage did with each option.
    """

    def _bridge(self, mask, left, key="JIJL"):
        return PcRoute(f"chain-bridge-standard-{key}-{mask}-{left}", ())

    def _setup(self, mask, left, head="IJL"):
        return PcRoute(f"chain-setup-standard-{mask}-{left}{head}", ())

    def test_the_families_are_read_back_out_of_the_names(self) -> None:
        self.assertEqual(bridge_family(self._bridge(7, "I")), (7, "I"))
        self.assertEqual(setup_family(self._setup(7, "I")), (7, "I"))

    def test_the_better_converting_family_is_written_first(self) -> None:
        bridges = [self._bridge(7, "Z"), self._bridge(9, "I")]
        setups = [self._setup(9, "I", head) for head in ("IJL", "IJO", "IJS")]
        setups += [self._setup(7, "Z", "IJL")]

        ordered, report = value_order_bridges(bridges, setups)

        self.assertEqual([bridge_family(r) for r in ordered], [(9, "I"), (7, "Z")])
        self.assertEqual(report, {"9:I": 3, "7:Z": 1})

    def test_reversing_the_measurement_reverses_the_order(self) -> None:
        # The positive control: the order follows the measurement rather than
        # the mask or the letter.
        bridges = [self._bridge(7, "Z"), self._bridge(9, "I")]
        setups = [self._setup(7, "Z", head) for head in ("IJL", "IJO", "IJS")]
        setups += [self._setup(9, "I", "IJL")]

        ordered, _report = value_order_bridges(bridges, setups)

        self.assertEqual([bridge_family(r) for r in ordered], [(7, "Z"), (9, "I")])

    def test_a_family_no_setup_converts_sorts_last(self) -> None:
        bridges = [self._bridge(7, "Z"), self._bridge(9, "I")]
        setups = [self._setup(9, "I", "IJL")]

        ordered, _report = value_order_bridges(bridges, setups)

        self.assertEqual([bridge_family(r) for r in ordered], [(9, "I"), (7, "Z")])


class ChainCompletionHoldsTest(unittest.TestCase):
    """The holds a chain setup may hand off to are the ones the artefact has."""

    def test_the_constant_matches_the_committed_completion_library(self) -> None:
        # Read from the artefact, not from the combination list: the two can
        # drift, and only the artefact decides what a setup can aim at.
        from ttr.agent.blitz.patterns import load_pc_routes_json
        from build_opener_routes import COMPLETION_PATH

        holds = {
            route.start_observation.hold
            for route in load_pc_routes_json(COMPLETION_PATH)
        }
        self.assertEqual(set(_COMPLETION_HOLDS), holds)

    def test_the_preference_order_is_descending_stage_two_value(self) -> None:
        # I 85.4%, chiral 68.7%, O 46.2%. Aiming a setup at the wrong one is
        # invisible in the funnel and costs conversion.
        self.assertEqual(_COMPLETION_HOLDS[0], "I")
        self.assertEqual(_COMPLETION_HOLDS[-1], "O")


class ChainLibraryTest(unittest.TestCase):
    """Gates on the committed chain artefacts, not on a freshly built route."""

    @classmethod
    def setUpClass(cls) -> None:
        from ttr.agent.blitz.opener_routes import (
            OPENER_CHAIN_BRIDGE_ROUTE_PATH,
            OPENER_CHAIN_FINISH_ROUTE_PATH,
        )
        from ttr.agent.blitz.patterns import load_pc_routes_json

        cls.bridges = load_pc_routes_json(OPENER_CHAIN_BRIDGE_ROUTE_PATH)
        finishes = load_pc_routes_json(OPENER_CHAIN_FINISH_ROUTE_PATH)
        cls.setups = [r for r in finishes if r.name.startswith("chain-setup-")]
        cls.completions = [
            r for r in finishes if r.name.startswith("chain-completion-")
        ]
        cls.residue_masks = {
            cells_to_mask(region_cells(pattern))
            for pattern in (STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I)
        }
        cls.half_masks = {
            cells_to_mask(half)
            for pattern in (STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I)
            for half in parts(region_cells(pattern))
        }

    def test_the_libraries_are_not_empty(self) -> None:
        self.assertTrue(self.bridges)
        self.assertTrue(self.setups)
        self.assertTrue(self.completions)

    def test_no_chain_route_is_defective(self) -> None:
        # The precondition on reading any funnel: _commit_library_route charges
        # route_miss_defective for a route that is unkeyed or has no targets,
        # and while that counter is nonzero every rate is unreliable.
        for label, routes in (
            ("bridge", self.bridges),
            ("setup", self.setups),
            ("completion", self.completions),
        ):
            for route in routes:
                if route.start_observation is None or not route.targets:
                    self.fail(f"{label} route {route.name!r} is defective")

    def test_every_chain_route_carries_a_board_key(self) -> None:
        for routes in (self.bridges, self.setups, self.completions):
            for route in routes:
                self.assertIsNotNone(route.start_mask, route.name)

    def test_the_stages_key_where_the_structure_says_they_should(self) -> None:
        for route in self.bridges:
            self.assertEqual(
                route.start_observation.next_queue_bag_index, _LANDING_PHASE
            )
            self.assertEqual(route.start_mask, 0, route.name)
            self.assertEqual(len(route.targets), _STAGE_LOCKS, route.name)
            self.assertEqual(route.preview_depth, _STAGE_PREVIEW_DEPTH)
        for route in self.setups:
            self.assertEqual(
                route.start_observation.next_queue_bag_index, _BOUNDARY_ONE_PHASE
            )
            self.assertIn(route.start_mask, self.half_masks, route.name)
            self.assertEqual(len(route.targets), _STAGE_LOCKS, route.name)
            self.assertEqual(route.preview_depth, _STAGE_PREVIEW_DEPTH)
        for route in self.completions:
            self.assertEqual(
                route.start_observation.next_queue_bag_index, _BOUNDARY_TWO_PHASE
            )
            self.assertIn(route.start_mask, self.residue_masks, route.name)
            self.assertEqual(len(route.targets), 4, route.name)
            self.assertEqual(route.preview_depth, _COMPLETION_PREVIEW_DEPTH)

    def test_the_ten_placements_are_four_lines(self) -> None:
        # 3 + 3 + 4 locks, forty cells, four rows. If any stage's lock count
        # drifted the arithmetic would stop closing and the chain would leave a
        # residue nothing finishes.
        self.assertEqual(_STAGE_LOCKS + _STAGE_LOCKS + 4, 10)

    def test_the_bridge_library_is_written_in_value_order(self) -> None:
        # The cheap guard: within one key, families appear in non-increasing
        # order of how many setups converted them. BridgeValueOrderTest pins
        # what that order is for; this pins that the artefact has it.
        converts = {}
        for route in self.setups:
            family = setup_family(route)
            converts[family] = converts.get(family, 0) + 1
        by_key = {}
        for route in self.bridges:
            key = route.name.split("-")[3]
            by_key.setdefault(key, []).append(converts.get(bridge_family(route), 0))
        contested = [values for values in by_key.values() if len(values) > 1]
        self.assertTrue(contested, "no key offers two bridges -- order is untested")
        for values in contested:
            self.assertEqual(values, sorted(values, reverse=True))


class ChainCompletesThroughTheRuntimeTest(unittest.TestCase):
    """The claim, end to end: a SECOND perfect clear, from libraries alone.

    Drives ``_default_pc_hook`` from a fresh board with the opener and chain
    libraries loaded and the live solver turned down to nothing, so every
    placement has to come out of a library. Twenty placements is two four-line
    PCs exactly, and the funnel has to show it: no bails, no defective routes.
    """

    @classmethod
    def setUpClass(cls) -> None:
        import itertools
        import random

        from ttr.agent.blitz.opener_routes import load_chained_route_libraries
        from ttr.agent.blitz.recovery import RecoveryConfig

        setup, completion = load_chained_route_libraries()
        cls.config = RecoveryConfig(
            pc_max_locks=1, pc_max_lines=1, pc_tail_limit=1,
            pc_candidate_limit=1, pc_max_states=1,
            opener_route_library=setup, completion_route_library=completion,
        )
        cls.orders = ["".join(p) for p in itertools.permutations("IJLOSTZ")]
        cls.rng = random.Random(20260829)

    def _drive(self, queue, limit=20):
        from ttr.agent.blitz.recovery import _CommitmentState, _default_pc_hook
        from ttr.board import Board

        board = Board(list(queue))
        state = _CommitmentState()
        clears = []
        for _ in range(limit):
            decision = _default_pc_hook(board, self.config, state)
            if decision is None:
                break
            board = decision.lock.board
            if board.lock_metadata and board.lock_metadata[-1].all_clear:
                clears.append(len(board.lock_history))
        return clears, state, board

    def test_some_bag_completes_two_perfect_clears(self) -> None:
        from ttr.agent.input_planner import clear_legal_locks_cache

        for _ in range(40):
            queue = "".join(self.rng.choice(self.orders) for _ in range(4))
            clears, state, _board = self._drive(queue)
            clear_legal_locks_cache()
            if len(clears) >= 2:
                # Ten placements each, which is what says the second one is a
                # four-line PC and not an incidental all-clear.
                self.assertEqual(clears[:2], [10, 20], queue)
                self.assertEqual(state.funnel.route_bail, 0, queue)
                self.assertEqual(state.funnel.route_miss_defective, 0, queue)
                return
        self.fail("no bag in forty completed a second PC")

    def test_the_second_clear_is_three_committed_routes(self) -> None:
        from ttr.agent.input_planner import clear_legal_locks_cache

        for _ in range(40):
            queue = "".join(self.rng.choice(self.orders) for _ in range(4))
            clears, state, _board = self._drive(queue)
            clear_legal_locks_cache()
            if len(clears) >= 2:
                # Opener setup + opener completion + bridge + chain setup +
                # chain completion. Five commits, ten pieces each half.
                self.assertEqual(state.funnel.route_commit, 5, queue)
                self.assertEqual(state.funnel.route_pieces, 20, queue)
                return
        self.fail("no bag in forty completed a second PC")


class HoldPreferenceTest(unittest.TestCase):
    """A setup prefers a keyed hold; it does not refuse an unkeyed one.

    The distinction is worth a test because getting it wrong is invisible: a
    hard filter and a preference agree on every key where a keyed hold is
    reachable, and differ only on the keys where one is not -- which the hard
    filter silently drops rather than handing to the completions that never
    swap.
    """

    def test_the_preference_starts_with_the_keyed_holds(self) -> None:
        from build_chain_routes import _HOLD_PREFERENCE, _PIECES

        self.assertEqual(
            _HOLD_PREFERENCE[: len(_COMPLETION_HOLDS)], tuple(_COMPLETION_HOLDS)
        )
        self.assertEqual(sorted(_HOLD_PREFERENCE), sorted(_PIECES))

    def test_it_finds_setups_a_hard_filter_refuses(self) -> None:
        from build_chain_routes import _HOLD_PREFERENCE

        rectangle = max(parts(_RESIDUE), key=lambda half: min(c for _r, c in half))
        staircase = _RESIDUE - rectangle
        tilings = multiset_tilings(rectangle, _STAGE_LOCKS)
        boundary, _second = boundary_phases(_LANDING_PHASE)

        found = {}
        for label, preference in (
            ("filter", _COMPLETION_HOLDS), ("preference", _HOLD_PREFERENCE)
        ):
            hits = 0
            # Named keys, not a sweep. "IJL" held by a J is one the hard
            # filter drops and the preference keeps -- it can only leave an L
            # -- and "IJO" held by a J is one both find, leaving an I.
            for hold, head in (("J", "IJL"), ("J", "IJO"), ("L", "ILO")):
                board = _stage_board(
                    head[0], hold, head[1:], boundary,
                    cells_to_mask(staircase),
                )
                built = build_stage_route(
                    board, rectangle, tilings, filled=staircase,
                    name="probe", require_hold=preference,
                )
                hits += built is not None
            found[label] = hits

        self.assertGreater(found["preference"], found["filter"])

    def test_the_preference_still_reaches_a_keyed_hold_when_one_exists(self) -> None:
        # The half of the claim that could have regressed: preferring must not
        # cost a keyed hold on a key that had one.
        from build_chain_routes import _HOLD_PREFERENCE

        rectangle = max(parts(_RESIDUE), key=lambda half: min(c for _r, c in half))
        staircase = _RESIDUE - rectangle
        tilings = multiset_tilings(rectangle, _STAGE_LOCKS)
        boundary, _second = boundary_phases(_LANDING_PHASE)
        checked = 0
        for hold, head in (("J", "IJO"), ("J", "IJS"), ("L", "ILO")):
            board = _stage_board(
                head[0], hold, head[1:], boundary, cells_to_mask(staircase)
            )
            strict = build_stage_route(
                board, rectangle, tilings, filled=staircase,
                name="probe", require_hold=_COMPLETION_HOLDS,
            )
            if strict is None:
                continue
            loose = build_stage_route(
                board, rectangle, tilings, filled=staircase,
                name="probe", require_hold=_HOLD_PREFERENCE,
            )
            self.assertIsNotNone(loose)
            self.assertIn(loose[1], _COMPLETION_HOLDS)
            checked += 1
        self.assertGreater(checked, 0, "no key had a keyed hold -- nothing tested")
