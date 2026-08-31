"""The chain libraries: a second perfect clear from the bag-phase-5 landing.

These are gates on the generator's reasoning rather than on its output. The
committed artefact is checked by ``ChainLibraryTest`` at the end; everything
before it builds a route or two in process, because the whole sweep is hours
and a test that took hours would not be run.
"""

from __future__ import annotations

import itertools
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
    setup_leftover,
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
    PcRouteObservation,
    PcTarget,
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
    """The bridge library is ordered by conversion, not by setup count.

    Every bridge under one key leaves a different half and a different piece in
    hold, and ``_commit_library_route`` commits the first that resolves. The
    choice is made at the landing, before bag 3 is visible, so it cannot be
    made on the board.

    Counting setups is the obvious value function and the wrong one: what a
    setup leaves in hold decides the completion, and the completion library
    answers 80.5% of bag-3 tails for a held ``I`` against 7.9% for a held
    ``T``. A family with three setups that convert nothing is worth less than
    one setup that converts everything, and counting cannot see that.
    """

    STANDARD = cells_to_mask(region_cells(STANDARD_PCO_HOLD_I))

    @classmethod
    def setUpClass(cls) -> None:
        halves = sorted(cells_to_mask(half) for half in parts(_RESIDUE))
        cls.rich, cls.poor = halves[0], halves[1]

    def _bridge(self, mask, left, key="JIJL"):
        return PcRoute(f"chain-bridge-standard5-{key}-{mask}-{left}", ())

    def _setup(self, mask, hold, head):
        """A setup whose three targets leave ``hold + head`` minus them behind."""
        placed = [piece for piece in head]
        targets = tuple(
            PcTarget(piece, 0, 39, index, 0) for index, piece in enumerate(placed)
        )
        return PcRoute(f"chain-setup-standard1-{mask}-{hold}{head}", targets)

    def _completions(self, held, head):
        """A completion for every bag-3 tail the setup could face."""
        tails = [piece for piece in "IJLOSTZ" if piece not in head]
        return [
            PcRoute(
                f"chain-completion-4-{self.STANDARD}-{held}-{''.join(order)}",
                (),
                PcRouteObservation(order[0], held, order[1:] + ("I",), 4),
                self.STANDARD,
                _COMPLETION_PREVIEW_DEPTH,
            )
            for order in itertools.permutations(tails)
        ]

    def test_the_families_are_read_back_out_of_the_names(self) -> None:
        self.assertEqual(bridge_family(self._bridge(7, "I")), (7, "I"))
        self.assertEqual(setup_family(self._setup(7, "I", "JLO")), (7, "I"))

    def test_the_leftover_is_the_piece_the_targets_do_not_place(self) -> None:
        self.assertEqual(setup_leftover(self._setup(7, "I", "JLO")), "I")
        self.assertEqual(setup_leftover(self._setup(7, "T", "JLO")), "T")

    def test_one_converting_setup_outranks_three_that_convert_nothing(self) -> None:
        bridges = [self._bridge(self.poor, "T"), self._bridge(self.rich, "I")]
        finishes = [self._setup(self.rich, "I", "JLO")]
        finishes += [self._setup(self.poor, "T", head)
                     for head in ("JLO", "JLS", "JLZ")]
        finishes += self._completions("I", "JLO")

        ordered, report = value_order_bridges(bridges, finishes)

        self.assertEqual(
            [bridge_family(route) for route in ordered],
            [(self.rich, "I"), (self.poor, "T")],
        )
        self.assertEqual(report[f"{self.rich}:I"], 24)
        self.assertEqual(report.get(f"{self.poor}:T", 0), 0)

    def test_moving_the_completions_reverses_the_order(self) -> None:
        # The positive control: the order follows the completions, not the
        # mask, the letter, or how many setups a family has.
        bridges = [self._bridge(self.poor, "T"), self._bridge(self.rich, "I")]
        finishes = [self._setup(self.rich, "I", "JLO")]
        finishes += [self._setup(self.poor, "T", head)
                     for head in ("JLO", "JLS", "JLZ")]
        finishes += self._completions("T", "JLO")

        ordered, _report = value_order_bridges(bridges, finishes)

        self.assertEqual(
            [bridge_family(route) for route in ordered],
            [(self.poor, "T"), (self.rich, "I")],
        )

    def test_a_completion_route_is_not_read_as_a_setup(self) -> None:
        # The two live in one file, and a completion's name does not parse as a
        # setup family, so the filter is load-bearing rather than tidy.
        finishes = self._completions("I", "JLO")
        ordered, report = value_order_bridges([self._bridge(self.rich, "I")], finishes)
        self.assertEqual(len(ordered), 1)
        self.assertEqual(report, {})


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
        # T 88.6%, I 85.4%, chiral 68.7%, O 46.2% -- read off the committed
        # coverage rather than restated, so the order cannot drift from the
        # rates it claims to follow. Aiming a setup at the wrong one is
        # invisible in the funnel and costs conversion.
        import json

        from build_opener_routes import _COMBINATIONS, COVERAGE_PATH

        coverage = json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))
        best: dict[str, float] = {}
        for name, held in _COMBINATIONS:
            rate = coverage["stage2"][name]["orderings_rate"]
            best[held] = max(best.get(held, 0.0), rate)
        rates = [best[held] for held in _COMPLETION_HOLDS]
        self.assertEqual(rates, sorted(rates, reverse=True))
        self.assertEqual(_COMPLETION_HOLDS[0], "T")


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
        """The artefact is in the order the generator's own value function gives.

        Recomputed rather than re-derived: duplicating the value function here
        would let both drift together. What this pins is that the committed
        file was actually sorted by it, which is the step a regeneration can
        silently skip.
        """
        from ttr.agent.blitz.opener_routes import OPENER_CHAIN_FINISH_ROUTE_PATH
        from ttr.agent.blitz.patterns import load_pc_routes_json

        finishes = load_pc_routes_json(OPENER_CHAIN_FINISH_ROUTE_PATH)
        ordered, report = value_order_bridges(self.bridges, finishes)

        self.assertEqual(
            [route.name for route in self.bridges],
            [route.name for route in ordered],
        )
        # And the value function is discriminating: a family leaving an I is
        # worth more than one leaving a T, which is the whole reason the order
        # is not the setup count.
        best = max(report.items(), key=lambda item: item[1])
        self.assertTrue(best[0].endswith(":I"), best)

class ChainCompletesThroughTheRuntimeTest(unittest.TestCase):
    """The claim, end to end: a SECOND perfect clear, from libraries alone.

    Drives ``_default_pc_hook`` from a fresh board with the opener and chain
    libraries loaded and the live solver turned down to nothing, so every
    placement has to come out of a library.

    The bags are **named**, not drawn. A chain completes on 1.7% of bags, so a
    random-draw test would need hundreds of games to be reliable and would
    still be flaky; naming them makes the test deterministic and makes a
    regression legible -- if one of these stops chaining, something moved.
    """

    # Found by scratch/find_chain_bags.py. Four bags rather than one so a
    # single unlucky change to route ordering does not silently reduce the
    # coverage this asserts to nothing.
    BAGS = (
        "TJSIOLZZOILTSJSLITOJZLISTZJO",
        "SOITLJZIOSLTJZISLOJZTOZJTLIS",
        "ZLTSJIOOSILJZTZLJITSOLIOTZJS",
        "ZILSJOTJTLZISOTZOLSIJTSZJILO",
    )

    @classmethod
    def setUpClass(cls) -> None:
        from ttr.agent.blitz.opener_routes import load_chained_route_libraries
        from ttr.agent.blitz.recovery import RecoveryConfig

        setup, completion = load_chained_route_libraries()
        cls.config = RecoveryConfig(
            pc_max_locks=1, pc_max_lines=1, pc_tail_limit=1,
            pc_candidate_limit=1, pc_max_states=1,
            opener_route_library=setup, completion_route_library=completion,
        )

    def _drive(self, queue, limit=20):
        from ttr.agent.blitz.recovery import _CommitmentState, _default_pc_hook
        from ttr.board import Board

        board = Board(list(queue))
        state = _CommitmentState()
        clears = []
        sources = []
        for _ in range(limit):
            decision = _default_pc_hook(board, self.config, state)
            if decision is None:
                break
            sources.append(decision.source)
            board = decision.lock.board
            if board.lock_metadata and board.lock_metadata[-1].all_clear:
                clears.append(len(board.lock_history))
        return clears, sources, state

    def test_every_named_bag_completes_two_perfect_clears(self) -> None:
        for queue in self.BAGS:
            with self.subTest(queue=queue):
                clears, _sources, _state = self._drive(queue)
                # At the tenth and twentieth placements exactly, which is what
                # says both are four-line PCs and not incidental all-clears.
                self.assertEqual(clears, [10, 20])

    def test_all_twenty_placements_come_from_libraries(self) -> None:
        for queue in self.BAGS:
            with self.subTest(queue=queue):
                _clears, sources, state = self._drive(queue)
                self.assertEqual(sources, ["pc-route"] * 20)
                self.assertEqual(state.funnel.route_pieces, 20)

    def test_it_is_five_committed_routes_with_no_bails(self) -> None:
        # Opener setup, opener completion, bridge, chain setup, chain
        # completion. Five commits and no bail is what says the runtime handed
        # off cleanly rather than stumbling into an all-clear.
        for queue in self.BAGS:
            with self.subTest(queue=queue):
                _clears, _sources, state = self._drive(queue)
                self.assertEqual(state.funnel.route_commit, 5)
                self.assertEqual(state.funnel.route_bail, 0)
                self.assertEqual(state.funnel.route_miss_defective, 0)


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
