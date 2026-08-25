"""What PC *recurrence* costs, in bag phases, and whether the runtime chains.

Two separate claims are pinned here.

**The bag-phase law.** ``next_queue_bag_index`` is ``pieces_dealt % 7`` and
``pieces_dealt`` is ``placements + hold_occupied + 1`` (the held piece and the
current piece are dealt but not yet placed). So the phase advance across any
empty-board-to-empty-board stretch is ``placements + delta(hold occupied)``,
NOT ``placements`` alone -- the hold buffer is a one-piece phase offset and the
opener spends it. Over a closed loop the hold term cancels, which turns the law
into a hard constraint on which loops exist at all.

**Phase-agnosticism of the runtime.** The committed-route machinery keys on
whatever observation the board presents. Nothing in it is specialised to the
opener's ``(hold=None, phase=1)``, so a library keyed at a *different* phase
commits at that phase, and a second route commits at the empty board a first
one leaves behind. That is what makes chaining a libraries problem rather than
a runtime problem.
"""
from __future__ import annotations

import unittest

from ttr.agent.blitz.patterns import (
    PcRoute,
    PcTransitionLibrary,
    _route_observation,
)
from ttr.agent.blitz.recovery import (
    RecoveryConfig,
    RecoveryPolicy,
    _CommitmentState,
    _commit_route,
    _default_pc_hook,
)
from ttr.agent.blitz.route_exec import board_is_empty, target_from_lock
from ttr.agent.blitz.visibility import BAG_SIZE, next_queue_bag_index
from ttr.agent.input_planner import cached_legal_locks
from ttr.board import Board
from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary

# Placements per perfect clear, by lines cleared. A PC clearing L lines removes
# 10*L cells and every placement adds 4, so it takes 2.5*L placements and L must
# be even. This is the whole vocabulary of a pure-PC loop.
_PC_PLACEMENTS = {2: 5, 4: 10, 6: 15, 8: 20, 10: 25, 12: 30, 14: 35}


def _a_lock(board):
    """One legal lock, chosen on the landing rather than on enumeration order."""
    return min(
        cached_legal_locks(board),
        key=lambda lock: (
            lock.piece, lock.final_rot, lock.final_row, lock.final_col,
            lock.used_hold,
        ),
    )


def _cheap_pc(**kwargs) -> RecoveryConfig:
    """A config whose fall-through PC search is too small to find anything.

    These tests are about which *route* gets committed; the expensive solver
    behind the route path would otherwise decide the outcome.
    """
    return RecoveryConfig(
        pc_max_locks=1,
        pc_max_lines=1,
        pc_tail_limit=1,
        pc_candidate_limit=1,
        pc_max_states=1,
        **kwargs,
    )


def _board_at(boundary: str, *, initial_mask: int = 0, mask_lines: int = 1):
    current, hold, preview, bag_index = _parse_blitz_rust_boundary(boundary)
    return _board_from_blitz_rust_boundary(
        current, hold, preview, bag_index,
        initial_mask=initial_mask, mask_lines=mask_lines,
    )


# One garbage row missing exactly the four cells a flat I fills: a single lock
# completes it, clears it, and leaves an empty board -- a one-placement stand-in
# for a perfect clear, so a chaining test does not have to run a real ten-lock
# opener.
_CLEARABLE_ROW_MASK = sum(1 << col for col in (0, 1, 2, 7, 8, 9))


def _clearable_board(boundary: str = "I,-,OSILZ,1"):
    return _board_at(boundary, initial_mask=_CLEARABLE_ROW_MASK, mask_lines=1)


class BagPhaseLawTest(unittest.TestCase):
    """The phase advance is placements + hold delta, measured on real boards."""

    def test_pieces_dealt_is_placements_plus_hold_plus_current(self) -> None:
        """The identity the whole phase law rests on, on a genuine Board.

        Not on a synthetic boundary board: ``_board_from_blitz_rust_boundary``
        assigns ``pieces_dealt = bag_index`` outright, which pins the phase but
        discards the absolute count this identity is about.
        """
        board = Board(list("IJLOSTZ" * 4))
        for _ in range(12):
            self.assertEqual(
                board.pieces_dealt,
                len(board.lock_history)
                + (1 if board.hold is not None else 0)
                + (1 if board.current is not None else 0),
            )
            board = _a_lock(board).board

    def test_phase_advance_counts_the_hold_swap(self) -> None:
        """A run that fills the hold advances the phase one MORE than it places.

        This is the correction that matters: reading the advance off the
        placement count alone predicts the wrong landing node for the committed
        opener, which fills its hold on the way through and never empties it.
        """
        board = Board(list("IJLOSTZ" * 4))
        start_phase = next_queue_bag_index(board)
        self.assertIsNone(board.hold)

        placements = 0
        while placements < 6:
            # Prefer a hold placement, so the buffer fills on the first piece
            # and then stays full -- the opener's own hold discipline.
            lock = min(
                cached_legal_locks(board),
                key=lambda lk: (
                    not lk.used_hold, lk.piece, lk.final_rot,
                    lk.final_row, lk.final_col,
                ),
            )
            board = lock.board
            placements += 1
        self.assertIsNotNone(board.hold)

        self.assertEqual(
            next_queue_bag_index(board),
            (start_phase + placements + 1) % BAG_SIZE,
        )

    def test_a_hold_free_run_advances_by_its_placement_count(self) -> None:
        board = Board(list("IJLOSTZ" * 4))
        start_phase = next_queue_bag_index(board)
        placements = 0
        for _ in range(6):
            lock = min(
                (lk for lk in cached_legal_locks(board) if not lk.used_hold),
                key=lambda lk: (lk.piece, lk.final_rot, lk.final_row, lk.final_col),
            )
            board = lock.board
            placements += 1
        self.assertIsNone(board.hold)
        self.assertEqual(
            next_queue_bag_index(board),
            (start_phase + placements) % BAG_SIZE,
        )

    def test_a_repeated_four_line_pc_returns_to_its_phase_after_seven(self) -> None:
        """Ten placements advance the phase by three, and three generates Z/7.

        The handoff this work started from asserted that "since 10 is never
        congruent to 0 mod 7, a repeated four-line PC can never return to the
        phase it started from". That is false: 3 is a unit mod 7, so the orbit
        is the whole cycle and the seventh PC lands back on the start phase.
        What is true is the weaker statement below -- no *single* four-line PC
        returns, so one library is not enough.
        """
        phase = 1
        seen = [phase]
        for _ in range(7):
            phase = (phase + _PC_PLACEMENTS[4]) % BAG_SIZE
            seen.append(phase)
        self.assertEqual(seen[1:7], [4, 0, 3, 6, 2, 5])
        self.assertEqual(len(set(seen[:7])), BAG_SIZE)
        self.assertEqual(seen[7], 1)

    def test_no_perfect_clear_under_fourteen_lines_preserves_the_phase(self) -> None:
        """Fourteen lines is the floor, and it is reached by a single PC too.

        A 14-line PC is 35 placements, so the "loop" can be one enormous route
        as easily as several small ones. That is why the constraint has to be
        stated in lines, not in "number of PCs".
        """
        for lines, placements in sorted(_PC_PLACEMENTS.items()):
            with self.subTest(lines=lines):
                self.assertEqual(placements % BAG_SIZE == 0, lines % 14 == 0)

    def test_a_pure_pc_loop_must_clear_a_multiple_of_fourteen_lines(self) -> None:
        """Sum of placements == 0 mod 7 <=> total lines == 0 mod 14.

        Placements are 2.5*lines and 5 is invertible mod 14, so the condition on
        the phase is exactly a condition on the line total. Checked by brute
        force over every multiset of up to five perfect clears rather than
        restated, so a change to _PC_PLACEMENTS cannot quietly break it.
        """
        from itertools import combinations_with_replacement

        heights = sorted(_PC_PLACEMENTS)
        for size in range(1, 6):
            for combo in combinations_with_replacement(heights, size):
                placements = sum(_PC_PLACEMENTS[h] for h in combo)
                self.assertEqual(
                    placements % BAG_SIZE == 0,
                    sum(combo) % 14 == 0,
                    combo,
                )

    def test_the_minimal_loops_are_the_partitions_of_fourteen_lines(self) -> None:
        from itertools import combinations_with_replacement

        heights = sorted(_PC_PLACEMENTS)
        minimal = {
            combo
            for size in range(1, 8)
            for combo in combinations_with_replacement(heights, size)
            if sum(combo) == 14
        }
        # The community's double PC loop is one of these, and the only two-stage
        # one whose boundaries both sit at a bag-aligned phase.
        self.assertIn((6, 8), minimal)
        self.assertIn((4, 4, 6), minimal)
        self.assertIn((2, 2, 2, 2, 2, 2, 2), minimal)
        self.assertIn((14,), minimal)
        for combo in minimal:
            self.assertEqual(
                sum(_PC_PLACEMENTS[h] for h in combo) % BAG_SIZE, 0, combo
            )


class BridgeToPhaseOneTest(unittest.TestCase):
    """Playing out the rest of the current bag always lands on phase 1.

    Every subsequent stage of a chain can therefore be keyed on a boundary where
    a whole fresh bag is visible -- which is why chaining needs no belief search
    even though the opener does.
    """

    def test_placing_out_the_current_bag_reaches_phase_one(self) -> None:
        for phase in range(BAG_SIZE):
            with self.subTest(phase=phase):
                # Pieces of the current bag still in hand: the current piece
                # (dealt at slot phase-1) plus slots phase..6.
                remaining_in_bag = 1 if phase == 0 else BAG_SIZE + 1 - phase
                # All of them are visible: at most six, and current + a
                # five-deep preview covers six.
                self.assertLessEqual(remaining_in_bag, 6 if phase >= 2 else 7)
                self.assertEqual((phase + remaining_in_bag) % BAG_SIZE, 1)
                self.assertEqual(remaining_in_bag % BAG_SIZE, (1 - phase) % BAG_SIZE)

    def test_every_phase_admits_a_zero_deficit_split_of_a_four_line_pc(self) -> None:
        """No stage of a chained PC ever has to commit on an unseen piece.

        Bridge to phase 1, and what remains has a whole fresh bag plus the hold
        behind it: eight certain pieces. Phases 1 and 0 do not fit in one bridge
        and take the longer one (bridge out the whole current bag), which is
        still entirely visible. The opener sits at phase 1 with an EMPTY hold and
        a zero-length bridge, which is the case this does not cover -- and
        exactly why the opener needs a belief-free two-stage split and the chain
        does not.
        """
        placements = _PC_PLACEMENTS[4]
        certain_at_phase_one = BAG_SIZE + 1  # a full bag, plus the held piece
        for phase in range(BAG_SIZE):
            with self.subTest(phase=phase):
                short = (1 - phase) % BAG_SIZE
                options = [short, short + BAG_SIZE]
                self.assertTrue(
                    any(
                        length <= placements
                        and placements - length <= certain_at_phase_one
                        for length in options
                    ),
                    options,
                )

    def test_a_hold_free_bridge_leaves_the_hold_alone(self) -> None:
        """Measured, not asserted: three no-hold placements from phase 5."""
        board = _board_at("T,O,SILZJ,5")
        self.assertEqual(next_queue_bag_index(board), 5)
        for _ in range(3):
            lock = min(
                (lk for lk in cached_legal_locks(board) if not lk.used_hold),
                key=lambda lk: (lk.piece, lk.final_rot, lk.final_row, lk.final_col),
            )
            board = lock.board
        self.assertEqual(board.hold, "O")
        self.assertEqual(next_queue_bag_index(board), 1)


class RuntimeIsPhaseAgnosticTest(unittest.TestCase):
    """Stage 1 keys on the observation, not on the opener's phase."""

    def test_a_route_keyed_at_a_non_opener_phase_commits(self) -> None:
        for phase in range(BAG_SIZE):
            with self.subTest(phase=phase):
                board = _board_at(f"T,O,SILZJ,{phase}")
                first = _a_lock(board)
                route = PcRoute(
                    name=f"phase{phase}",
                    targets=(target_from_lock(first),),
                    start_observation=_route_observation(board),
                )
                policy = RecoveryPolicy.with_defaults(
                    _cheap_pc(opener_route_library=PcTransitionLibrary((route,)))
                )

                decision = policy.choose(board, score_state=None)

                self.assertIsNotNone(decision)
                self.assertEqual(decision.source, "pc-route")
                self.assertEqual(policy.pc_funnel.route_commit, 1)

    def _clearing_setup(self):
        """A board one lock away from empty, and that lock as a route.

        Stage 1 only fires at an empty board, so a chaining test cannot commit
        its FIRST route through it. The first route is committed directly --
        standing in for the ten-lock opener, which this test has no business
        re-running -- and the claim under test is what happens at the empty
        board it leaves behind.
        """
        board = _clearable_board()
        clearing = next(
            lock
            for lock in cached_legal_locks(board)
            if lock.board.lock_metadata[-1].all_clear
        )
        route = PcRoute(
            name="first",
            targets=(target_from_lock(clearing),),
            start_observation=_route_observation(board),
        )
        return board, clearing, route

    def test_a_second_route_commits_at_the_board_the_first_one_empties(self) -> None:
        """The chaining claim, end to end, with no runtime change.

        The first route clears the board; the hook's empty-board branch charges
        route_complete, drops the commitment, and stage 1 re-runs against the
        NEW observation, which sits at a different bag phase. A second route
        keyed there commits and emits.
        """
        board, clearing, first_route = self._clearing_setup()
        emptied = clearing.board
        self.assertTrue(board_is_empty(emptied))
        self.assertNotEqual(
            next_queue_bag_index(emptied), next_queue_bag_index(board)
        )

        second_lock = _a_lock(emptied)
        library = PcTransitionLibrary(
            (
                first_route,
                PcRoute(
                    name="second",
                    targets=(target_from_lock(second_lock),),
                    start_observation=_route_observation(emptied),
                ),
            )
        )
        config = _cheap_pc(opener_route_library=library)
        state = _CommitmentState()
        _commit_route(state, first_route)

        first = _default_pc_hook(board, config, state)
        self.assertIsNotNone(first)
        self.assertEqual(first.source, "pc-route")
        self.assertTrue(board_is_empty(first.lock.board))

        second = _default_pc_hook(first.lock.board, config, state)

        self.assertIsNotNone(second)
        self.assertEqual(second.source, "pc-route")
        self.assertEqual(state.funnel.route_commit, 1)  # only the second
        self.assertEqual(state.funnel.route_complete, 1)
        self.assertEqual(state.funnel.route_bail, 0)
        self.assertEqual(state.funnel.route_miss_setup, 0)

    def test_a_missing_second_phase_library_is_the_only_thing_that_stops_it(
        self,
    ) -> None:
        """Drop the second route and the same run stalls, charging a setup miss.

        The control for the test above: it shows the second commit came from a
        library entry keyed at the new phase, not from anything the runtime
        does on its own.
        """
        board, _clearing, first_route = self._clearing_setup()
        library = PcTransitionLibrary((first_route,))
        config = _cheap_pc(opener_route_library=library)
        state = _CommitmentState()
        _commit_route(state, first_route)

        first = _default_pc_hook(board, config, state)
        self.assertIsNotNone(first)
        second = _default_pc_hook(first.lock.board, config, state)

        self.assertIsNone(second)
        self.assertEqual(state.funnel.route_commit, 0)
        self.assertEqual(state.funnel.route_complete, 1)
        self.assertEqual(state.funnel.route_miss_setup, 1)


if __name__ == "__main__":
    unittest.main()
