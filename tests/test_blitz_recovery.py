import unittest

from ttr.agent.blitz.recovery import RecoveryConfig, RecoveryDecision, RecoveryLanding


class RecoveryDataTypesTest(unittest.TestCase):
    def test_config_defaults_are_small_and_sane(self):
        config = RecoveryConfig()
        self.assertGreater(config.pc_max_locks, 0)
        self.assertGreater(config.pc_max_lines, 0)
        self.assertGreaterEqual(config.bridge_unseen_length, 0)
        self.assertTrue(config.allow_hold)
        # Phase-2 seam present but off by default.
        self.assertIsNone(config.value_fn)

    def test_landing_holds_hold_and_phase(self):
        landing = RecoveryLanding(hold="O", bag_index=3)
        self.assertEqual(landing.hold, "O")
        self.assertEqual(landing.bag_index, 3)

    def test_decision_exposes_inputs(self):
        landing = RecoveryLanding(hold=None, bag_index=0)
        decision = RecoveryDecision(
            lock=_FakeLock(("hardDrop",)),
            source="pc",
            pc_plan=None,
            landing=landing,
        )
        self.assertEqual(decision.inputs, ("hardDrop",))
        self.assertEqual(decision.source, "pc")


class _FakeLock:
    def __init__(self, inputs):
        self.input_sequence = inputs


from ttr.agent.blitz.recovery import RecoveryPolicy


class _FakeBoard:
    """Minimal stand-in: occupied_cells controls the empty-boundary check."""

    def __init__(self, occupied_cells=0, hold=None, bag_index=0):
        self._occupied = occupied_cells
        self._hold = hold
        self._bag_index = bag_index

    # RecoveryPolicy reads landing via the injected _landing_fn in tests,
    # so the board only needs to be an opaque token here.


def _landing(board):
    # Robust to either a _FakeBoard (pre-decision) or a fake lock board
    # (post-decision); precedence tests don't assert on landing values.
    return _FakeLanding(getattr(board, "_hold", None), getattr(board, "_bag_index", 0))


class _FakeLanding:
    def __init__(self, hold, bag_index):
        self.hold = hold
        self.bag_index = bag_index


class _Choice:
    def __init__(self, inputs):
        self.lock = _FakeLock2(inputs)


class _FakeLock2:
    def __init__(self, inputs):
        self.input_sequence = inputs
        self.board = _LockBoard(all_clear=False)


class _LockBoard:
    def __init__(self, all_clear):
        self.lock_metadata = [_Meta(all_clear)]


class _Meta:
    def __init__(self, all_clear):
        self.all_clear = all_clear
        self.lines_cleared = 4 if all_clear else 0


class RecoveryPrecedenceTest(unittest.TestCase):
    def _policy(self, *, pc=None, bridge=None, fallback=None):
        return RecoveryPolicy(
            pc_hook=pc,
            bridge_hook=bridge,
            fallback_hook=fallback,
            landing_fn=_landing,
        )

    def test_pc_available_returns_pc_source(self):
        policy = self._policy(
            pc=lambda board, score_state: _PcResult(("hardDrop",), "4", 1, 1, 4),
            bridge=lambda board: self.fail("bridge must not run when PC exists"),
            fallback=lambda board, score_state: self.fail("fallback must not run"),
        )
        decision = policy.choose(_FakeBoard(occupied_cells=0), score_state=None)
        self.assertEqual(decision.source, "pc")
        self.assertEqual(decision.inputs, ("hardDrop",))

    def test_no_pc_falls_to_bridge(self):
        policy = self._policy(
            pc=lambda board, score_state: None,
            bridge=lambda board: _BridgeResult(("moveLeft", "hardDrop"), 9, 12),
            fallback=lambda board, score_state: self.fail("fallback must not run"),
        )
        decision = policy.choose(_FakeBoard(occupied_cells=8), score_state=None)
        self.assertEqual(decision.source, "bridge:9/12")
        self.assertEqual(decision.inputs, ("moveLeft", "hardDrop"))

    def test_no_pc_no_bridge_falls_to_safe_stack(self):
        policy = self._policy(
            pc=lambda board, score_state: None,
            bridge=lambda board: None,
            fallback=lambda board, score_state: _FakeLock2(("hardDrop",)),
        )
        decision = policy.choose(_FakeBoard(occupied_cells=8), score_state=None)
        self.assertEqual(decision.source, "fallback")

    def test_returns_none_when_everything_fails(self):
        policy = self._policy(
            pc=lambda board, score_state: None,
            bridge=lambda board: None,
            fallback=lambda board, score_state: None,
        )
        self.assertIsNone(policy.choose(_FakeBoard(occupied_cells=8), score_state=None))


class _PcResult:
    def __init__(self, inputs, signature, successes, tested, goal_locks):
        self.lock = _FakeLock2(inputs)
        self.candidate = _PcCandidate(signature, successes, tested, goal_locks)


class _PcCandidate:
    def __init__(self, signature, successes, tested, goal_locks):
        self.signature = signature
        self.successes = successes
        self.tested = tested
        self.goal_locks = goal_locks


class _BridgeResult:
    def __init__(self, inputs, solved_tails, tested_tails):
        self.lock = _FakeLock2(inputs)
        self.solved_tails = solved_tails
        self.tested_tails = tested_tails


from ttr.board import Board
from ttr.prng import generate_sequence


class RecoveryDefaultsIntegrationTest(unittest.TestCase):
    """Slow: shells out to the Rust solver at a tiny budget. ~seconds."""

    def test_choose_returns_a_decision_on_a_fresh_board(self):
        from ttr.agent.blitz.recovery import RecoveryConfig

        config = RecoveryConfig(
            pc_max_states=400,
            pc_tail_limit=4,
            bridge_unseen_length=3,
            bridge_tail_limit=4,
            fallback_width=20,
        )
        policy = RecoveryPolicy.with_defaults(config)
        board = Board(generate_sequence(12345, 60))
        decision = policy.choose(board, score_state=None)
        self.assertIsNotNone(decision)
        self.assertIn(
            decision.source.split(":", 1)[0], {"pc", "bridge", "fallback"}
        )
        self.assertTrue(decision.inputs)


class BlitzBotRecoveryDelegationTest(unittest.TestCase):
    def test_choose_delegates_to_recovery_policy_when_set(self):
        from ttr.agent.blitz.runner import BlitzBot
        from ttr.agent.blitz.recovery import RecoveryDecision, RecoveryLanding

        class _StubPolicy:
            def __init__(self):
                self.calls = 0

            def choose(self, board, *, score_state=None):
                self.calls += 1
                return RecoveryDecision(
                    lock=_FakeLock2(("hardDrop",)),
                    source="pc",
                    pc_plan=None,
                    landing=RecoveryLanding(hold=None, bag_index=0),
                )

        stub = _StubPolicy()
        bot = BlitzBot(recovery_policy=stub)
        board = Board(generate_sequence(7, 30))
        decision = bot.choose(board)
        self.assertEqual(stub.calls, 1)
        self.assertEqual(decision.source, "pc")
        self.assertEqual(decision.inputs, ("hardDrop",))


class _LineMeta:
    def __init__(self, lines_cleared):
        self.lines_cleared = lines_cleared


class _MetaBoard:
    def __init__(self, metas):
        self.lock_metadata = list(metas)


class CommitmentLogicTest(unittest.TestCase):
    """Fast unit tests for the PC-chain commitment bookkeeping (no solver)."""

    def test_parse_signature(self):
        from ttr.agent.blitz.recovery import _parse_signature

        self.assertEqual(_parse_signature(""), ())
        self.assertEqual(_parse_signature("any"), ())
        self.assertEqual(_parse_signature("4"), (4,))
        self.assertEqual(_parse_signature("2+2"), (2, 2))

    def test_remaining_target_reports_full_signature_before_any_clear(self):
        from ttr.agent.blitz.recovery import _CommitmentState, _remaining_target

        state = _CommitmentState(
            signature=(2, 2), max_locks=4, start_lock_count=0, active=True
        )
        board = _MetaBoard([])
        self.assertEqual(_remaining_target(board, state), ((2, 2), 4))

    def test_remaining_target_advances_past_a_matching_clear(self):
        from ttr.agent.blitz.recovery import _CommitmentState, _remaining_target

        state = _CommitmentState(
            signature=(2, 2), max_locks=4, start_lock_count=0, active=True
        )
        # One non-clearing lock then a 2-line clear matching signature[0].
        board = _MetaBoard([_LineMeta(0), _LineMeta(2)])
        self.assertEqual(_remaining_target(board, state), ((2,), 2))

    def test_remaining_target_none_when_locks_exhausted(self):
        from ttr.agent.blitz.recovery import _CommitmentState, _remaining_target

        state = _CommitmentState(
            signature=(4,), max_locks=2, start_lock_count=0, active=True
        )
        board = _MetaBoard([_LineMeta(0), _LineMeta(0)])  # used all max_locks
        self.assertIsNone(_remaining_target(board, state))

    def test_remaining_target_none_on_signature_mismatch(self):
        from ttr.agent.blitz.recovery import _CommitmentState, _remaining_target

        state = _CommitmentState(
            signature=(4,), max_locks=4, start_lock_count=0, active=True
        )
        board = _MetaBoard([_LineMeta(2)])  # cleared 2 but signature wanted 4
        self.assertIsNone(_remaining_target(board, state))


class RecoveryValueFallbackTest(unittest.TestCase):
    """The default recovery policy uses the value controller as its fallback."""

    def test_fallback_survives_many_pieces_without_topping_out(self):
        from ttr.agent.blitz.recovery import RecoveryConfig, RecoveryPolicy
        from ttr.agent.blitz.value_policy import ValueConfig
        from ttr.agent.cost import replay_inputs

        # Disable PC so we exercise the value fallback directly; small beam = fast.
        config = RecoveryConfig(
            disable_pc=True,
            value_config=ValueConfig(beam_depth=2, beam_width=10),
        )
        policy = RecoveryPolicy.with_defaults(config)

        board = Board(generate_sequence(2024, 120))
        placed = 0
        for _ in range(40):
            decision = policy.choose(board, score_state=None)
            self.assertIsNotNone(decision)
            self.assertEqual(decision.source, "fallback")
            board = replay_inputs(board, decision.inputs)
            placed += 1
            if board.current is None:
                break
        self.assertGreaterEqual(placed, 40)


from ttr.agent.placer import empty_grid
from ttr.board import BOARD_COLS as _COLS, BOARD_ROWS as _ROWS
from ttr.agent.blitz.recovery import RecoveryConfig as _RC, _grid_is_pc_able


class PcAbleGateTest(unittest.TestCase):
    # mode="off" isolates the height/covered dimension from the parity gate.
    def test_low_clean_board_is_pc_able(self):
        grid = empty_grid()
        for col in range(_COLS - 1):
            grid[_ROWS - 1][col] = True
        self.assertTrue(_grid_is_pc_able(grid, _RC(pc_feasibility_mode="off")))

    def test_tall_board_is_not_pc_able(self):
        grid = empty_grid()
        for r in range(_ROWS - 8, _ROWS):
            grid[r][0] = True
        self.assertFalse(_grid_is_pc_able(grid, _RC(pc_feasibility_mode="off")))

    def test_covered_hole_board_is_not_pc_able(self):
        grid = empty_grid()
        grid[_ROWS - 2][0] = True
        self.assertFalse(_grid_is_pc_able(grid, _RC(pc_feasibility_mode="off")))

    def test_thresholds_are_configurable(self):
        grid = empty_grid()
        for r in range(_ROWS - 8, _ROWS):
            grid[r][0] = True
        self.assertTrue(
            _grid_is_pc_able(grid, _RC(pc_trigger_height=8, pc_feasibility_mode="off"))
        )


class PcParityGateTest(unittest.TestCase):
    def test_odd_occupied_board_rejected_by_default_mode(self):
        grid = empty_grid()
        for col in range(_COLS - 1):  # 9 cells = odd
            grid[_ROWS - 1][col] = True
        self.assertFalse(_grid_is_pc_able(grid, _RC()))  # default parity_piececount
        self.assertTrue(_grid_is_pc_able(grid, _RC(pc_feasibility_mode="off")))

    def test_even_feasible_board_accepted(self):
        grid = empty_grid()
        for col in range(8):  # 8 cells = even, completable in few pieces
            grid[_ROWS - 1][col] = True
        self.assertTrue(_grid_is_pc_able(grid, _RC()))

    def test_too_tall_for_pieces_rejected_by_piececount(self):
        grid = empty_grid()
        for r in range(_ROWS - 6, _ROWS):  # one column, 6 tall = 6 cells
            grid[r][0] = True
        # Passes height(<=6)/covered(0), but no clear-count L>=6 is reachable
        # within the available pieces, so piece-count feasibility rejects it.
        self.assertFalse(_grid_is_pc_able(grid, _RC()))
        self.assertTrue(_grid_is_pc_able(grid, _RC(pc_feasibility_mode="off")))


class PcHookSourceLabelTest(unittest.TestCase):
    def test_choose_uses_hook_result_source_when_present(self):
        from ttr.agent.blitz.recovery import RecoveryPolicy, _PcHookResult

        result = _PcHookResult(lock=_FakeLock2(("hardDrop",)), source="pc-reentry:7/12")
        policy = RecoveryPolicy(
            pc_hook=lambda board, score_state: result,
            landing_fn=_landing,
        )
        decision = policy.choose(_FakeBoard(occupied_cells=8), score_state=None)
        self.assertEqual(decision.source, "pc-reentry:7/12")
        self.assertEqual(decision.inputs, ("hardDrop",))

    def test_choose_defaults_source_to_pc_when_absent(self):
        from ttr.agent.blitz.recovery import RecoveryPolicy

        policy = RecoveryPolicy(
            pc_hook=lambda board, score_state: _PcResult(("hardDrop",), "4", 1, 1, 4),
            landing_fn=_landing,
        )
        decision = policy.choose(_FakeBoard(occupied_cells=8), score_state=None)
        self.assertEqual(decision.source, "pc")


import unittest.mock as _mock


# Deterministic queue: first piece is I, so a flat hard-drop gives a non-empty,
# height-1, hole-free board (S/Z would create a covered hole and not be PC-able).
_PCABLE_QUEUE = ["I", "L", "J", "O", "T", "S", "Z"] * 5


def _pcable_board():
    from ttr.agent.cost import replay_inputs

    return replay_inputs(Board(list(_PCABLE_QUEUE)), ("hardDrop",))


class PcReentryIntegrationTest(unittest.TestCase):
    """Slow: real bridge solver on a PC-able board via with_defaults. ~seconds."""

    def test_with_defaults_decides_on_a_pcable_board_without_error(self):
        from ttr.agent.blitz.recovery import RecoveryConfig, RecoveryPolicy
        from ttr.agent.blitz.value_policy import ValueConfig

        config = RecoveryConfig(
            pc_reentry_max_states=400,
            bridge_unseen_length=3,
            bridge_tail_limit=4,
            value_config=ValueConfig(beam_depth=2, beam_width=10),
        )
        policy = RecoveryPolicy.with_defaults(config)
        decision = policy.choose(_pcable_board(), score_state=None)
        self.assertIsNotNone(decision)
        self.assertIn(
            decision.source.split(":", 1)[0], {"pc", "pc-reentry", "bridge", "fallback"}
        )
        self.assertTrue(decision.inputs)


class CommitQueueTest(unittest.TestCase):
    def _two_real_locks(self):
        from ttr.agent.input_planner import cached_legal_locks
        from ttr.agent.cost import DEFAULT_HANDLING

        board = _pcable_board()  # NON-empty (one flat piece), so at_empty won't clear
        locks = cached_legal_locks(board, allow_hold=True, handling=DEFAULT_HANDLING)
        return board, (locks[0], locks[1])

    def test_emit_queued_emits_first_and_pops(self):
        import ttr.agent.blitz.recovery as rec
        board, (l0, l1) = self._two_real_locks()
        state = rec._CommitmentState(queued=(l0, l1))
        result = rec._default_pc_hook(board, rec.RecoveryConfig(), state)
        self.assertIsNotNone(result)
        self.assertEqual(result.source, "pc-reentry")
        self.assertIs(result.lock, l0)
        self.assertEqual(state.queued, (l1,))

    def test_at_empty_clears_queue_and_cooldown(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock
        empty = Board(list(_PCABLE_QUEUE))  # fresh board is empty
        _b, (l0, l1) = self._two_real_locks()
        state = rec._CommitmentState(queued=(l0, l1), cooldown=5, active=True)
        with mock.patch.object(rec, "choose_rust_pc_lock", return_value=None):
            rec._default_pc_hook(empty, rec.RecoveryConfig(), state)
        self.assertEqual(state.queued, ())
        self.assertEqual(state.cooldown, 0)

    def test_stale_queued_lock_is_dropped(self):
        import ttr.agent.blitz.recovery as rec
        board = _pcable_board()  # non-empty, height 1

        class _StaleLock:
            input_sequence = ("moveLeft",)  # moves but never locks a piece

        state = rec._CommitmentState(queued=(_StaleLock(),))
        result = rec._default_pc_hook(board, rec.RecoveryConfig(pc_trigger_height=0), state)
        self.assertEqual(state.queued, ())
        self.assertIsNone(result)


class _FakeCand:
    def __init__(self, lock, prob):
        self.lock = lock
        self.solved_probability = prob


class ReentryTriggerTest(unittest.TestCase):
    def _real_locks(self):
        from ttr.agent.input_planner import cached_legal_locks
        from ttr.agent.cost import DEFAULT_HANDLING
        board = _pcable_board()
        locks = cached_legal_locks(board, allow_hold=True, handling=DEFAULT_HANDLING)
        return board, locks[0], locks[1], locks[2]

    def test_screen_commits_lead_and_emits_first(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock
        board, l0, _l1, _l2 = self._real_locks()
        state = rec._CommitmentState()
        # Re-entry screen is OFF by default; enable it explicitly for this test.
        config = rec.RecoveryConfig(pc_reentry_min_coverage=0.95)
        with mock.patch.object(
            rec, "rank_rust_pc_bridge_locks", return_value=(_FakeCand(l0, 1.0),)
        ):
            result = rec._default_pc_hook(board, config, state)
        self.assertIsNotNone(result)
        self.assertEqual(result.source, "pc-reentry")
        self.assertIs(result.lock, l0)
        self.assertTrue(state.lead)
        self.assertEqual(state.lead_count, 1)
        self.assertTrue(state.reentry_in_progress)
        self.assertEqual(state.funnel.screen_attempt, 1)
        self.assertEqual(state.funnel.guaranteed_commit, 1)

    def test_low_coverage_screen_sets_cooldown_no_commit(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock
        board, l0, _l1, _l2 = self._real_locks()
        state = rec._CommitmentState()
        config = rec.RecoveryConfig(pc_reentry_cooldown=3)
        with mock.patch.object(
            rec, "rank_rust_pc_bridge_locks", return_value=(_FakeCand(l0, 0.5),)
        ):
            result = rec._default_pc_hook(board, config, state)
        self.assertIsNone(result)
        self.assertFalse(state.lead)
        self.assertEqual(state.cooldown, 3)
        self.assertEqual(state.funnel.screen_attempt, 1)
        self.assertEqual(state.funnel.guaranteed_commit, 0)

    def test_unreachable_coverage_skips_ranker(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock
        board, _l0, _l1, _l2 = self._real_locks()
        state = rec._CommitmentState()
        config = rec.RecoveryConfig(pc_reentry_min_coverage=1.1, pc_reentry_cooldown=3)
        with mock.patch.object(rec, "rank_rust_pc_bridge_locks") as rank:
            result = rec._default_pc_hook(board, config, state)
        self.assertIsNone(result)
        rank.assert_not_called()
        self.assertFalse(state.lead)
        self.assertEqual(state.cooldown, 3)


class PcFunnelTest(unittest.TestCase):
    def test_gate_fail_does_not_screen_or_set_cooldown(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock
        board = _pcable_board()
        state = rec._CommitmentState()
        with mock.patch.object(rec, "rank_rust_pc_bridge_locks") as rank, \
                mock.patch.object(rec, "pc_feasible", return_value=False):
            result = rec._default_pc_hook(board, rec.RecoveryConfig(), state)
        self.assertIsNone(result)
        self.assertEqual(state.cooldown, 0)
        rank.assert_not_called()
        self.assertEqual(state.funnel.screen_attempt, 0)

    def test_funnel_records_gate_levels_on_feasible_board(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock
        board = _pcable_board()  # 4 cells: even + piece-count feasible
        state = rec._CommitmentState()
        with mock.patch.object(rec, "rank_rust_pc_bridge_locks", return_value=()):
            rec._default_pc_hook(board, rec.RecoveryConfig(), state)
        f = state.funnel
        self.assertEqual(f.gate_height_covered, 1)
        self.assertEqual(f.gate_parity, 1)
        self.assertEqual(f.gate_piececount, 1)
        self.assertEqual(f.screen_attempt, 1)
        self.assertEqual(f.guaranteed_commit, 0)

    def test_with_defaults_exposes_funnel(self):
        from ttr.agent.blitz.recovery import RecoveryPolicy, PcFunnel
        policy = RecoveryPolicy.with_defaults()
        self.assertIsInstance(policy.pc_funnel, PcFunnel)
        self.assertEqual(policy.pc_funnel.screen_attempt, 0)


class ReentryScaffoldTest(unittest.TestCase):
    def test_config_has_reentry_knobs(self):
        from ttr.agent.blitz.recovery import RecoveryConfig
        c = RecoveryConfig()
        self.assertAlmostEqual(c.pc_reentry_min_coverage, 1.1)  # screen OFF by default
        self.assertEqual(c.pc_reentry_unseen_length, 5)
        self.assertEqual(c.pc_reentry_screen_tails, 24)
        self.assertEqual(c.pc_reentry_max_lead, 4)

    def test_funnel_has_reentry_counters(self):
        from ttr.agent.blitz.recovery import PcFunnel
        f = PcFunnel()
        for name in ("screen_attempt", "guaranteed_commit", "lead_pieces",
                     "reentry_complete", "reentry_bail"):
            self.assertEqual(getattr(f, name), 0)
        self.assertIn("guaranteed_commit", dict(f.items()))

    def test_commitment_state_has_lead_fields(self):
        from ttr.agent.blitz.recovery import _CommitmentState
        s = _CommitmentState()
        self.assertFalse(s.lead)
        self.assertEqual(s.lead_count, 0)
        self.assertFalse(s.reentry_in_progress)


class ReentryLeadTest(unittest.TestCase):
    def _real_locks(self):
        from ttr.agent.input_planner import cached_legal_locks
        from ttr.agent.cost import DEFAULT_HANDLING
        board = _pcable_board()
        locks = cached_legal_locks(board, allow_hold=True, handling=DEFAULT_HANDLING)
        return board, locks[0], locks[1], locks[2]

    def test_lead_emits_lead_lock_when_exact_unfound(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock
        board, l0, _l1, _l2 = self._real_locks()
        state = rec._CommitmentState(lead=True, lead_count=1, reentry_in_progress=True)
        config = rec.RecoveryConfig(pc_reentry_min_coverage=0.95)  # screen on
        with mock.patch.object(rec, "solve_rust_pc_bridge", return_value=None), \
                mock.patch.object(
                    rec, "rank_rust_pc_bridge_locks",
                    return_value=(_FakeCand(l0, 1.0),)):
            result = rec._default_pc_hook(board, config, state)
        self.assertEqual(result.source, "pc-reentry")
        self.assertIs(result.lock, l0)
        self.assertTrue(state.lead)
        self.assertEqual(state.lead_count, 2)
        self.assertEqual(state.funnel.lead_pieces, 1)

    def test_lead_hands_off_to_exact_finish(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock
        board, l0, l1, l2 = self._real_locks()

        class _Result:
            bridge_locks = (l0,)
            pc_locks = (l1, l2)

        state = rec._CommitmentState(lead=True, lead_count=1, reentry_in_progress=True)
        with mock.patch.object(rec, "solve_rust_pc_bridge", return_value=_Result()):
            result = rec._default_pc_hook(board, rec.RecoveryConfig(), state)
        self.assertEqual(result.source, "pc-reentry")
        self.assertIs(result.lock, l0)
        self.assertEqual(state.queued, (l1, l2))
        self.assertFalse(state.lead)
        self.assertTrue(state.reentry_in_progress)
        self.assertEqual(state.funnel.solve_success, 1)

    def test_lead_bails_at_max_lead(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock
        board, _l0, _l1, _l2 = self._real_locks()
        state = rec._CommitmentState(lead=True, lead_count=4, reentry_in_progress=True)
        config = rec.RecoveryConfig(pc_reentry_max_lead=4, pc_reentry_cooldown=3)
        with mock.patch.object(rec, "solve_rust_pc_bridge", return_value=None):
            result = rec._default_pc_hook(board, config, state)
        self.assertIsNone(result)
        self.assertFalse(state.lead)
        self.assertEqual(state.cooldown, 3)
        self.assertEqual(state.funnel.reentry_bail, 1)

    def test_lead_bails_when_coverage_drops(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock
        board, l0, _l1, _l2 = self._real_locks()
        state = rec._CommitmentState(lead=True, lead_count=1, reentry_in_progress=True)
        config = rec.RecoveryConfig(pc_reentry_cooldown=3)
        with mock.patch.object(rec, "solve_rust_pc_bridge", return_value=None), \
                mock.patch.object(
                    rec, "rank_rust_pc_bridge_locks",
                    return_value=(_FakeCand(l0, 0.4),)):
            result = rec._default_pc_hook(board, config, state)
        self.assertIsNone(result)
        self.assertFalse(state.lead)
        self.assertEqual(state.cooldown, 3)
        self.assertEqual(state.funnel.reentry_bail, 1)

    def test_at_empty_counts_reentry_completion(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock
        empty = Board(list(_PCABLE_QUEUE))
        state = rec._CommitmentState(reentry_in_progress=True)
        with mock.patch.object(rec, "choose_rust_pc_lock", return_value=None):
            rec._default_pc_hook(empty, rec.RecoveryConfig(), state)
        self.assertEqual(state.funnel.reentry_complete, 1)
        self.assertFalse(state.reentry_in_progress)


class ZombieCommitmentBailTest(unittest.TestCase):
    """When the committed-PC continuation can't continue, the commitment must be
    abandoned immediately (not zombie-retried every piece until max_locks)."""

    def _active_state(self):
        import ttr.agent.blitz.recovery as rec
        board = _pcable_board()  # non-empty, 1 lock in history, low + clean
        state = rec._CommitmentState(
            signature=(4,),
            max_locks=10,
            start_lock_count=len(board.lock_metadata),
            active=True,
        )
        return rec, board, state

    def test_continuation_none_bails_active(self):
        import unittest.mock as mock
        rec, board, state = self._active_state()
        config = rec.RecoveryConfig(pc_reentry_min_coverage=1.1)  # screen off
        with mock.patch.object(
            rec, "choose_rust_pc_continuation_lock", return_value=None
        ):
            result = rec._default_pc_hook(board, config, state)
        self.assertFalse(state.active)  # dead commitment abandoned, no zombie
        self.assertIsNone(result)

    def test_continuation_lock_keeps_active(self):
        import unittest.mock as mock
        rec, board, state = self._active_state()
        config = rec.RecoveryConfig(pc_reentry_min_coverage=1.1)
        follow = object()  # any non-None follow lock keeps the commitment alive
        with mock.patch.object(
            rec, "choose_rust_pc_continuation_lock", return_value=follow
        ):
            result = rec._default_pc_hook(board, config, state)
        self.assertTrue(state.active)
        self.assertIs(result, follow)


if __name__ == "__main__":
    unittest.main()
