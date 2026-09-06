from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields

from ..cost import DEFAULT_HANDLING, HandlingProfile, replay_inputs
from ..heuristic import max_height
from ..input_planner import LegalLock
from ..placer import grid_from_board_grid
from .pc_solver import PerfectClearPlan
from .value_eval import covered_cells
from .value_policy import ValueConfig, choose_value_lock
from .pc_feasibility import FeasibilityMode, pc_feasible, pc_funnel_levels
from .patterns import PcRoute, PcTransitionLibrary, _route_observation
from .route_exec import resolve_target, route_reaches_empty
from .rust_core import (
    DEFAULT_RUST_PC_SIGNATURES,
    choose_rust_pc_bridge_lock,
    choose_rust_pc_continuation_lock,
    choose_rust_pc_lock,
    rank_rust_pc_bridge_locks,
    solve_rust_pc_bridge,
)
from .visibility import VISIBLE_PREVIEW_PIECES, visible_blitz_state, visible_player_board


@dataclass(frozen=True)
class RecoveryLanding:
    """Cheap summary of the post-decision board, for stats and Phase 2."""

    hold: str | None
    bag_index: int


@dataclass(frozen=True)
class RecoveryDecision:
    lock: LegalLock
    source: str
    pc_plan: PerfectClearPlan | None
    landing: RecoveryLanding

    @property
    def inputs(self) -> tuple[str, ...]:
        return self.lock.input_sequence


@dataclass(frozen=True)
class _PcHookResult:
    """A PC-hook result that carries its own source label (e.g. re-entry)."""

    lock: object
    source: str
    pc_plan: object | None = None


@dataclass(frozen=True)
class RecoveryConfig:
    """Small, focused config for the recovery-setup policy.

    Deliberately ~12 fields, not the 60-field BlitzBotConfig soup.
    """

    preview_pieces: int = VISIBLE_PREVIEW_PIECES
    # PC budget (forwarded to the Rust PC primitives).
    pc_max_locks: int = 15
    pc_max_lines: int = 6
    pc_tail_limit: int = 60
    pc_candidate_limit: int = 32
    pc_max_states: int = 5_000
    pc_signatures: str = DEFAULT_RUST_PC_SIGNATURES
    pc_min_probability: float = 0.0
    pc_allow_exhausted: bool = True
    # Bridge budget.
    bridge_unseen_length: int = 5
    bridge_tail_limit: int | None = 16
    bridge_first_candidate_limit: int = 12
    bridge_max_locks: int = 3
    bridge_beam_width: int = 80
    bridge_candidate_limit: int = 24
    bridge_check_limit: int = 20
    bridge_check_min_depth: int = 1
    bridge_min_probability: float = 0.0
    # Fallback beam.
    fallback_depth: int = 1
    fallback_width: int = 40
    # Shared.
    allow_hold: bool = True
    handling: HandlingProfile = DEFAULT_HANDLING
    # Phase-2 seam: re-rank landings by value when set. Unused in Phase 1.
    value_fn: Callable[[RecoveryLanding], float] | None = None
    value_config: "ValueConfig | None" = None
    disable_pc: bool = False  # measurement aid: skip the PC primary path (stage a)
    pc_trigger_height: int = 6
    pc_trigger_max_covered: int = 0
    # The stage-2 completion gate's own covered-cell budget, deliberately not
    # pc_trigger_max_covered. That one is a whole-agent knob -- it also gates
    # the re-entry screen -- and moving it would put the value layer's proven
    # baseline at risk to fix something only the opener needs. It also cannot
    # be the right knob here: the PCO residue carries exactly one covered cell
    # BY CONSTRUCTION (the pocket under the S at (39, 3), mirrored at (39, 6)),
    # so a budget of zero is unsatisfiable for the only board this gate exists
    # to admit -- wrong at any threshold, not merely mis-tuned. Default 1 for
    # that pocket and nothing more.
    completion_trigger_max_covered: int = 1
    pc_reentry_bridge_locks: int = 2
    pc_reentry_max_states: int = 2_000
    pc_reentry_cooldown: int = 7
    pc_feasibility_mode: str = FeasibilityMode.PARITY_PIECECOUNT
    # >1.0 = PC re-entry screen OFF by default. The live belief-ranker screen is
    # non-viable (~10 min/call, phantom-prone coverage); the proven-best config is
    # the value layer with re-entry off. Set <=1.0 to enable the screen.
    pc_reentry_min_coverage: float = 1.1
    pc_reentry_unseen_length: int = 5
    pc_reentry_screen_tails: int = 24
    pc_reentry_max_lead: int = 4
    # Committed opener routes. None = disabled, which is today's behaviour.
    # A library here replaces the opener's per-piece belief re-search with
    # deterministic execution of a pre-computed, replay-validated route.
    opener_route_library: "PcTransitionLibrary | None" = None
    # Stage-2 completion routes, looked up once bag 2 is visible. The opener is
    # ten pieces but only seven are visible at the empty board, so the tail is
    # a separate library keyed to the setup's residue rather than to bag 1.
    # None = disabled, independently of opener_route_library: either stage can
    # run alone, and with both None nothing here changes.
    completion_route_library: "PcTransitionLibrary | None" = None
    # The chain: a SECOND perfect clear, from the empty board the opener just
    # made. Stage A places the four pieces bag 2 has left into a 16-cell
    # residue; stage B finishes it with six of bag 3.
    #
    # These cannot disturb the opener, and the reason is structural rather than
    # a matter of ordering. ``routes_for_board`` keys on the observation, which
    # carries the bag phase, and the four libraries do not overlap in it:
    #
    #     opener setup       phase 1, mask 0          12,500 routes
    #     chain stage A      phase 5, mask 0           7,167
    #     opener completion  phase 1, three residues  24,648
    #     chain stage B      phase 2, eleven shapes   44,944
    #
    # The two empty-board libraries are separated by phase (1 against 5) and
    # the two residue libraries by phase AND by mask, disjointly. So a lookup
    # that the opener answers cannot reach the chain and vice versa, whatever
    # order they are consulted in -- which is why opener_pc_rate is unmoved by
    # construction and not merely by measurement.
    #
    # None = disabled, independently of everything above. With both None no
    # line below this changes behaviour, and no counter is charged.
    chain_stage_a_library: "PcTransitionLibrary | None" = None
    chain_stage_b_library: "PcTransitionLibrary | None" = None


# Hook type aliases. score_state is the BlitzScoreState | None at decision time.
PcHook = Callable[[object, object], "object | None"]
BridgeHook = Callable[[object], "object | None"]
FallbackHook = Callable[[object, object], "object | None"]
LandingFn = Callable[[object], RecoveryLanding]


class RecoveryPolicy:
    """Stateful recovery-setup policy: PC -> bridge -> safe stack.

    Hooks are injectable for testing; ``None`` means "use the real default",
    wired in :meth:`with_defaults`. PC-chain commitment state lives in the
    ``_CommitmentState`` closed over by the default hooks (reset on all-clear /
    empty board); the policy object itself is otherwise stateless.
    """

    def __init__(
        self,
        *,
        config: RecoveryConfig | None = None,
        pc_hook: PcHook | None = None,
        bridge_hook: BridgeHook | None = None,
        fallback_hook: FallbackHook | None = None,
        landing_fn: LandingFn | None = None,
    ) -> None:
        self.config = config or RecoveryConfig()
        self._pc_hook = pc_hook
        self._bridge_hook = bridge_hook
        self._fallback_hook = fallback_hook
        self._landing_fn = landing_fn or _default_landing

    @classmethod
    def with_defaults(cls, config: RecoveryConfig | None = None) -> "RecoveryPolicy":
        config = config or RecoveryConfig()
        state = _CommitmentState()
        policy = cls(
            config=config,
            pc_hook=lambda board, score_state: _default_pc_hook(board, config, state),
            bridge_hook=None,
            fallback_hook=lambda board, score_state: _default_fallback_hook(
                board, config, score_state
            ),
            landing_fn=_default_landing,
        )
        policy._commitment_state = state
        return policy

    def choose(self, board, *, score_state) -> RecoveryDecision | None:
        # 1. Attempt a PC (boundary or committed continuation).
        if self._pc_hook is not None:
            pc = self._pc_hook(board, score_state)
            if pc is not None:
                return self._decision(
                    board, pc.lock, getattr(pc, "source", "pc"), _pc_plan(pc)
                )

        # 2. Else play one coverage-ranked bridge piece.
        if self._bridge_hook is not None:
            bridge = self._bridge_hook(board)
            if bridge is not None:
                source = f"bridge:{bridge.solved_tails}/{bridge.tested_tails}"
                return self._decision(board, bridge.lock, source, None)

        # 3. Else stack safely so we never top out.
        if self._fallback_hook is not None:
            lock = self._fallback_hook(board, score_state)
            if lock is not None:
                return self._decision(board, lock, "fallback", None)

        return None

    @property
    def pc_funnel(self) -> "PcFunnel":
        # Policies built without `with_defaults` (custom pc_hook) have no
        # commitment state; return an empty funnel so introspection is safe.
        state = getattr(self, "_commitment_state", None)
        return state.funnel if state is not None else PcFunnel()

    def _decision(self, board, lock, source, pc_plan) -> RecoveryDecision:
        # Summarize the landing (post-lock board) so the Phase-2 value_fn sees
        # the state the move produces. Fall back to the pre-decision board only
        # when the lock carries no board (test fakes).
        landing_board = getattr(lock, "board", None)
        if landing_board is None:
            landing_board = board
        return RecoveryDecision(
            lock=lock,
            source=source,
            pc_plan=pc_plan,
            landing=self._landing_fn(landing_board),
        )


def _pc_plan(pc):
    return getattr(pc, "pc_plan", None)


def _default_landing(board) -> RecoveryLanding:
    state = visible_blitz_state(board)
    return RecoveryLanding(hold=state.hold, bag_index=state.next_queue_bag_index)


@dataclass
class PcFunnel:
    """Per-game counters for the PC re-entry findability funnel."""

    gate_height_covered: int = 0
    gate_parity: int = 0
    gate_piececount: int = 0
    solve_attempt: int = 0
    solve_success: int = 0
    solve_fail: int = 0
    cooldown_skip: int = 0
    screen_attempt: int = 0
    guaranteed_commit: int = 0
    lead_pieces: int = 0
    reentry_complete: int = 0
    reentry_bail: int = 0
    # A library route was committed AND its first target emitted. Charged from
    # the single site both stages share (_commit_library_route), so a full
    # opener charges it twice: once for the six-lock setup, once for the
    # four-lock completion. A candidate rejected at commit time -- first target
    # will not resolve -- is not counted here; it lands in
    # route_miss_unresolvable instead.
    #
    # NOT A STAGE-1 RATE OVER A FULL GAME, despite being the counter
    # route_miss_setup's comment points at. Stage 1's lookup fires at EVERY
    # empty board, and next_queue_bag_index is `pieces_dealt % 7` -- a cycling
    # bag phase, not an "is this still the opener" flag -- so any mid-game
    # all-clear that lands at phase 1 with an empty hold commits a setup route
    # and charges this. Over a whole game it therefore carries the very
    # whole-game inversion the neighbouring comment exists to warn about: it
    # counts every bag-phase-1 all-clear commit, not the opener's.
    #
    # It is a stage-1 signal only as a yes/no (`route_commit > 0`) and only
    # inside an OPENER-SCOPED WINDOW. The 400-seed measurement read it soundly
    # because `--max-pieces 12` truncated every game to one opener; run the same
    # read over full games and it is meaningless.
    route_commit: int = 0
    # Targets emitted from a committed route, summed over every route and both
    # stages. A workload total, NOT a population: a route abandoned after two
    # targets contributes 2 and a six-lock setup that finished contributes 6, so
    # dividing by route_commit gives neither a route length nor a completion
    # rate.
    route_pieces: int = 0
    # A route was still committed when the board reached empty. Charged from
    # _default_pc_hook's empty-board branch, so it means "a route was in flight
    # at the all-clear" and NOT "the route ran out of targets": a route that
    # clears early, with targets to spare, charges this and is dropped so it
    # cannot drain the rest onto a fresh board.
    route_complete: int = 0
    # A LIVE route was abandoned mid-execution: the next target would not
    # resolve on the board, or the board did not advance the way the route
    # expected. NOT charged when a route merely runs out of targets, and NOT
    # charged for a commit-time rejection -- _commit_library_route saves and
    # restores this count around each candidate so a route that never emitted
    # cannot read as a mid-execution abandonment.
    #
    # route_commit != route_complete + route_bail, and the residual is not a
    # leak. A route that exhausts its targets on a NON-EMPTY board is dropped by
    # _emit_route's `route_index >= len(route.targets)` branch with no counter
    # at all -- and that drop is the legitimate stage-1 -> stage-2 handoff: the
    # six-lock setup finishes, the board is a residue rather than empty, and the
    # next piece's lookup keys a completion. The residual is therefore about the
    # number of setup routes that ran to their last target, plus at most one
    # route still in flight when the game ended. Read it as that, not as loss.
    route_bail: int = 0
    # Stage-1 and stage-2 misses are never summed: a stage-2 miss is the
    # PCO's genuine ~15% failure rate, while a stage-1 miss is a gap in the
    # setup library's ordering coverage. Different fixes, different counters.
    #
    # NOT AN OPENER METRIC. Charged once per lookup at EVERY empty board for
    # the whole game, and the opener's is only the first of them. A committed
    # opener that perfect-clears empties the board again, stage 1 is consulted
    # for bag 2, and that lookup misses like any other -- so the counter is
    # INVERTED on exactly the games where the opener worked. Measured over 400
    # seeds: charged 1 on all 126 seeds whose opener completed, and 0 on 26 of
    # the 27 seeds whose stage-1 route committed and then found no completion.
    # Reading "route_miss_setup >= 1" as "the opener had no route" gives the
    # wrong answer on every success. Derive the stage-1 signal from
    # `route_commit > 0` instead -- but only over an OPENER-SCOPED window, since
    # route_commit carries the same whole-game inversion for the same reason
    # (see it). The un-conditioned ratio of this counter to seeds is meaningless.
    route_miss_setup: int = 0
    # Split out of route_miss_setup, which conflated two causes demanding
    # opposite fixes. A setup miss is a coverage gap: the library holds no
    # route keyed to this observation, so generate more. This is the other
    # thing entirely -- the library DID hold a keyed, well-formed route and it
    # is not executable from this board. Reading a low completion rate needs
    # them apart, and this one always wants a look.
    #
    # Not executable means different things at the two stages, deliberately
    # merged because the response to both is the same -- go and look:
    #   stage 1: the first target would not resolve on the board the route was
    #     keyed to, which points at the coordinate bridge or the hold
    #     discipline;
    #   stage 2: the route would not replay all the way to an empty board.
    #     Since a library is validated at build time (route_exec.validate_routes
    #     raises unless every route empties its own start board), that usually
    #     means the live board is not the residue the route was keyed to -- e.g.
    #     stage 1 landed one lock short and left the queue reading like the
    #     residue anyway. A generator that emitted a bad route reads the same,
    #     and the two are told apart by whether stage 1 also reported clean.
    #
    # NOT latched, unlike route_miss_completion, and so NOT a population. The
    # stage-2 lookup re-fires every piece while the board stays PC-able -- by
    # design, since a later piece may match a completion this one does not --
    # so one mis-keyed residue is recharged at every lookup it survives. The
    # magnitude therefore measures how long a mis-keyed residue lasted, not
    # how many residues were mis-keyed. That is fine for a health signal and
    # wrong for a rate: read it yes/no, and never divide by it.
    #
    # Charging both to one counter costs a line of interpretation. Charging
    # the stage-2 case to nothing -- the shape this had briefly -- cost stage 2
    # its only executability signal: a systematically wrong residue would show
    # every counter at zero and read exactly like a stage that never ran.
    route_miss_unresolvable: int = 0
    # Stage-2 coverage gap: the completion library holds no route for the bag-2
    # ordering that turned up. This is the PCO's genuine ~15% failure rate and
    # is EXPECTED; a nonzero count here is not a bug report. Unlike the two
    # counters around it this one is a RATE, not a health signal, so it is
    # latched to one charge per residue (_CommitmentState.completion_missed):
    # the lookup re-fires every piece while the board stays PC-able, and an
    # unlatched charge would scale with how long the residue survives rather
    # than with how often the opener failed. Reading it as a rate is only
    # sound when route_miss_defective is 0 -- a lookup answered entirely by
    # malformed routes charges neither miss bucket, so a broken library makes
    # this read a false zero, which is worse than reading high. Assert
    # route_miss_defective == 0 before computing any rate from this.
    #
    # Latched per residue, but "residue" here means any board the completion
    # gate admitted -- NOT only the board an opener route left. The lookup runs
    # for the whole game, so ordinary fallback stacking that happens to be low,
    # feasible and clean enough charges it too. Measured over 400 seeds: 234 of
    # the 247 seeds whose stage-1 lookup MISSED still charged this counter, and
    # they never had a residue at all. It is a valid stage-2 rate only over the
    # seeds where a setup route actually committed, i.e. conditioned on
    # route_commit; over the whole population it measures the shape of the
    # fallback's stacks and nothing about the opener.
    route_miss_completion: int = 0
    # The stage-2 gate refused the board, so the library was never consulted.
    # Without this the refusal is invisible: the gate short-circuits ahead of
    # _commit_library_route, so neither miss bucket is charged and a complete,
    # correctly keyed library reads exactly like a stage that was never
    # switched on -- the same false zero the counters around it exist to
    # prevent, arriving through a different door.
    #
    # Charged ONLY when the covered-cell budget is what refused a board that
    # every other clause admitted. A tall or infeasible stack is not a gate
    # refusal, it is simply not a residue, and charging those would fire on
    # most pieces of most games -- leaving the counter nonzero everywhere and
    # diagnostic nowhere.
    #
    # Like route_miss_defective and unlike route_miss_completion this is
    # recharged per piece rather than latched, so the total reads as
    # (pieces the gate refused) and NOT as a count of distinct residues.
    # Read it yes/no, never as a population.
    #
    # Nonzero is NOT by itself a misconfiguration, and in live play nonzero is
    # the NORMAL reading. Any low, parity-feasible board carrying more covered
    # cells than completion_trigger_max_covered charges this while a completion
    # library is configured, and ordinary mid-game stacking produces such boards
    # constantly. Measured over 400 seeds of real play: charged on 27% of them,
    # every single time against a shallow fallback stack (covered 2-7, height
    # 3-6, occupied 16-36) and NOT ONCE against a board that was a residue --
    # the PCO residue is covered=1, height=4, occupied=24. So this does not read
    # "a residue was turned away"; it reads "the budget refused something",
    # which is usually just the gate working on a stack.
    #
    # It is evidence only against a symptom: if setup routes commit and then
    # never complete, a nonzero count here is worth checking against the boards
    # that charged it, because one of them may be the residue.
    route_miss_gated: int = 0
    # Neither a coverage gap nor a replay failure: the library handed back a
    # malformed route -- no start_observation (filed under _unkeyed) or no
    # targets. Within one lookup this counts per defective route rather than
    # once for the lookup, because generation bugs are per-route: one sharing a
    # lookup with a usable route must still be visible. It is NOT a count of
    # distinct broken entries. _unkeyed comes back from EVERY lookup, so one
    # malformed route is recharged at each one and the total reads as
    # (defective entries seen) x (lookups that saw them) -- a library with a
    # single unkeyed route scores 40 over 40 lookups. Read it as a yes/no
    # signal on library health, never as a population. Never merged into
    # route_miss_setup -- a setup miss is expected, this never is, and merged,
    # a library that generated wrong would be indistinguishable from no library
    # at all.
    route_miss_defective: int = 0

    def items(self) -> tuple[tuple[str, int], ...]:
        # Declaration order keeps the funnel readable in logs (gate -> solve).
        return tuple((f.name, getattr(self, f.name)) for f in fields(self))


@dataclass
class _CommitmentState:
    signature: tuple[int, ...] = ()
    max_locks: int = 0
    start_lock_count: int = 0
    active: bool = False
    queued: tuple = ()
    cooldown: int = 0
    lead: bool = False
    lead_count: int = 0
    # True from re-entry commit/lead through the deterministic queue drain;
    # cleared only at board-empty (counts a completion) or on bail.
    reentry_in_progress: bool = False
    # Opt-in committed-route drain; None means no route is committed and
    # every existing code path behaves exactly as before.
    route: PcRoute | None = None
    route_index: int = 0
    # len(board.lock_history) the next call is expected to see. The index
    # advances at emit, but a caller may discard the decision, so the board
    # is cross-checked rather than trusted. None = nothing emitted yet.
    route_lock_count: int | None = None
    # True once this residue has been charged a stage-2 coverage gap. The
    # lookup itself is deliberately NOT latched -- a later piece may still
    # match a completion the current one does not -- only the charge is, so
    # route_miss_completion counts residues that went uncompleted rather than
    # pieces that happened to be played while one did.
    completion_missed: bool = False
    funnel: PcFunnel = field(default_factory=PcFunnel)


def _occupied_cell_count(board) -> int:
    from .pc_solver import occupied_cell_count

    return occupied_cell_count(visible_player_board(board))


def _available_pieces(config: RecoveryConfig) -> int:
    return config.preview_pieces + 1 + (1 if config.allow_hold else 0)


def _grid_occupied(grid) -> int:
    return sum(1 for row in grid for cell in row if cell)


def _visible_grid(board, config: RecoveryConfig):
    visible = visible_player_board(board, preview_pieces=config.preview_pieces)
    return grid_from_board_grid(visible.grid)


def _grid_is_low_and_feasible(grid, config: RecoveryConfig) -> bool:
    """Every PC-able clause except the covered-cell budget.

    Split out so a caller with its own budget can tell "this board is no kind of
    residue" from "this board is a residue my budget refused". Those want
    opposite reactions and only the second is worth reporting.
    """
    height = max_height(grid)
    if height > config.pc_trigger_height:
        return False
    return pc_feasible(
        _grid_occupied(grid),
        height,
        _available_pieces(config),
        config.pc_feasibility_mode,
    )


def _grid_is_pc_able(grid, config: RecoveryConfig) -> bool:
    """Cheap pre-filter: low + clean AND parity/piece-count feasible."""
    # Height and feasibility first: they are arithmetic on numbers already to
    # hand, where covered_cells walks the grid. A tall board -- the common case
    # by far -- should not pay for the scan.
    return (
        _grid_is_low_and_feasible(grid, config)
        and covered_cells(grid) <= config.pc_trigger_max_covered
    )


def _board_is_pc_able(board, config: RecoveryConfig) -> bool:
    return _grid_is_pc_able(_visible_grid(board, config), config)


def _board_admits_completion_lookup(
    board, config: RecoveryConfig
) -> tuple[bool, bool]:
    """Stage-2 gate: return ``(admit, refused_by_covered_budget)``.

    The second flag is the reportable case and is true only when every clause
    but the covered-cell budget admitted the board -- a residue the budget
    turned away. A board that fails height or feasibility is refused with both
    flags false, because nothing is wrong there: it is a stack, not a residue.
    """
    grid = _visible_grid(board, config)
    if not _grid_is_low_and_feasible(grid, config):
        return False, False
    if covered_cells(grid) > config.completion_trigger_max_covered:
        return False, True
    return True, False


def _emit_queued(board, state, config: RecoveryConfig):
    """Emit the next committed re-entry lock, or drop a stale plan and return None."""
    lock = state.queued[0]
    probe = replay_inputs(board, lock.input_sequence, handling=config.handling)
    if len(probe.lock_history) <= len(board.lock_history):
        state.queued = ()  # stale plan; drop the whole commitment
        return None
    state.queued = state.queued[1:]
    return _PcHookResult(lock=lock, source="pc-reentry")


def _emit_route(board, state, config: RecoveryConfig):
    """Emit the next target of a committed route, or abandon the route.

    Targets are resolved against the live board each piece: the route stores
    landings, not input sequences, so a *target* cannot go stale the way an
    input sequence does. The *index* can: it advances at emit, and a caller is
    free to discard the decision, which would leave the next call resolving
    ``targets[i + 1]`` against a board that still owes ``targets[i]``. The
    expected lock count is therefore recorded alongside the index and checked
    on the way back in, so a discarded decision is detected outright instead of
    being caught only when the next target happens to name an unavailable
    piece. A target the board will not admit -- like a board that did not
    advance -- means the route is no longer executable, and the commitment is
    dropped immediately rather than retried per piece.
    """
    route = state.route
    if route is None:
        return None
    if (
        state.route_lock_count is not None
        and len(board.lock_history) != state.route_lock_count
    ):
        # The previous emission was never applied (or the board was rebuilt):
        # every remaining index is misaligned, so bail instead of drifting.
        _drop_route(state, bail=True)
        return None
    if state.route_index >= len(route.targets):
        _drop_route(state)
        return None
    target = route.targets[state.route_index]
    lock = resolve_target(
        board,
        target,
        allow_hold=config.allow_hold,
        handling=config.handling,
    )
    if lock is None:
        _drop_route(state, bail=True)
        return None
    state.route_index += 1
    state.route_lock_count = len(lock.board.lock_history)
    state.funnel.route_pieces += 1
    return _PcHookResult(lock=lock, source="pc-route")


def _drop_route(state, *, bail: bool = False) -> None:
    """Clear the route commitment. Exhaustion is not a bail and is not counted."""
    state.route = None
    state.route_index = 0
    state.route_lock_count = None
    if bail:
        state.funnel.route_bail += 1


def _commit_route(state, route: PcRoute) -> None:
    """Commit ``route`` as the active commitment, from its first target.

    All three fields move together on purpose. ``route_lock_count`` is an
    expectation about the *previous* route's last emit; left behind, it reads
    as a board that failed to advance and bails the new route's first piece.
    """
    state.route = route
    state.route_index = 0
    state.route_lock_count = None


def _commit_library_route(
    board,
    state: _CommitmentState,
    config: RecoveryConfig,
    library: "PcTransitionLibrary",
    *,
    require_all_clear: bool = False,
):
    """Commit the first route ``library`` holds for ``board`` that replays on it.

    Both opener stages consult a library exactly this way. The two miss causes
    charged here mean the same thing at either stage -- a defective route is a
    generator bug wherever it appears, and a keyed route that will not replay
    is a correctness bug wherever it appears. A coverage gap does NOT: it is
    "generate more openers" at stage 1 and "nothing to fix" at stage 2, so it
    is reported back rather than charged, and each caller names its own field.

    ``require_all_clear`` additionally demands that a candidate replay all the
    way to an empty board before it is committed -- but only for a candidate
    that carries no ``start_mask``. Stage 2 needed it when ``PcRoute`` had no
    board key: ``routes_for_observation`` matches on the queue alone, so a
    board that merely shares an observation with the residue reached a route
    built for a different board, and since committing validates only
    ``targets[0]`` it would place a piece or two and then bail. A mask-keyed
    route has already been matched on the board's own cells by
    ``routes_for_board``, so replaying it to empty would re-establish something
    already known, at the cost of a board per candidate per lookup.

    The narrower rule is also the more correct one. "Replays to empty" is a
    proxy for "is the route for this board", and the proxy is wrong in one
    direction that matters: a route that is *not* supposed to empty the board
    on its own -- an intermediate stage -- fails it while being exactly the
    right route. Identity by mask admits those; identity by all-clear cannot.

    A candidate the check rejects is charged to ``route_miss_unresolvable``,
    the same counter a stage-1 route that will not resolve gets: both say the
    library had something keyed here and it does not run. Stage 1 must NOT use
    the check -- a setup route is six of the opener's ten pieces and leaves a
    residue by design.

    Returns ``(emitted, coverage_gap)``. ``emitted`` is the committed route's
    first lock or ``None``; ``coverage_gap`` is True only when the library held
    nothing at all for this observation. ``state`` is left clean either way, so
    the caller can fall through to its own search.
    """
    # By board, not by observation: the queue key cannot tell two residues
    # apart, and the mask can. Routes with no mask are returned regardless, so
    # a library that predates the field selects exactly as it used to.
    candidates = library.routes_for_board(board)
    # Drop the malformed ones. An unkeyed route is filed under
    # PcTransitionLibrary._unkeyed and returned for EVERY lookup, so committing
    # one would run a route against boards it was never built for; a generated
    # route carrying no start_observation is a generator bug, not a wildcard. A
    # route with no targets is the same class of defect.
    keyed = tuple(
        candidate
        for candidate in candidates
        if candidate.targets and candidate.start_observation is not None
    )
    # Counted per route and independently of what the lookup goes on to do: a
    # defective route that shares a lookup with a usable one is exactly the
    # case the counter exists for, and it would be silent if the tally hung off
    # the lookup's outcome.
    state.funnel.route_miss_defective += len(candidates) - len(keyed)
    # A library is validated at build time (route_exec.validate_routes raises
    # unless every route empties its own start board), so a route that will not
    # reach empty HERE is usually the right route for a different board rather
    # than a broken one. It is not a coverage gap either way, and it is charged
    # to route_miss_unresolvable below -- see that field for why both readings
    # share one counter.
    # Lazy on purpose: replaying a route to empty is not free, and the loop
    # below stops at the first candidate that commits. Safe to leave as a
    # one-shot generator only because nothing downstream re-iterates it --
    # the tail branch tests `keyed`, not this.
    runnable = (
        (
            candidate
            for candidate in keyed
            if candidate.start_mask is not None
            or route_reaches_empty(
                board,
                candidate,
                allow_hold=config.allow_hold,
                handling=config.handling,
            )
        )
        if require_all_clear
        else keyed
    )
    for candidate in runnable:
        # A candidate whose first target will not resolve was never really
        # committed, so it must not read as a mid-execution abandonment.
        # route_bail has to keep meaning "a live route was abandoned" for the
        # funnel to separate that from a commit-time rejection, so the bail
        # _emit_route charges here is restored, and the single
        # route_miss_unresolvable below stands for the rejected lookup.
        bails = state.funnel.route_bail
        _commit_route(state, candidate)
        emitted = _emit_route(board, state, config)
        if emitted is not None:
            state.funnel.route_commit += 1
            return emitted, False
        state.funnel.route_bail = bails
    # _emit_route has already dropped any candidate that failed to resolve, so
    # the state is clean. Which counter records the miss depends on why it
    # missed.
    if keyed:
        # A keyed, well-formed route existed and none of them turned out to be
        # executable from this board -- either rejected by the all-clear filter
        # above, or accepted by it and then unable to emit. Deliberately keyed
        # off `keyed` and not `runnable`: with require_all_clear on, everything
        # in `runnable` has already replayed, so a `runnable` test could never
        # fire at stage 2 and the filter would silently swallow the one signal
        # stage 2 has that its residue is not the one the library expects.
        state.funnel.route_miss_unresolvable += 1
    elif not candidates:
        # Nothing keyed to this observation at all: a coverage gap. The caller
        # names the counter, because the two stages disagree about what it means.
        return None, True
    # Otherwise every candidate was defective, already charged above; that is
    # neither a coverage gap nor an executability failure and must inflate
    # neither.
    return None, False


def _rank_reentry(board, config: RecoveryConfig):
    """Sampled belief screen; return the best candidate iff it clears the
    coverage threshold (a near-guaranteed re-entry), else None."""
    if config.pc_reentry_min_coverage > 1.0:
        return None  # unreachable threshold = feature off; skip the costly ranker
    candidates = rank_rust_pc_bridge_locks(
        board,
        unseen_length=config.pc_reentry_unseen_length,
        continuation_limit=config.pc_reentry_screen_tails,
        first_candidate_limit=config.bridge_first_candidate_limit,
        max_bridge_locks=config.pc_reentry_bridge_locks,
        bridge_beam_width=config.bridge_beam_width,
        bridge_candidate_limit=config.bridge_candidate_limit,
        bridge_check_limit=config.bridge_check_limit,
        bridge_check_min_depth=config.bridge_check_min_depth,
        preview_pieces=config.preview_pieces,
        pc_max_locks=config.pc_max_locks,
        pc_max_lines=config.pc_max_lines,
        pc_candidate_limit=config.pc_candidate_limit,
        pc_max_states=config.pc_reentry_max_states,
        signatures=config.pc_signatures,
        allow_hold=config.allow_hold,
        handling=config.handling,
    )
    if not candidates:
        return None
    best = candidates[0]
    if best.solved_probability < config.pc_reentry_min_coverage:
        return None
    return best


def _solve_reentry_finish(board, config: RecoveryConfig):
    """The deterministic exact bridge+PC finish (same budget as before)."""
    return solve_rust_pc_bridge(
        board,
        max_bridge_locks=config.pc_reentry_bridge_locks,
        bridge_beam_width=config.bridge_beam_width,
        bridge_candidate_limit=config.bridge_candidate_limit,
        bridge_check_limit=config.bridge_check_limit,
        bridge_check_min_depth=config.bridge_check_min_depth,
        preview_pieces=config.preview_pieces,
        pc_max_locks=config.pc_max_locks,
        pc_max_lines=config.pc_max_lines,
        pc_candidate_limit=config.pc_candidate_limit,
        pc_max_states=config.pc_reentry_max_states,
        signatures=config.pc_signatures,
        allow_hold=config.allow_hold,
        handling=config.handling,
    )


def _bail_lead(state: _CommitmentState, config: RecoveryConfig) -> None:
    state.lead = False
    state.lead_count = 0
    state.reentry_in_progress = False
    state.funnel.reentry_bail += 1
    state.cooldown = config.pc_reentry_cooldown


def _continue_lead(board, config: RecoveryConfig, state: _CommitmentState):
    """Phase A: try the exact finish; else re-rank and emit a guaranteed lead
    lock; else bail to value play."""
    funnel = state.funnel
    funnel.solve_attempt += 1
    result = _solve_reentry_finish(board, config)
    if result is not None:
        funnel.solve_success += 1
        state.lead = False
        state.lead_count = 0
        state.queued = tuple(result.bridge_locks) + tuple(result.pc_locks)
        emitted = _emit_queued(board, state, config)
        if emitted is not None:
            return emitted
        # Solved, but the first lock went stale on replay (rare): drop and cool
        # down WITHOUT counting a bail — the solve itself succeeded.
        state.reentry_in_progress = False
        state.cooldown = config.pc_reentry_cooldown
        return None
    funnel.solve_fail += 1
    if state.lead_count >= config.pc_reentry_max_lead or not _board_is_pc_able(board, config):
        _bail_lead(state, config)
        return None
    best = _rank_reentry(board, config)
    if best is None:
        _bail_lead(state, config)
        return None
    state.lead_count += 1
    funnel.lead_pieces += 1
    return _PcHookResult(lock=best.lock, source="pc-reentry")


def _default_pc_hook(board, config: RecoveryConfig, state: _CommitmentState):
    if config.disable_pc:
        return None
    at_empty = _occupied_cell_count(board) == 0
    if at_empty:
        if state.reentry_in_progress:
            state.funnel.reentry_complete += 1
        state.active = False
        state.queued = ()
        state.cooldown = 0
        state.lead = False
        state.lead_count = 0
        state.reentry_in_progress = False
        # A route that reaches empty early (an unplanned PC mid-route) must
        # not keep draining its remaining targets onto a fresh board.
        if state.route is not None:
            state.funnel.route_complete += 1
        # Not an inline clear: the commitment is three fields today and the
        # recommended follow-up (a board or mask key on PcRoute) makes it four.
        # _drop_route(state) with bail=False sets exactly these three and
        # charges nothing, so this is behaviourally identical and stays that way
        # when the commitment grows.
        _drop_route(state)
        # The residue is gone, so the next one may charge again. This also
        # covers a stage-1 commit, which can only happen from right here.
        state.completion_missed = False
    # Drain an in-flight commitment first: a committed route outranks every
    # search below it, which is the whole point of committing.
    if state.route is not None:
        emitted = _emit_route(board, state, config)
        if emitted is not None:
            return emitted
    if state.queued:
        emitted = _emit_queued(board, state, config)
        if emitted is not None:
            return emitted
        state.reentry_in_progress = False
    # Continue an in-progress committed PC chain.
    if state.active:
        remaining = _remaining_target(board, state)
        if remaining is None:
            state.active = False
        else:
            remaining_signature, remaining_locks = remaining
            follow = choose_rust_pc_continuation_lock(
                board,
                remaining_signature=remaining_signature,
                remaining_locks=remaining_locks,
                preview_pieces=config.preview_pieces,
                tail_limit=config.pc_tail_limit,
                candidate_limit=config.pc_candidate_limit,
                max_states=config.pc_max_states,
                min_probability=config.pc_min_probability,
                allow_exhausted=config.pc_allow_exhausted,
                allow_hold=config.allow_hold,
                handling=config.handling,
            )
            if follow is not None:
                return follow
            # The continuation can't continue the committed PC; abandon the
            # commitment now instead of zombie-retrying the (expensive) solve
            # every piece until max_locks mechanically exhausts.
            state.active = False
    # Stage 1: at the empty board, prefer a pre-computed opener route over the
    # per-piece re-search below. Strictly opt-in: no library, no change.
    if at_empty and config.opener_route_library is not None:
        emitted, coverage_gap = _commit_library_route(
            board,
            state,
            config,
            config.opener_route_library,
        )
        if emitted is not None:
            return emitted
        if coverage_gap:
            state.funnel.route_miss_setup += 1
        # Nothing committed; fall through to the existing search.
    # Chain stage A: the same slot, one bag later. Consulted after the opener
    # rather than before it only for readability -- the phase keys make them
    # mutually exclusive, so the order cannot matter.
    #
    # No require_all_clear, for the reason a setup route does not use it
    # either: stage A leaves a residue BY DESIGN, and "replays to empty" would
    # reject exactly the routes that are correct. Its routes are mask-keyed and
    # depth-3 keyed, so identity is already established by the lookup.
    #
    # A coverage gap here is charged to nothing. Stage 1's gap means "generate
    # more openers"; the chain's means "this landing has no shape in the
    # curated ten", which is a known 3.5% of landings and not a fault.
    if at_empty and config.chain_stage_a_library is not None:
        emitted, _coverage_gap = _commit_library_route(
            board,
            state,
            config,
            config.chain_stage_a_library,
        )
        if emitted is not None:
            return emitted
    # Stage 2: the setup route has run out (exhausting drops it, so state.route
    # is None again) and the board now carries its residue with bag 2 finally
    # visible. Where that boundary falls is the setup route's own length and
    # nothing else -- the hold-I PCO places six here and a variant that does
    # not hold its I places seven, so a lock index would be wrong for one of
    # them. The gate keeps the lookup at the residue: without it this would
    # re-key the library on every piece for the rest of the game. It is the
    # completion gate, NOT _board_is_pc_able -- see
    # RecoveryConfig.completion_trigger_max_covered for why the shared budget
    # cannot serve here -- and a board it turns away is reported rather than
    # dropped silently.
    if (
        not at_empty
        and state.route is None
        and (
            config.completion_route_library is not None
            or config.chain_stage_b_library is not None
        )
    ):
        admit, refused_by_budget = _board_admits_completion_lookup(board, config)
        if refused_by_budget:
            state.funnel.route_miss_gated += 1
    else:
        admit = False
    if admit:
        emitted, coverage_gap = _commit_library_route(
            board,
            state,
            config,
            config.completion_route_library,
            require_all_clear=True,
        )
        if emitted is not None:
            state.completion_missed = False
            return emitted
        if coverage_gap and not state.completion_missed:
            # Once per residue, not once per piece: nothing below clears the
            # board or the commitment, so an unlatched charge would repeat
            # every piece until the stack outgrew pc_trigger_height, and the
            # count would measure the stack, not the opener.
            state.funnel.route_miss_completion += 1
            state.completion_missed = True
    # Chain stage B: the same gate and the same slot. Reached only when the
    # completion library above committed nothing, which for a chain residue is
    # every time -- its three masks and this one's eleven are disjoint sets.
    #
    # require_all_clear, as stage 2 uses it: stage B does empty the board, and
    # the check costs nothing here because every route carries a start_mask and
    # the mask short-circuits it.
    if admit and config.chain_stage_b_library is not None:
        emitted, _coverage_gap = _commit_library_route(
            board,
            state,
            config,
            config.chain_stage_b_library,
            require_all_clear=True,
        )
        if emitted is not None:
            return emitted
    if at_empty:
        choice = choose_rust_pc_lock(
            board,
            preview_pieces=config.preview_pieces,
            max_locks=config.pc_max_locks,
            max_lines=config.pc_max_lines,
            tail_limit=config.pc_tail_limit,
            candidate_limit=config.pc_candidate_limit,
            max_states=config.pc_max_states,
            signatures=config.pc_signatures,
            min_probability=config.pc_min_probability,
            allow_exhausted=config.pc_allow_exhausted,
            allow_hold=config.allow_hold,
            handling=config.handling,
        )
        if choice is None:
            return None
        signature = _parse_signature(choice.candidate.signature)
        if signature:
            state.signature = signature
            state.max_locks = choice.candidate.goal_locks
            state.start_lock_count = len(board.lock_metadata)
            state.active = True
        return choice

    # Phase A: continue an in-progress belief-guaranteed re-entry. Note the
    # stage-2 block above sits ahead of this and would preempt a lead already
    # under way; unreachable in the opener scenario, where a completion route
    # commits long before any re-entry screen has run.
    if state.lead:
        return _continue_lead(board, config, state)

    # Non-empty: SCREEN for a belief-guaranteed re-entry when PC-able + off cooldown.
    grid = _visible_grid(board, config)
    funnel = state.funnel
    occ = _grid_occupied(grid)
    height = max_height(grid)
    avail = _available_pieces(config)
    height_covered_ok = (
        height <= config.pc_trigger_height
        and covered_cells(grid) <= config.pc_trigger_max_covered
    )
    if height_covered_ok:
        funnel.gate_height_covered += 1
        parity_ok, piececount_ok = pc_funnel_levels(occ, height, avail)
        if parity_ok:
            funnel.gate_parity += 1
        if piececount_ok:
            funnel.gate_piececount += 1
    gate = height_covered_ok and pc_feasible(occ, height, avail, config.pc_feasibility_mode)
    if gate and state.cooldown == 0:
        funnel.screen_attempt += 1
        best = _rank_reentry(board, config)
        if best is not None:
            funnel.guaranteed_commit += 1
            funnel.lead_pieces += 1
            state.lead = True
            state.lead_count = 1  # 1-indexed: this screen emit is lead piece 1
            state.reentry_in_progress = True
            return _PcHookResult(lock=best.lock, source="pc-reentry")
        state.cooldown = config.pc_reentry_cooldown
        return None
    elif gate and state.cooldown > 0:
        funnel.cooldown_skip += 1
    if state.cooldown > 0:
        state.cooldown -= 1
    return None


def _default_bridge_hook(board, config: RecoveryConfig):
    return choose_rust_pc_bridge_lock(
        board,
        unseen_length=config.bridge_unseen_length,
        continuation_limit=config.bridge_tail_limit,
        first_candidate_limit=config.bridge_first_candidate_limit,
        min_probability=config.bridge_min_probability,
        max_bridge_locks=config.bridge_max_locks,
        bridge_beam_width=config.bridge_beam_width,
        bridge_candidate_limit=config.bridge_candidate_limit,
        bridge_check_limit=config.bridge_check_limit,
        bridge_check_min_depth=config.bridge_check_min_depth,
        preview_pieces=config.preview_pieces,
        pc_max_locks=config.pc_max_locks,
        pc_max_lines=config.pc_max_lines,
        pc_candidate_limit=config.pc_candidate_limit,
        pc_max_states=config.pc_max_states,
        signatures=config.pc_signatures,
        allow_hold=config.allow_hold,
        handling=config.handling,
    )


def _default_fallback_hook(board, config: RecoveryConfig, score_state):
    value_config = config.value_config or ValueConfig(
        allow_hold=config.allow_hold, handling=config.handling
    )
    return choose_value_lock(board, score_state=score_state, config=value_config)


def _parse_signature(value: str) -> tuple[int, ...]:
    if not value or value == "any":
        return ()
    return tuple(int(part) for part in value.split("+") if part)


def _remaining_target(board, state: _CommitmentState):
    locks = board.lock_metadata[state.start_lock_count:]
    if len(locks) >= state.max_locks:
        return None
    signature_index = 0
    for metadata in locks:
        if metadata.lines_cleared <= 0:
            continue
        if (
            signature_index >= len(state.signature)
            or metadata.lines_cleared != state.signature[signature_index]
        ):
            return None
        signature_index += 1
    remaining_signature = state.signature[signature_index:]
    remaining_locks = state.max_locks - len(locks)
    if not remaining_signature or remaining_locks <= 0:
        return None
    return remaining_signature, remaining_locks
