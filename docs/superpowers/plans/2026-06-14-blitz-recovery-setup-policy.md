# BLITZ Recovery-Setup Looping Policy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Package today's implicit "PC-if-available, else bridge back to a PC, else stack safely" behavior into a clean, tested `recovery.py` policy unit, and measure its average real BLITZ score over 10–15 seeds against the `data/blitz` replay distribution.

**Architecture:** A new focused module `ttr/agent/blitz/recovery.py` owns one decision (`RecoveryPolicy.choose`) with fixed precedence PC → bridge → safe-stack, built on **injectable solver hooks** (default to the real Rust primitives) so the precedence logic is unit-testable without paying the cargo-subprocess cost, and so Phase 2's value function has an obvious seam. `BlitzBot` gains a thin optional delegation to a `RecoveryPolicy`. The evaluation harness extends the existing `ttr/agent/blitz/benchmark.py`.

**Tech Stack:** Python 3 (stdlib `dataclasses`, `statistics`), existing `ttr` board/score/replay machinery, Rust PC solver via `ttr/agent/blitz/rust_core.py` subprocess calls. Tests run with `py -3 -m unittest` (no pytest).

> **Commit policy (IMPORTANT):** The `ttr/agent/blitz/` module is intentionally **untracked WIP** per the project owner. The `git commit` steps below stage `recovery.py`, `runner.py`, `benchmark.py`, and the new test files as a convenience for TDD checkpointing, **but before running any commit step, confirm with the user whether blitz-module files should actually be committed or kept as local untracked WIP.** If keeping them untracked, treat each "Commit" step as "checkpoint locally / skip" and do not `git add` the blitz files. The `tests/` files and `docs/` are safe to commit.

---

## Background facts the implementer needs

- **Run a full game / score it:** `ttr/agent/blitz/runner.py` has `BlitzSession` (drives placements, scores via `score_lock_metadata`, frame limit `BLITZ_FRAMES = 120*60 = 7200`). The score model is `ttr/agent/blitz_score.py`; level multiplier grows with total lines, a PC's value is dominated by `all_clear_bonus = 3500*level` + the quad, and 0-line bridge locks score ~nothing.
- **PC primitives (in `rust_core.py`):**
  - `choose_rust_pc_lock(board, *, preview_pieces, max_locks, max_lines, tail_limit, candidate_limit, max_states, signatures, min_probability, allow_exhausted, allow_hold, handling)` → `RustPcLockChoice | None` with `.lock: LegalLock` and `.candidate` (`.signature: str`, `.successes: int`, `.tested: int`, `.goal_locks: int`).
  - `choose_rust_pc_continuation_lock(board, *, remaining_signature, remaining_locks, …)` → object with `.lock` and `.candidate` (same shape), or `None`.
  - `DEFAULT_RUST_PC_SIGNATURES` constant.
- **Bridge primitive:** `choose_rust_pc_bridge_lock(board, *, unseen_length, continuation_limit, first_candidate_limit, min_probability, max_bridge_locks, bridge_beam_width, bridge_candidate_limit, bridge_check_limit, bridge_check_min_depth, preview_pieces, pc_max_locks, pc_max_lines, pc_candidate_limit, pc_max_states, signatures, allow_hold, handling)` → `RustPcBridgeCoverageCandidate | None` with `.lock: LegalLock`, `.solved_tails: int`, `.tested_tails: int`, `.solved_probability: float`.
- **Safe-stack fallback:** `from .fast import choose_fast_blitz_lock` → `choose_fast_blitz_lock(visible, *, score_state, allow_hold, handling)`; `from ..search import beam_search_40l_any` → `beam_search_40l_any(visible, *, depth, width, allow_hold, handling)`. Both take a *visible player board* from `visible_player_board(board, preview_pieces=...)` and return a `LegalLock | None`.
- **Visible state:** `from .visibility import VISIBLE_PREVIEW_PIECES, visible_blitz_state, visible_player_board`. `visible_blitz_state(board, preview_pieces=...)` returns an object with `.current`, `.hold`, `.preview`, `.next_queue_bag_index`.
- **Commitment discipline reference:** `BlitzBot` in `runner.py` (the `active_rust_pc` / `_RustPcCommitment` / `_remaining_rust_pc_target` pattern, lines ~419–502) — we mirror its PC-commit-then-continue then reset-on-all-clear behavior, but in the new module.
- **Replay parser:** `from ttr.replay import load_ttr` → `Replay` with `.seed: int`, `.score: int`, `.level: int`.
- **Existing benchmark stat machinery (reuse):** `ttr/agent/blitz/benchmark.py` has `BlitzSeedEvaluation`, `BlitzBenchmarkSummary` (score mean/median/min/max, `average_all_clears`, `source_counts`, `count_scores_at_least`), `_source_bucket`, `_milliseconds`, `_percentile`.
- **Lock replay + scoring for a custom driver:** `from ..cost import replay_inputs`, `from ..blitz_score import BlitzScoreState, score_lock_metadata`. A driver applies `replay_inputs(board, lock.input_sequence, handling=...)`, reads `next_board.lock_metadata[-1]`, scores with `score_lock_metadata(score_state, metadata, frames=lock.frames)`.

---

## File Structure

- **Create `ttr/agent/blitz/recovery.py`** — `RecoveryConfig`, `RecoveryDecision`, `RecoveryLanding`, `RecoveryPolicy`. Single responsibility: the recovery-setup decision (PC → bridge → safe-stack) with injectable hooks. ~200 lines.
- **Modify `ttr/agent/blitz/runner.py`** — add an optional `recovery_policy` parameter to `BlitzBot` that, when set, makes `choose` delegate to it first. ~15 lines, no other behavior touched.
- **Modify `ttr/agent/blitz/benchmark.py`** — add `load_replay_baseline`, `ReplayBaseline`, `RecoverySeedEvaluation`, `RecoveryBenchmarkSummary` (extended sustain stats), `evaluate_recovery_seed`, `run_recovery_benchmark`, and a `format_recovery_report` helper.
- **Create `tests/test_blitz_recovery.py`** — unit tests for the policy precedence (with fake hooks) and an integration smoke test.
- **Create `tests/test_blitz_recovery_bench.py`** — tests for the baseline loader, evaluation, and report formatting.

---

## Task 1: Policy data types (`RecoveryConfig`, `RecoveryLanding`, `RecoveryDecision`)

**Files:**
- Create: `ttr/agent/blitz/recovery.py`
- Test: `tests/test_blitz_recovery.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_blitz_recovery.py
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


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ttr.agent.blitz.recovery'`.

- [ ] **Step 3: Write minimal implementation**

```python
# ttr/agent/blitz/recovery.py
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock
from .pc_solver import PerfectClearPlan
from .rust_core import DEFAULT_RUST_PC_SIGNATURES
from .visibility import VISIBLE_PREVIEW_PIECES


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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): recovery policy data types"
```

---

## Task 2: `RecoveryPolicy` precedence logic with injectable hooks

This is the heart. `RecoveryPolicy` takes three hooks — `pc_hook`, `bridge_hook`, `fallback_hook` — defaulting to `None` (wired to real solvers in Task 3). Tests inject fakes so no cargo subprocess runs.

**Files:**
- Modify: `ttr/agent/blitz/recovery.py`
- Test: `tests/test_blitz_recovery.py`

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_blitz_recovery.py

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
    return _FakeLanding(board._hold, board._bag_index)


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery -v`
Expected: FAIL — `RecoveryPolicy` has no `pc_hook`/`bridge_hook`/`fallback_hook`/`landing_fn` parameters yet (TypeError or AttributeError).

- [ ] **Step 3: Write minimal implementation**

Append to `ttr/agent/blitz/recovery.py`:

```python
# Hook type aliases. score_state is the BlitzScoreState | None at decision time.
PcHook = Callable[[object, object], "object | None"]
BridgeHook = Callable[[object], "object | None"]
FallbackHook = Callable[[object, object], "object | None"]
LandingFn = Callable[[object], RecoveryLanding]


class RecoveryPolicy:
    """Stateful recovery-setup policy: PC -> bridge -> safe stack.

    Hooks are injectable for testing; ``None`` means "use the real default",
    wired in :meth:`with_defaults`. The policy keeps only PC-chain commitment
    state between calls and resets it on an all-clear.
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
        self._committed = False

    def choose(self, board, *, score_state) -> RecoveryDecision | None:
        # 1. Attempt a PC (boundary or committed continuation).
        if self._pc_hook is not None:
            pc = self._pc_hook(board, score_state)
            if pc is not None:
                self._committed = True
                return self._decision(board, pc.lock, "pc", _pc_plan(pc))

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

    def _decision(self, board, lock, source, pc_plan) -> RecoveryDecision:
        if _locked_all_clear(lock):
            self._committed = False
        return RecoveryDecision(
            lock=lock,
            source=source,
            pc_plan=pc_plan,
            landing=self._landing_fn(board),
        )


def _pc_plan(pc):
    return getattr(pc, "pc_plan", None)


def _locked_all_clear(lock) -> bool:
    metadata = getattr(getattr(lock, "board", None), "lock_metadata", None)
    return bool(metadata) and metadata[-1].all_clear


def _default_landing(board) -> RecoveryLanding:
    from .visibility import visible_blitz_state

    state = visible_blitz_state(board)
    return RecoveryLanding(hold=state.hold, bag_index=state.next_queue_bag_index)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery -v`
Expected: PASS (all Task 1 + Task 2 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): recovery policy precedence with injectable hooks"
```

---

## Task 3: Wire real default hooks + commitment continuation

Add `RecoveryPolicy.with_defaults(config)` that builds the real PC/bridge/fallback hooks from the config, including the PC-chain commitment (commit on first PC lock, continue via `choose_rust_pc_continuation_lock`, reset on all-clear/empty board — mirroring `BlitzBot.active_rust_pc`).

**Files:**
- Modify: `ttr/agent/blitz/recovery.py`
- Test: `tests/test_blitz_recovery.py`

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_blitz_recovery.py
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
            decision.source.split(":", 1)[0], {"pc", "pc-follow", "bridge", "fallback"}
        )
        self.assertTrue(decision.inputs)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery.RecoveryDefaultsIntegrationTest -v`
Expected: FAIL — `RecoveryPolicy` has no `with_defaults` classmethod (AttributeError).

- [ ] **Step 3: Write minimal implementation**

Append to `ttr/agent/blitz/recovery.py` (add imports at top of file):

```python
# add to the imports block at the top of recovery.py:
from ..search import beam_search_40l_any
from .fast import choose_fast_blitz_lock
from .rust_core import (
    choose_rust_pc_bridge_lock,
    choose_rust_pc_continuation_lock,
    choose_rust_pc_lock,
)
from .visibility import visible_blitz_state, visible_player_board
```

```python
# add as a classmethod on RecoveryPolicy:

    @classmethod
    def with_defaults(cls, config: RecoveryConfig | None = None) -> "RecoveryPolicy":
        config = config or RecoveryConfig()
        state = _CommitmentState()
        return cls(
            config=config,
            pc_hook=lambda board, score_state: _default_pc_hook(board, config, state),
            bridge_hook=lambda board: _default_bridge_hook(board, config),
            fallback_hook=lambda board, score_state: _default_fallback_hook(
                board, config, score_state
            ),
            landing_fn=_default_landing,
        )
```

```python
# add near the bottom of recovery.py (no extra imports needed):


@dataclass
class _CommitmentState:
    signature: tuple[int, ...] = ()
    max_locks: int = 0
    start_lock_count: int = 0
    active: bool = False


def _occupied_cell_count(board) -> int:
    from .pc_solver import occupied_cell_count

    return occupied_cell_count(visible_player_board(board))


def _default_pc_hook(board, config: RecoveryConfig, state: _CommitmentState):
    at_empty = _occupied_cell_count(board) == 0
    if at_empty:
        state.active = False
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
    if not at_empty:
        return None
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
    visible = visible_player_board(board, preview_pieces=config.preview_pieces)
    fast = choose_fast_blitz_lock(
        visible,
        score_state=score_state,
        allow_hold=config.allow_hold,
        handling=config.handling,
    )
    if fast is not None:
        return fast
    return beam_search_40l_any(
        visible,
        depth=config.fallback_depth,
        width=config.fallback_width,
        allow_hold=config.allow_hold,
        handling=config.handling,
    )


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
```

Note: `_default_pc_hook` returns both the fresh-PC choice and the continuation choice, both labelled `source="pc"` by `RecoveryPolicy.choose`. Phase 1 keeps a single `"pc"` label, which is sufficient for the sustain stats.

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery.RecoveryDefaultsIntegrationTest -v`
Expected: PASS (1 test; may take several seconds due to the Rust subprocess). If cargo build is cold, the first run compiles — allow up to a minute.

- [ ] **Step 5: Run the full recovery test module**

Run: `py -3 -m unittest tests.test_blitz_recovery -v`
Expected: PASS (all tests).

- [ ] **Step 6: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): wire real PC/bridge/fallback hooks into RecoveryPolicy"
```

---

## Task 4: `BlitzBot` delegation (recovery as a consumer)

Add an optional `recovery_policy` to `BlitzBot`; when set, `choose` returns its decision first, untouched otherwise.

**Files:**
- Modify: `ttr/agent/blitz/runner.py` (`BlitzBot.__init__` ~lines 368–383; top of `BlitzBot.choose` ~line 403)
- Test: `tests/test_blitz_recovery.py`

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_blitz_recovery.py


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery.BlitzBotRecoveryDelegationTest -v`
Expected: FAIL — `BlitzBot.__init__` got an unexpected keyword argument `recovery_policy`.

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/runner.py`, `BlitzBot.__init__` signature — add the parameter and store it:

```python
    def __init__(
        self,
        *,
        pc_routes: tuple[PcRoute, ...] = (),
        pc_library: PcTransitionLibrary | None = None,
        policy: BlitzPolicy | None = None,
        config: BlitzBotConfig | None = None,
        recovery_policy=None,
    ) -> None:
        self.config = config or BlitzBotConfig()
        self.pc_library = pc_library or PcTransitionLibrary(pc_routes)
        self.pc_routes = self.pc_library.routes
        self.policy = policy
        self.recovery_policy = recovery_policy
        self.active_pc_route: PcRoute | None = None
        self.active_family_prefix_locks: tuple[LegalLock, ...] = ()
        self.active_rust_pc: _RustPcCommitment | None = None
        self.unsupported_pc_boundaries: list[VisibleBlitzState] = []
```

At the very top of `BlitzBot.choose` (immediately after the signature, before `config = self.config`):

```python
        if self.recovery_policy is not None:
            recovery_decision = self.recovery_policy.choose(
                board, score_state=score_state
            )
            if recovery_decision is None:
                return None
            return BlitzDecision(
                lock=recovery_decision.lock,
                pc_plan=recovery_decision.pc_plan,
                visible_state=visible_blitz_state(
                    board, preview_pieces=self.config.preview_pieces
                ),
                source=recovery_decision.source,
            )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery.BlitzBotRecoveryDelegationTest -v`
Expected: PASS.

- [ ] **Step 5: Verify existing runner tests still pass**

Run: `py -3 -m unittest tests.test_agent_package -v`
Expected: PASS (no regressions in the existing BlitzBot path).

- [ ] **Step 6: Commit**

```bash
git add ttr/agent/blitz/runner.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): BlitzBot can delegate to a RecoveryPolicy"
```

---

## Task 5: Replay baseline loader

Parse `data/blitz/*.ttr` into a comparable score distribution.

**Files:**
- Modify: `ttr/agent/blitz/benchmark.py`
- Test: `tests/test_blitz_recovery_bench.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_blitz_recovery_bench.py
import unittest
from pathlib import Path

from ttr.agent.blitz.benchmark import load_replay_baseline


class ReplayBaselineTest(unittest.TestCase):
    def test_loads_data_blitz_distribution(self):
        baseline = load_replay_baseline(Path("data/blitz"))
        self.assertGreater(baseline.count, 0)
        self.assertGreater(baseline.max_score, 0)
        self.assertLessEqual(baseline.min_score, baseline.max_score)
        # Every entry carries a seed and score.
        for entry in baseline.entries:
            self.assertIsInstance(entry.seed, int)
            self.assertIsInstance(entry.score, int)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery_bench -v`
Expected: FAIL — `ImportError: cannot import name 'load_replay_baseline'`.

- [ ] **Step 3: Write minimal implementation**

Add to `ttr/agent/blitz/benchmark.py`. Add `from pathlib import Path` and `from ttr.replay import load_ttr`, and extend the **existing** `from statistics import mean, median` line to `from statistics import mean, median, pstdev`:

```python
@dataclass(frozen=True)
class ReplayBaselineEntry:
    seed: int
    score: int
    level: int
    path: str


@dataclass(frozen=True)
class ReplayBaseline:
    entries: tuple[ReplayBaselineEntry, ...]

    @property
    def count(self) -> int:
        return len(self.entries)

    @property
    def scores(self) -> tuple[int, ...]:
        return tuple(entry.score for entry in self.entries)

    @property
    def mean_score(self) -> float:
        return mean(self.scores) if self.scores else 0.0

    @property
    def median_score(self) -> float:
        return median(self.scores) if self.scores else 0.0

    @property
    def min_score(self) -> int:
        return min(self.scores, default=0)

    @property
    def max_score(self) -> int:
        return max(self.scores, default=0)

    @property
    def stdev_score(self) -> float:
        return pstdev(self.scores) if len(self.scores) > 1 else 0.0


def load_replay_baseline(directory: str | Path = "data/blitz") -> ReplayBaseline:
    """Load every *.ttr replay under ``directory`` as a score distribution."""
    entries: list[ReplayBaselineEntry] = []
    for path in sorted(Path(directory).glob("*.ttr")):
        replay = load_ttr(path)
        entries.append(
            ReplayBaselineEntry(
                seed=replay.seed,
                score=replay.score,
                level=replay.level,
                path=str(path),
            )
        )
    return ReplayBaseline(tuple(entries))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery_bench -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/benchmark.py tests/test_blitz_recovery_bench.py
git commit -m "feat(blitz): load data/blitz replays as a score-distribution baseline"
```

---

## Task 6: Recovery seed evaluation + sustain stats

Drive a `RecoveryPolicy` over one seed (custom session loop), and a multi-seed summary with the extended sustain stats: PC count, longest consecutive-PC streak, fraction of bags PC'd, bridge overhead (non-clearing locks per PC), score/frame, pieces/PC.

**Files:**
- Modify: `ttr/agent/blitz/benchmark.py`
- Test: `tests/test_blitz_recovery_bench.py`

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_blitz_recovery_bench.py
from ttr.agent.blitz.benchmark import evaluate_recovery_seed, run_recovery_benchmark
from ttr.agent.blitz.recovery import RecoveryConfig


_FAST = RecoveryConfig(
    pc_max_states=400,
    pc_tail_limit=4,
    bridge_unseen_length=3,
    bridge_tail_limit=4,
    fallback_width=20,
)


class RecoveryEvaluationTest(unittest.TestCase):
    """Slow: real solver at a tiny budget, capped piece count."""

    def test_single_seed_produces_score_and_sustain_stats(self):
        evaluation = evaluate_recovery_seed(
            12345, config=_FAST, max_pieces=40, frame_limit=2_000
        )
        self.assertGreaterEqual(evaluation.score, 0)
        self.assertGreaterEqual(evaluation.pc_count, 0)
        self.assertGreaterEqual(evaluation.longest_pc_streak, 0)
        self.assertGreaterEqual(evaluation.bag_pc_fraction, 0.0)
        self.assertLessEqual(evaluation.bag_pc_fraction, 1.0)

    def test_benchmark_aggregates_two_seeds(self):
        summary = run_recovery_benchmark(
            (12345, 999), config=_FAST, max_pieces=40, frame_limit=2_000
        )
        self.assertEqual(summary.seed_count, 2)
        self.assertGreaterEqual(summary.average_score, 0.0)
        self.assertGreaterEqual(summary.average_pc_count, 0.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery_bench.RecoveryEvaluationTest -v`
Expected: FAIL — `ImportError: cannot import name 'evaluate_recovery_seed'`.

- [ ] **Step 3: Write minimal implementation**

Add to `ttr/agent/blitz/benchmark.py` (add imports `from ttr.board import Board`, `from ..cost import replay_inputs`, `from ..blitz_score import BlitzScoreState, score_lock_metadata`, `from .recovery import RecoveryConfig, RecoveryPolicy`; `BLITZ_FRAMES` is already imported from `.runner`):

```python
@dataclass(frozen=True)
class RecoverySeedEvaluation:
    seed: int
    score: int
    level: int
    pieces_placed: int
    total_frames: int
    pc_count: int
    longest_pc_streak: int
    bag_pc_fraction: float
    bridge_overhead: float
    wall_seconds: float
    source_counts: tuple[tuple[str, int], ...]

    @property
    def score_per_frame(self) -> float:
        return self.score / self.total_frames if self.total_frames else 0.0

    @property
    def pieces_per_pc(self) -> float:
        return self.pieces_placed / self.pc_count if self.pc_count else 0.0


def evaluate_recovery_seed(
    seed: int,
    *,
    config: RecoveryConfig | None = None,
    queue_len: int = 1_800,
    no_szo: bool = False,
    max_pieces: int = 1_600,
    frame_limit: int = BLITZ_FRAMES,
) -> RecoverySeedEvaluation:
    config = config or RecoveryConfig()
    policy = RecoveryPolicy.with_defaults(config)
    board = Board(generate_sequence(seed, queue_len, no_szo=no_szo))
    score_state = BlitzScoreState()
    run_started = perf_counter()

    pieces = 0
    pc_count = 0
    bridge_locks = 0
    longest_streak = 0
    current_streak = 0
    # A "bag" boundary is an empty board; count PCs vs. bag attempts coarsely
    # by counting all-clears against the number of PC-or-bridge cycles.
    cycles = 0
    in_cycle = False
    sources: Counter[str] = Counter()

    while board.current is not None and score_state.frames_elapsed < frame_limit:
        if pieces >= max_pieces:
            break
        decision = policy.choose(board, score_state=score_state)
        if decision is None:
            break
        lock = decision.lock
        if score_state.frames_elapsed + lock.frames > frame_limit:
            break
        next_board = replay_inputs(board, lock.input_sequence, handling=config.handling)
        if not next_board.lock_history:
            break
        metadata = next_board.lock_metadata[-1]
        score_state, _scored = score_lock_metadata(
            score_state, metadata, frames=lock.frames
        )
        board = next_board
        pieces += 1
        sources[_source_bucket(decision.source)] += 1
        if not in_cycle:
            cycles += 1
            in_cycle = True
        if decision.source.startswith("bridge"):
            bridge_locks += 1
        if metadata.all_clear:
            pc_count += 1
            current_streak += 1
            longest_streak = max(longest_streak, current_streak)
            in_cycle = False
        elif metadata.lines_cleared == 0 and decision.source.startswith("bridge"):
            current_streak = 0  # a bridge breaks the consecutive-PC run

    wall_seconds = perf_counter() - run_started
    bag_pc_fraction = pc_count / cycles if cycles else 0.0
    bridge_overhead = bridge_locks / pc_count if pc_count else float(bridge_locks)
    return RecoverySeedEvaluation(
        seed=seed,
        score=score_state.score,
        level=score_state.level,
        pieces_placed=pieces,
        total_frames=score_state.frames_elapsed,
        pc_count=pc_count,
        longest_pc_streak=longest_streak,
        bag_pc_fraction=bag_pc_fraction,
        bridge_overhead=bridge_overhead,
        wall_seconds=wall_seconds,
        source_counts=tuple(sorted(sources.items())),
    )


@dataclass(frozen=True)
class RecoveryBenchmarkSummary:
    evaluations: tuple[RecoverySeedEvaluation, ...]

    @property
    def seed_count(self) -> int:
        return len(self.evaluations)

    @property
    def scores(self) -> tuple[int, ...]:
        return tuple(e.score for e in self.evaluations)

    @property
    def average_score(self) -> float:
        return mean(self.scores) if self.scores else 0.0

    @property
    def median_score(self) -> float:
        return median(self.scores) if self.scores else 0.0

    @property
    def min_score(self) -> int:
        return min(self.scores, default=0)

    @property
    def max_score(self) -> int:
        return max(self.scores, default=0)

    @property
    def stdev_score(self) -> float:
        return pstdev(self.scores) if len(self.scores) > 1 else 0.0

    @property
    def average_pc_count(self) -> float:
        values = tuple(e.pc_count for e in self.evaluations)
        return mean(values) if values else 0.0

    @property
    def average_longest_pc_streak(self) -> float:
        values = tuple(e.longest_pc_streak for e in self.evaluations)
        return mean(values) if values else 0.0

    @property
    def average_bag_pc_fraction(self) -> float:
        values = tuple(e.bag_pc_fraction for e in self.evaluations)
        return mean(values) if values else 0.0

    @property
    def average_bridge_overhead(self) -> float:
        values = tuple(e.bridge_overhead for e in self.evaluations)
        return mean(values) if values else 0.0


def run_recovery_benchmark(
    seeds: tuple[int, ...],
    *,
    config: RecoveryConfig | None = None,
    queue_len: int = 1_800,
    no_szo: bool = False,
    max_pieces: int = 1_600,
    frame_limit: int = BLITZ_FRAMES,
    progress: "Callable[[int, int, RecoverySeedEvaluation], None] | None" = None,
) -> RecoveryBenchmarkSummary:
    evaluations: list[RecoverySeedEvaluation] = []
    total = len(seeds)
    for index, seed in enumerate(seeds, start=1):
        evaluation = evaluate_recovery_seed(
            seed,
            config=config,
            queue_len=queue_len,
            no_szo=no_szo,
            max_pieces=max_pieces,
            frame_limit=frame_limit,
        )
        evaluations.append(evaluation)
        if progress is not None:
            progress(index, total, evaluation)
    return RecoveryBenchmarkSummary(tuple(evaluations))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery_bench.RecoveryEvaluationTest -v`
Expected: PASS (2 tests; slow — tiny budget keeps it to a handful of seconds per seed).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/benchmark.py tests/test_blitz_recovery_bench.py
git commit -m "feat(blitz): recovery seed evaluation + sustain-stat benchmark"
```

---

## Task 7: Report formatting (our distribution vs. replay baseline)

**Files:**
- Modify: `ttr/agent/blitz/benchmark.py`
- Test: `tests/test_blitz_recovery_bench.py`

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_blitz_recovery_bench.py
from ttr.agent.blitz.benchmark import (
    RecoveryBenchmarkSummary,
    RecoverySeedEvaluation,
    ReplayBaseline,
    ReplayBaselineEntry,
    format_recovery_report,
)


class ReportFormattingTest(unittest.TestCase):
    def test_report_mentions_both_distributions(self):
        summary = RecoveryBenchmarkSummary(
            (
                RecoverySeedEvaluation(
                    seed=1, score=1_000_000, level=10, pieces_placed=200,
                    total_frames=7200, pc_count=15, longest_pc_streak=4,
                    bag_pc_fraction=0.6, bridge_overhead=2.0, wall_seconds=1.0,
                    source_counts=(("pc", 100), ("bridge", 80), ("fallback", 20)),
                ),
            )
        )
        baseline = ReplayBaseline(
            (ReplayBaselineEntry(seed=1, score=2_500_000, level=15, path="a.ttr"),)
        )
        report = format_recovery_report(summary, baseline)
        self.assertIn("recovery", report.lower())
        self.assertIn("replay", report.lower())
        self.assertIn("1000000", report.replace(",", ""))
        self.assertIn("2500000", report.replace(",", ""))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery_bench.ReportFormattingTest -v`
Expected: FAIL — `ImportError: cannot import name 'format_recovery_report'`.

- [ ] **Step 3: Write minimal implementation**

Add to `ttr/agent/blitz/benchmark.py`:

```python
def format_recovery_report(
    summary: RecoveryBenchmarkSummary,
    baseline: ReplayBaseline | None = None,
) -> str:
    lines = [
        "Recovery-setup policy",
        f"  seeds:            {summary.seed_count}",
        f"  score mean:       {summary.average_score:,.0f}",
        f"  score median:     {summary.median_score:,.0f}",
        f"  score min/max:    {summary.min_score:,} / {summary.max_score:,}",
        f"  score stdev:      {summary.stdev_score:,.0f}",
        f"  PCs/game (avg):   {summary.average_pc_count:.1f}",
        f"  longest streak:   {summary.average_longest_pc_streak:.1f}",
        f"  bag PC fraction:  {summary.average_bag_pc_fraction:.2f}",
        f"  bridge overhead:  {summary.average_bridge_overhead:.2f}",
    ]
    if baseline is not None and baseline.count:
        lines += [
            "Replay baseline (data/blitz)",
            f"  replays:          {baseline.count}",
            f"  score mean:       {baseline.mean_score:,.0f}",
            f"  score median:     {baseline.median_score:,.0f}",
            f"  score min/max:    {baseline.min_score:,} / {baseline.max_score:,}",
            f"  score stdev:      {baseline.stdev_score:,.0f}",
        ]
    return "\n".join(lines)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery_bench.ReportFormattingTest -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/benchmark.py tests/test_blitz_recovery_bench.py
git commit -m "feat(blitz): recovery vs replay report formatting"
```

---

## Task 8: End-to-end measurement run (manual, not a unit test)

Run the real 10–15-seed benchmark at production budget and record the result for the Phase-2 go/no-go.

**Files:** none (a throwaway driver script at repo root is fine; do not commit it).

- [ ] **Step 1: Write a small driver**

```python
# recovery_measure.py  (repo root; do NOT commit)
from ttr.agent.blitz.benchmark import (
    format_recovery_report,
    load_replay_baseline,
    run_recovery_benchmark,
)
from ttr.agent.blitz.recovery import RecoveryConfig
from ttr.agent.blitz.benchmark import random_blitz_seeds


def progress(i, n, ev):
    print(f"[{i}/{n}] seed={ev.seed} score={ev.score:,} PCs={ev.pc_count} "
          f"streak={ev.longest_pc_streak} pcs/pc={ev.pieces_per_pc:.1f}")


seeds = random_blitz_seeds(12, rng_seed=2026)
summary = run_recovery_benchmark(seeds, config=RecoveryConfig(), progress=progress)
baseline = load_replay_baseline("data/blitz")
print(format_recovery_report(summary, baseline))
```

- [ ] **Step 2: Run it**

Run: `py -3 recovery_measure.py`
Expected: a full report. This is slow (12 full 2-minute games with real PC solves) — let it run; consider backgrounding. Record the printed report in the session notes / a memory update.

- [ ] **Step 3: Interpret**

Compare `recovery score mean/median/spread` against the `data/blitz` replay distribution. Note `bag PC fraction`, `longest streak`, and `pieces/PC` — these are the Phase-2 signals (low bag-PC fraction or high pieces/PC = the value function has room to help).

- [ ] **Step 4: Clean up**

```bash
rm recovery_measure.py   # PowerShell: Remove-Item recovery_measure.py
```

No commit (the driver is throwaway; results go into notes/memory).

---

## Final verification

- [ ] Run the full new test modules:

Run: `py -3 -m unittest tests.test_blitz_recovery tests.test_blitz_recovery_bench -v`
Expected: all PASS.

- [ ] Run the existing agent tests to confirm no regression:

Run: `py -3 -m unittest tests.test_agent_package -v`
Expected: all PASS.

- [ ] Confirm only intended files are staged across the branch (the `ttr/agent/blitz/` module stays untracked WIP except where these tasks add tracked files — note: `recovery.py` lives in the untracked module dir; if the team wants it tracked, `git add -f`; otherwise it is intentionally local like its siblings). Decide with the user before force-adding.

---

## Notes on scope and Phase 2

- Phase 1 ships the policy + harness only. The `value_fn` field on `RecoveryConfig` and the single decision point in `RecoveryPolicy.choose` are the only seams Phase 2 touches: it will re-rank PC plans and bridge candidates by `immediate_score + λ·sustain_value(landing)`, default `λ=0`, then turn on the family-graph sustain term and re-measure on this same harness.
- Do not build the value function, the family-graph value table, or lookahead in this plan.
