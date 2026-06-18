# BLITZ Committed PC Re-Entry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make re-entered PCs actually complete by committing to a full bridge+PC plan and executing it lock-by-lock, with a cooldown so the expensive solve doesn't fire every piece.

**Architecture:** Replace the stateless re-entry in `_default_pc_hook` with a committed lock queue: on a PC-able board (off cooldown) `solve_rust_pc_bridge` returns the full `bridge_locks + pc_locks` sequence (validated to end in an all-clear); store it on `_CommitmentState` and emit one lock per call until the PC completes. A cheap clone-replay guard drops a stale queue. Finally, congregate the gridsearch knobs into one flat `BlitzTuning`.

**Tech Stack:** Python 3 (stdlib `dataclasses`, `unittest.mock`), existing `ttr` board/rust machinery. Tests run with `py -3 -m unittest` (no pytest). Windows.

---

## Background facts the implementer needs

- **Spec:** `docs/superpowers/specs/2026-06-17-blitz-pc-reentry-commitment-design.md`.
- **`_default_pc_hook(board, config, state)`** in `ttr/agent/blitz/recovery.py` currently (after Spec 2): `disable_pc` early return; `at_empty = _occupied_cell_count(board) == 0`; if `at_empty` set `state.active = False`; `state.active` continuation block; `if at_empty:` opener (`choose_rust_pc_lock` + signature commitment, `return choice`); then the **stateless re-entry tail** — `if not _board_is_pc_able(board, config): return None` then `candidate = choose_rust_pc_bridge_lock(...)`, `if candidate is None: return None`, `return _PcHookResult(lock=candidate.lock, source=f"pc-reentry:{candidate.solved_tails}/{candidate.tested_tails}")`. **Task 2 replaces that stateless tail.**
- **`_CommitmentState`** is a mutable `@dataclass` with `signature`, `max_locks`, `start_lock_count`, `active`.
- **`solve_rust_pc_bridge(board, *, max_bridge_locks=4, bridge_beam_width=200, bridge_candidate_limit=48, bridge_check_limit=200, bridge_check_min_depth=0, preview_pieces=32, pc_max_locks=20, pc_max_lines=8, pc_tail_limit=1, pc_candidate_limit=32, pc_max_states=5000, signatures="any", include_soft_drop=False, allow_hold=True, handling=DEFAULT_HANDLING, use_cargo=True)`** (in `.rust_core`) → `RustPcBridgeResult | None` with `.bridge_locks: tuple[LegalLock, …]` and `.pc_locks: tuple[LegalLock, …]`; the concatenation ends in an all-clear (validated `require_all_clear=True`).
- **`_PcHookResult(lock, source, pc_plan=None)`** (Spec 2) carries the source label; `RecoveryPolicy.choose` reads `getattr(pc, "source", "pc")`.
- **`replay_inputs(board, inputs, handling=...)`** (in `..cost`) returns a NEW board (non-mutating); `board.lock_history` is empty if the inputs did not lock a piece. `LegalLock` has `.input_sequence`.
- **`cached_legal_locks(board, *, allow_hold, handling)`** (from `..input_planner`) yields real `LegalLock`s for a board — used in tests to build a queue of genuinely-playable locks that pass the guard.
- recovery.py already imports `from .rust_core import (DEFAULT_RUST_PC_SIGNATURES, choose_rust_pc_bridge_lock, choose_rust_pc_continuation_lock, choose_rust_pc_lock)` and `from ..cost import DEFAULT_HANDLING, HandlingProfile`. This plan adds `solve_rust_pc_bridge` and `replay_inputs` to those imports.
- **Commit policy:** `ttr/agent/blitz/` is committed locally on `blitz-family-graph` (never pushed). Per-task commits fine.

## File Structure

- **Modify `ttr/agent/blitz/recovery.py`** — `_CommitmentState` queue/cooldown fields, `_emit_queued` guard helper, the queue-emit branch + at_empty clearing, the solve-commit re-entry + cooldown.
- **Create `ttr/agent/blitz/tuning.py`** — `BlitzTuning` flat dataclass + `to_recovery_config()` (Task 4).
- **Modify `tests/test_blitz_recovery.py`** — queue/guard/commit/cooldown tests.
- **Create `tests/test_blitz_tuning.py`** — tuning tests (Task 4).

---

## Task 1: Commit-queue infrastructure (`_CommitmentState` fields + `_emit_queued`)

**Files:**
- Modify: `ttr/agent/blitz/recovery.py`
- Test: `tests/test_blitz_recovery.py`

- [ ] **Step 1: Write the failing test** — APPEND to `tests/test_blitz_recovery.py`:

```python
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
        empty = Board(list(_PCABLE_QUEUE))  # fresh board is empty
        _b, (l0, l1) = self._two_real_locks()
        state = rec._CommitmentState(queued=(l0, l1), cooldown=5, active=True)
        # On an empty board the opener may run; patch it out to isolate the reset.
        import unittest.mock as mock
        with mock.patch.object(rec, "choose_rust_pc_lock", return_value=None):
            rec._default_pc_hook(empty, rec.RecoveryConfig(), state)
        self.assertEqual(state.queued, ())
        self.assertEqual(state.cooldown, 0)

    def test_stale_queued_lock_is_dropped(self):
        import ttr.agent.blitz.recovery as rec
        board = _pcable_board()  # non-empty, height 1
        # A lock-like object whose inputs never lock a piece (move only, no drop).
        class _StaleLock:
            input_sequence = ("moveLeft",)
        state = rec._CommitmentState(queued=(_StaleLock(),))
        # pc_trigger_height=0 -> after the queue drops, re-entry is gated off -> None.
        result = rec._default_pc_hook(board, rec.RecoveryConfig(pc_trigger_height=0), state)
        self.assertEqual(state.queued, ())
        self.assertIsNone(result)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery.CommitQueueTest -v`
Expected: FAIL — `_CommitmentState` has no `queued`/`cooldown`; the queue-emit branch does not exist.

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/recovery.py`:

(a) Extend imports. Change the `..cost` import to include `replay_inputs`, and the `.rust_core` import to include `solve_rust_pc_bridge`:

```python
from ..cost import DEFAULT_HANDLING, HandlingProfile, replay_inputs
```
```python
from .rust_core import (
    DEFAULT_RUST_PC_SIGNATURES,
    choose_rust_pc_bridge_lock,
    choose_rust_pc_continuation_lock,
    choose_rust_pc_lock,
    solve_rust_pc_bridge,
)
```

(b) Add two fields to `_CommitmentState`:

```python
    queued: tuple = ()
    cooldown: int = 0
```

(c) Add the `_emit_queued` helper (near `_default_pc_hook`):

```python
def _emit_queued(board, state, config: RecoveryConfig):
    """Emit the next committed re-entry lock, or drop a stale plan and return None."""
    lock = state.queued[0]
    probe = replay_inputs(board, lock.input_sequence, handling=config.handling)
    if not probe.lock_history:
        state.queued = ()  # stale plan; drop the whole commitment
        return None
    state.queued = state.queued[1:]
    return _PcHookResult(lock=lock, source="pc-reentry")
```

(d) In `_default_pc_hook`, change the `at_empty` reset block and add the queue-emit branch right after it (before the `state.active` continuation):

```python
    at_empty = _occupied_cell_count(board) == 0
    if at_empty:
        state.active = False
        state.queued = ()
        state.cooldown = 0
    if state.queued:
        emitted = _emit_queued(board, state, config)
        if emitted is not None:
            return emitted
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery.CommitQueueTest -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): commit-queue infrastructure for PC re-entry"
```

---

## Task 2: Solve-commit re-entry + cooldown

**Files:**
- Modify: `ttr/agent/blitz/recovery.py`
- Test: `tests/test_blitz_recovery.py`

- [ ] **Step 1: Write the failing test** — APPEND to `tests/test_blitz_recovery.py`:

```python
class CommittedReentryTest(unittest.TestCase):
    def _real_plan(self):
        from ttr.agent.input_planner import cached_legal_locks
        from ttr.agent.cost import DEFAULT_HANDLING
        board = _pcable_board()  # non-empty, PC-able
        locks = cached_legal_locks(board, allow_hold=True, handling=DEFAULT_HANDLING)
        return board, locks[0], locks[1], locks[2]

    def test_solve_commits_full_plan_and_emits_first(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock

        board, l0, l1, l2 = self._real_plan()

        class _Result:
            bridge_locks = (l0,)
            pc_locks = (l1, l2)

        state = rec._CommitmentState()
        with mock.patch.object(rec, "solve_rust_pc_bridge", return_value=_Result()):
            result = rec._default_pc_hook(board, rec.RecoveryConfig(), state)
        self.assertIsNotNone(result)
        self.assertEqual(result.source, "pc-reentry")
        self.assertIs(result.lock, l0)
        self.assertEqual(state.queued, (l1, l2))  # l0 emitted, rest committed

    def test_failed_solve_sets_cooldown_and_skips_next_solve(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock

        board = _pcable_board()
        config = rec.RecoveryConfig(pc_reentry_cooldown=3)
        state = rec._CommitmentState()
        with mock.patch.object(rec, "solve_rust_pc_bridge", return_value=None) as m:
            r1 = rec._default_pc_hook(board, config, state)
            self.assertIsNone(r1)
            self.assertEqual(state.cooldown, 3)
            r2 = rec._default_pc_hook(board, config, state)  # cooldown active
            self.assertIsNone(r2)
        self.assertEqual(m.call_count, 1)       # solver NOT called the 2nd time
        self.assertEqual(state.cooldown, 2)     # decremented
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery.CommittedReentryTest -v`
Expected: FAIL — re-entry still calls `choose_rust_pc_bridge_lock` (stateless), no `pc_reentry_cooldown`, no commit.

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/recovery.py`:

(a) Add the cooldown config field to `RecoveryConfig` (next to the existing `pc_reentry_*` fields):

```python
    pc_reentry_cooldown: int = 7
```

(b) REPLACE the stateless re-entry tail of `_default_pc_hook` (the block starting `# Non-empty: attempt a PC re-entry only when the residue is PC-able.` through the final `return _PcHookResult(...)`) with:

```python
    # Non-empty: attempt a COMMITTED PC re-entry when PC-able and off cooldown.
    if _board_is_pc_able(board, config) and state.cooldown == 0:
        result = solve_rust_pc_bridge(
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
        if result is not None:
            state.queued = tuple(result.bridge_locks) + tuple(result.pc_locks)
            emitted = _emit_queued(board, state, config)
            if emitted is not None:
                return emitted
        else:
            state.cooldown = config.pc_reentry_cooldown
            return None
    if state.cooldown > 0:
        state.cooldown -= 1
    return None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery.CommittedReentryTest -v`
Expected: PASS (2 tests).

- [ ] **Step 4b: Remove the superseded stateless re-entry tests**

The Spec-2 `PcReentryHookTest` class (3 methods) tested the *removed* stateless path — it mocks `choose_rust_pc_bridge_lock` and expects source `"pc-reentry:{solved}/{tested}"`. The hook no longer calls `choose_rust_pc_bridge_lock` in re-entry (it calls `solve_rust_pc_bridge`), so those tests are now wrong. **Delete the entire `class PcReentryHookTest` and the now-unused `class _FakeBridgeCandidate`** from `tests/test_blitz_recovery.py`. Keep `_PCABLE_QUEUE` and `_pcable_board` (the new tests use them). The new behavior is covered by `CommitQueueTest` + `CommittedReentryTest`.

- [ ] **Step 4c: Run the slow integration smoke (still valid; re-entry now committed)**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcReentryIntegrationTest -v`
Expected: PASS (1 test; shells to the Rust solver at a tiny budget — a few seconds).

- [ ] **Step 5: Run the fast recovery + value suites**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcAbleGateTest tests.test_blitz_recovery.PcHookSourceLabelTest tests.test_blitz_recovery.CommitQueueTest tests.test_blitz_recovery.CommittedReentryTest tests.test_blitz_recovery.RecoveryPrecedenceTest tests.test_blitz_recovery.CommitmentLogicTest tests.test_blitz_value_eval tests.test_blitz_value_policy -v`
Expected: all PASS (after the Step 4b deletion of the superseded `PcReentryHookTest`).

- [ ] **Step 6: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): committed PC re-entry via solve_rust_pc_bridge + cooldown"
```

---

## Task 3: Stage (b″) measurement (manual)

**Files:** none committed (throwaway driver at repo root; delete after).

- [ ] **Step 1: Write the driver**

Create `pcreentry2_measure.py` at repo root (do NOT commit):

```python
# pcreentry2_measure.py (throwaway)
from time import perf_counter

from ttr.agent.blitz.benchmark import (
    evaluate_recovery_seed,
    load_replay_baseline,
    random_blitz_seeds,
)
from ttr.agent.blitz.recovery import RecoveryConfig

baseline = load_replay_baseline("data/blitz")
seeds = random_blitz_seeds(2, rng_seed=2026)  # same seeds as prior probes

print("=== STAGE (b''): committed PC re-entry, default config, 2 seeds ===", flush=True)
for i, seed in enumerate(seeds, 1):
    t0 = perf_counter()
    ev = evaluate_recovery_seed(seed, config=RecoveryConfig())
    print(f"[{i}/2] seed={seed} score={ev.score:,} PCs={ev.pc_count} "
          f"streak={ev.longest_pc_streak} pieces={ev.pieces_placed} "
          f"frames={ev.total_frames}/7200 wall={perf_counter()-t0:.0f}s "
          f"src={ev.source_counts}", flush=True)

print(f"replay baseline: mean={baseline.mean_score:,.0f} "
      f"min/max={baseline.min_score:,}/{baseline.max_score:,}", flush=True)
print("prior: stage(a) ~866K/0.7PC; stateless re-entry 717K-767K/0PC/6-8h.", flush=True)
```

- [ ] **Step 2: Run it (background — may be slow)**

Run: `py -3 pcreentry2_measure.py`

**Success criteria:** `pc_count > 0` and `longest_pc_streak > 1` (PCs now COMPLETE), mean score **> 866K**, and per-game wall time **near stage (a)** (~20 min), not hours. If `pc_count` is still ~0, PCs aren't completing — inspect (the bridge plan may not be replaying to all-clear). If runtime is still hours, the cooldown isn't biting — record and tune K / the gate.

- [ ] **Step 3: Interpret + record**

Record results (score, pc_count, streak, runtime) in memory `blitz-recovery-setup.md`. State plainly whether committed re-entry succeeded (PCs complete, score up, runtime sane) or what failed.

- [ ] **Step 4: Clean up**

```bash
rm pcreentry2_measure.py    # PowerShell: Remove-Item pcreentry2_measure.py
```

No commit (throwaway).

---

## Task 4: Congregate tunable parameters (`BlitzTuning`)

A flat dataclass of the gridsearch-relevant knobs + a `to_recovery_config()` factory, so a future gridsearch sweeps one flat object. Curated to the impactful knobs (not every weight).

**Files:**
- Create: `ttr/agent/blitz/tuning.py`
- Test: `tests/test_blitz_tuning.py`

- [ ] **Step 1: Write the failing test** — create `tests/test_blitz_tuning.py`:

```python
import unittest

from ttr.agent.blitz.tuning import BlitzTuning
from ttr.agent.blitz.recovery import RecoveryConfig


class BlitzTuningTest(unittest.TestCase):
    def test_defaults_match_recovery_defaults(self):
        cfg = BlitzTuning().to_recovery_config()
        ref = RecoveryConfig()
        self.assertEqual(cfg.pc_trigger_height, ref.pc_trigger_height)
        self.assertEqual(cfg.pc_reentry_cooldown, ref.pc_reentry_cooldown)
        self.assertEqual(cfg.pc_reentry_bridge_locks, ref.pc_reentry_bridge_locks)
        # value layer defaults flow through
        self.assertEqual(cfg.value_config.beam_depth, 3)

    def test_overrides_flow_into_nested_configs(self):
        cfg = BlitzTuning(
            pc_trigger_height=4,
            pc_reentry_cooldown=10,
            beam_depth=2,
            tslot_ready=200.0,
        ).to_recovery_config()
        self.assertEqual(cfg.pc_trigger_height, 4)
        self.assertEqual(cfg.pc_reentry_cooldown, 10)
        self.assertEqual(cfg.value_config.beam_depth, 2)
        self.assertEqual(cfg.value_config.weights.tslot_ready, 200.0)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_tuning -v`
Expected: FAIL — `ModuleNotFoundError: ttr.agent.blitz.tuning`.

- [ ] **Step 3: Write minimal implementation** — create `ttr/agent/blitz/tuning.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

from .recovery import RecoveryConfig
from .value_eval import ValueWeights
from .value_policy import ValueConfig


@dataclass(frozen=True)
class BlitzTuning:
    """Flat, gridsearch-friendly inventory of the impactful BLITZ knobs.

    `to_recovery_config()` assembles the nested ValueWeights/ValueConfig/
    RecoveryConfig so a sweep can vary one flat object.
    """

    # Value-eval weights (the impactful subset).
    tslot_ready: float = ValueWeights.tslot_ready
    back_to_back: float = ValueWeights.back_to_back
    pc_proximity: float = ValueWeights.pc_proximity
    clear2: float = ValueWeights.clear2
    clear3: float = ValueWeights.clear3
    well_depth: float = ValueWeights.well_depth
    # Beam controller.
    beam_depth: int = 3
    beam_width: int = 24
    # PC re-entry.
    pc_trigger_height: int = 6
    pc_reentry_bridge_locks: int = 2
    pc_reentry_max_states: int = 2_000
    pc_reentry_cooldown: int = 7

    def to_recovery_config(self) -> RecoveryConfig:
        weights = ValueWeights(
            tslot_ready=self.tslot_ready,
            back_to_back=self.back_to_back,
            pc_proximity=self.pc_proximity,
            clear2=self.clear2,
            clear3=self.clear3,
            well_depth=self.well_depth,
        )
        value_config = ValueConfig(
            weights=weights, beam_depth=self.beam_depth, beam_width=self.beam_width
        )
        return RecoveryConfig(
            value_config=value_config,
            pc_trigger_height=self.pc_trigger_height,
            pc_reentry_bridge_locks=self.pc_reentry_bridge_locks,
            pc_reentry_max_states=self.pc_reentry_max_states,
            pc_reentry_cooldown=self.pc_reentry_cooldown,
        )
```

Note: dataclass field defaults reference `ValueWeights.<field>` — these resolve to the default values on the `ValueWeights` class (frozen dataclass class-level defaults), keeping `BlitzTuning` in sync with `ValueWeights` defaults. Confirm `ValueWeights.tslot_ready` etc. are readable as class attributes (they are, for a dataclass with simple defaults).

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_tuning -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/tuning.py tests/test_blitz_tuning.py
git commit -m "refactor(blitz): congregate gridsearch knobs into BlitzTuning"
```

---

## Final verification

- [ ] Run the new + adjacent fast tests:

Run: `py -3 -m unittest tests.test_blitz_recovery.PcAbleGateTest tests.test_blitz_recovery.PcHookSourceLabelTest tests.test_blitz_recovery.CommitQueueTest tests.test_blitz_recovery.CommittedReentryTest tests.test_blitz_value_eval tests.test_blitz_value_policy tests.test_blitz_tuning -v`
Expected: all PASS.

- [ ] Confirm only `recovery.py`, `tuning.py` (new), and the two test files changed (plus the deleted throwaway driver). The `ttr/agent/blitz/` module stays committed-locally on this branch (not pushed).

---

## Notes on scope

- This spec makes re-entered PCs **complete** (commitment) and keeps cost sane (cooldown). It does NOT add the family-graph `sustain_value` term or steer which `(hold, phase)` a PC lands in (Spec 3).
- If Task 3 shows PCs still don't complete, the likely culprit is bridge-plan replay (preview cap vs the solver's assumptions); investigate before tuning.
- `BlitzTuning` is a curated subset — add knobs only as a gridsearch actually needs them (YAGNI).
