# Horizon-Aware Guaranteed PC Re-entry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the strict-horizon exact PC re-entry trigger with a belief-ranker screen that commits only belief-guaranteed (high-coverage) re-entries, executed as a belief-lead phase that hands off to the existing deterministic exact-finish queue.

**Architecture:** All changes live in `ttr/agent/blitz/recovery.py` (`RecoveryConfig`, `PcFunnel`, `_CommitmentState`, `_default_pc_hook` + two helpers) plus `tuning.py` and a probe. Trigger = sampled `rank_rust_pc_bridge_locks`; commit if top `solved_probability >= pc_reentry_min_coverage`; execute via a new belief-lead phase that re-ranks each piece until the cheap exact `solve_rust_pc_bridge` can close it out into the existing `_CommitmentState.queued` path.

**Tech Stack:** Python 3, `unittest` (`py -3 -m unittest`). Branch `blitz-family-graph`, commit locally per task — never push.

---

## Background facts (so the edits are grounded)

- `_default_pc_hook(board, config, state)` (recovery.py) decides PC actions with this
  precedence: `disable_pc` → `at_empty` reset → `state.queued` emit → `state.active`
  exact-chain continuation → `at_empty` opener PC → **non-empty re-entry trigger**.
  This task replaces the last block and inserts a belief-lead continuation.
- `rank_rust_pc_bridge_locks(board, *, unseen_length, continuation_limit,
  first_candidate_limit, max_bridge_locks, bridge_beam_width, bridge_candidate_limit,
  bridge_check_limit, bridge_check_min_depth, preview_pieces, pc_max_locks,
  pc_max_lines, pc_candidate_limit, pc_max_states, signatures, allow_hold, handling)`
  returns a best-first tuple of `RustPcBridgeCoverageCandidate`, each with `.lock`
  (a `LegalLock`) and `.solved_probability` (solved_tails/tested_tails).
- `solve_rust_pc_bridge(...)` returns a `RustPcBridgeResult` (`.bridge_locks`,
  `.pc_locks`) or `None` — the deterministic exact finish.
- `_emit_queued(board, state, config)` pops `state.queued[0]`, returns a
  `_PcHookResult(lock=..., source="pc-reentry")`, or drops a stale plan and returns
  `None`. `state.queued` is used ONLY by re-entry (not the opener, which uses
  `state.active`/`signature`).

## File structure

- **Modify** `ttr/agent/blitz/recovery.py` — config knobs, funnel counters, state
  fields, hook rewrite + `_rank_reentry`/`_solve_reentry_finish`/`_continue_lead`/
  `_bail_lead` helpers.
- **Modify** `tests/test_blitz_recovery.py` — replace the old solve-trigger tests
  with rank-trigger + belief-lead tests.
- **Modify** `ttr/agent/blitz/tuning.py` + `tests/test_blitz_tuning.py` — mirror knobs.
- **Create** `probe_reentry.py` (repo root) — runtime/recurrence probe.

---

## Task 1: Config knobs, funnel counters, state fields (no behavior change)

**Files:**
- Modify: `ttr/agent/blitz/recovery.py`
- Test: `tests/test_blitz_recovery.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_blitz_recovery.py` before the final `if __name__` block:

```python
class ReentryScaffoldTest(unittest.TestCase):
    def test_config_has_reentry_knobs(self):
        from ttr.agent.blitz.recovery import RecoveryConfig
        c = RecoveryConfig()
        self.assertAlmostEqual(c.pc_reentry_min_coverage, 0.95)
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
```

- [ ] **Step 2: Run to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery.ReentryScaffoldTest -v`
Expected: FAIL — `AttributeError`/`TypeError` (fields absent).

- [ ] **Step 3: Implement**

In `ttr/agent/blitz/recovery.py`:

(a) In `RecoveryConfig`, add after `pc_feasibility_mode: str = FeasibilityMode.PARITY_PIECECOUNT`:

```python
    pc_reentry_min_coverage: float = 0.95
    pc_reentry_unseen_length: int = 5
    pc_reentry_screen_tails: int = 24
    pc_reentry_max_lead: int = 4
```

(b) In `PcFunnel`, add after `cooldown_skip: int = 0`:

```python
    screen_attempt: int = 0
    guaranteed_commit: int = 0
    lead_pieces: int = 0
    reentry_complete: int = 0
    reentry_bail: int = 0
```

(c) In `_CommitmentState`, add after `cooldown: int = 0`:

```python
    lead: bool = False
    lead_count: int = 0
    reentry_in_progress: bool = False
```

- [ ] **Step 4: Run to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery.ReentryScaffoldTest -v`
Expected: PASS (3 tests). Also run `py -3 -m unittest tests.test_blitz_recovery` — Expected: all PASS (existing behavior unchanged; the new funnel fields are additive).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): scaffolding for horizon-aware re-entry (config/funnel/state)"
```

---

## Task 2: Hook rewrite — rank screen + belief-lead + exact-finish handoff

**Files:**
- Modify: `ttr/agent/blitz/recovery.py` (import, helpers, `_default_pc_hook`)
- Test: `tests/test_blitz_recovery.py` (replace old solve-trigger tests)

- [ ] **Step 1: Write/replace the failing tests**

In `tests/test_blitz_recovery.py`:

(i) Add a fake candidate helper near the top of the re-entry test section (e.g. just
before `class CommittedReentryTest`):

```python
class _FakeCand:
    def __init__(self, lock, prob):
        self.lock = lock
        self.solved_probability = prob
```

(ii) DELETE the entire `class CommittedReentryTest` (its two tests mock the removed
solve-based trigger) and REPLACE it with:

```python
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
        with mock.patch.object(
            rec, "rank_rust_pc_bridge_locks", return_value=(_FakeCand(l0, 1.0),)
        ):
            result = rec._default_pc_hook(board, rec.RecoveryConfig(), state)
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
```

(iii) REPLACE the body of `class PcFunnelTest` with:

```python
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
```

- [ ] **Step 2: Run to verify they fail**

Run: `py -3 -m unittest tests.test_blitz_recovery.ReentryTriggerTest tests.test_blitz_recovery.PcFunnelTest -v`
Expected: FAIL — `rank_rust_pc_bridge_locks` not imported into `recovery` / trigger still solve-based.

- [ ] **Step 3: Implement**

In `ttr/agent/blitz/recovery.py`:

(a) Add `rank_rust_pc_bridge_locks` to the `from .rust_core import (...)` block:

```python
from .rust_core import (
    DEFAULT_RUST_PC_SIGNATURES,
    choose_rust_pc_bridge_lock,
    choose_rust_pc_continuation_lock,
    choose_rust_pc_lock,
    rank_rust_pc_bridge_locks,
    solve_rust_pc_bridge,
)
```

(b) Add these four helpers immediately ABOVE `def _default_pc_hook(`:

```python
def _rank_reentry(board, config: RecoveryConfig):
    """Sampled belief screen; return the best candidate iff it clears the
    coverage threshold (a near-guaranteed re-entry), else None."""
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
        _bail_lead(state, config)  # plan went stale immediately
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
```

(c) In `_default_pc_hook`, update the `at_empty` reset block (currently sets
`state.active`/`queued`/`cooldown`) to also clear lead state and count completions:

```python
    if at_empty:
        if state.reentry_in_progress:
            state.funnel.reentry_complete += 1
        state.active = False
        state.queued = ()
        state.cooldown = 0
        state.lead = False
        state.lead_count = 0
        state.reentry_in_progress = False
```

(d) In `_default_pc_hook`, update the `state.queued` emission block so a stale-dropped
finish clears the in-progress flag:

```python
    if state.queued:
        emitted = _emit_queued(board, state, config)
        if emitted is not None:
            return emitted
        state.reentry_in_progress = False
```

(e) In `_default_pc_hook`, insert a belief-lead dispatch immediately AFTER the
`at_empty` opener block (the block that ends with `return choice`) and BEFORE the
`# Non-empty:` re-entry block:

```python
    # Phase A: continue an in-progress belief-guaranteed re-entry.
    if state.lead:
        return _continue_lead(board, config, state)
```

(f) REPLACE the entire `# Non-empty: attempt a COMMITTED PC re-entry ...` block
(from that comment through the final `return None` of the function) with:

```python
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
            state.lead_count = 1
            state.reentry_in_progress = True
            return _PcHookResult(lock=best.lock, source="pc-reentry")
        state.cooldown = config.pc_reentry_cooldown
        return None
    elif gate and state.cooldown > 0:
        funnel.cooldown_skip += 1
    if state.cooldown > 0:
        state.cooldown -= 1
    return None
```

- [ ] **Step 4: Run to verify they pass**

Run: `py -3 -m unittest tests.test_blitz_recovery.ReentryTriggerTest tests.test_blitz_recovery.PcFunnelTest tests.test_blitz_recovery.CommitQueueTest -v`
Expected: all PASS. Then the WHOLE module: `py -3 -m unittest tests.test_blitz_recovery` — Expected: OK (no failures/errors; some tests run the real solver and are slow).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): horizon-aware guaranteed re-entry (rank screen + belief lead)"
```

---

## Task 3: Belief-lead continuation tests (handoff + bail)

**Files:**
- Test: `tests/test_blitz_recovery.py`

These exercise `_continue_lead` directly. (Logic already implemented in Task 2; this
task adds the behavioral coverage that Task 2's tests didn't cover.)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_blitz_recovery.py` before the final `if __name__` block:

```python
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
        with mock.patch.object(rec, "solve_rust_pc_bridge", return_value=None), \
                mock.patch.object(
                    rec, "rank_rust_pc_bridge_locks",
                    return_value=(_FakeCand(l0, 1.0),)):
            result = rec._default_pc_hook(board, rec.RecoveryConfig(), state)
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
```

- [ ] **Step 2: Run to verify they pass** (logic already implemented in Task 2)

Run: `py -3 -m unittest tests.test_blitz_recovery.ReentryLeadTest -v`
Expected: PASS (5 tests). If any fail, the Task-2 hook logic needs fixing — fix in
`recovery.py`, not the tests.

- [ ] **Step 3: Commit**

```bash
git add tests/test_blitz_recovery.py
git commit -m "test(blitz): belief-lead continuation, handoff, and bail coverage"
```

---

## Task 4: Mirror knobs in `BlitzTuning`

**Files:**
- Modify: `ttr/agent/blitz/tuning.py`
- Test: `tests/test_blitz_tuning.py`

- [ ] **Step 1: Write the failing test**

Add to `class BlitzTuningTest` in `tests/test_blitz_tuning.py`:

```python
    def test_reentry_coverage_knobs_flow(self):
        cfg = BlitzTuning().to_recovery_config()
        self.assertAlmostEqual(cfg.pc_reentry_min_coverage, 0.95)
        self.assertEqual(cfg.pc_reentry_screen_tails, 24)
        cfg2 = BlitzTuning(
            pc_reentry_min_coverage=1.1, pc_reentry_screen_tails=40
        ).to_recovery_config()
        self.assertAlmostEqual(cfg2.pc_reentry_min_coverage, 1.1)
        self.assertEqual(cfg2.pc_reentry_screen_tails, 40)
```

- [ ] **Step 2: Run to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_tuning.BlitzTuningTest.test_reentry_coverage_knobs_flow -v`
Expected: FAIL — `TypeError: unexpected keyword argument 'pc_reentry_min_coverage'`.

- [ ] **Step 3: Implement**

In `ttr/agent/blitz/tuning.py`:

(a) Add fields to `BlitzTuning` after `pc_feasibility_mode: str = FeasibilityMode.PARITY_PIECECOUNT`:

```python
    pc_reentry_min_coverage: float = 0.95
    pc_reentry_screen_tails: int = 24
    pc_reentry_max_lead: int = 4
```

(b) In `to_recovery_config`, add to the `RecoveryConfig(...)` call:

```python
            pc_reentry_min_coverage=self.pc_reentry_min_coverage,
            pc_reentry_screen_tails=self.pc_reentry_screen_tails,
            pc_reentry_max_lead=self.pc_reentry_max_lead,
```

- [ ] **Step 4: Run to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_tuning -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/tuning.py tests/test_blitz_tuning.py
git commit -m "feat(blitz): expose re-entry coverage knobs in BlitzTuning"
```

---

## Task 5: Runtime/recurrence probe

**Files:**
- Create: `probe_reentry.py` (repo root, untracked-OK)

- [ ] **Step 1: Create the probe**

Create `probe_reentry.py`:

```python
"""Probe horizon-aware guaranteed re-entry: score, recurrence, runtime.

    py -3 probe_reentry.py 255808013 686087737

Compare against the off-switch (min_coverage unreachable) to isolate the feature:
    py -3 probe_reentry.py off 255808013
Run in the background.
"""
import sys

from ttr.agent.blitz.benchmark import evaluate_recovery_seed
from ttr.agent.blitz.recovery import RecoveryConfig


def main(argv):
    args = argv[1:]
    off = args and args[0] == "off"
    if off:
        args = args[1:]
    seeds = [int(s) for s in args] or [255808013, 686087737]
    config = RecoveryConfig(pc_reentry_min_coverage=1.1) if off else RecoveryConfig()
    print(f"mode={'off' if off else 'guaranteed'} min_cov={config.pc_reentry_min_coverage}")
    for seed in seeds:
        ev = evaluate_recovery_seed(seed, config=config)
        print(
            f"seed={seed} score={ev.score:,} pc_count={ev.pc_count} "
            f"longest_streak={ev.longest_pc_streak} wall={ev.wall_seconds:.0f}s"
        )
        print(f"  sources: {dict(ev.source_counts)}")
        print(f"  funnel:  {dict(ev.pc_funnel)}")
        sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv)
```

- [ ] **Step 2: Smoke-check it imports**

Run: `py -3 -c "import probe_reentry"`
Expected: exit 0, no output.

- [ ] **Step 3: Commit**

```bash
git add probe_reentry.py
git commit -m "chore(blitz): horizon-aware re-entry probe driver"
```

---

## Task 6: Full regression + background probe

- [ ] **Step 1: Full affected suite**

Run: `py -3 -m unittest tests.test_pc_feasibility tests.test_blitz_recovery tests.test_blitz_tuning tests.test_blitz_recovery_bench -v`
Expected: all PASS (bench module is slow — allow a few minutes).

- [ ] **Step 2: Background probe — feature vs off**

Run in the background (auto-notified on completion):
`py -3 probe_reentry.py 255808013 686087737`
and
`py -3 probe_reentry.py off 255808013`

- [ ] **Step 3: Interpret**

- `guaranteed_commit > 0` and `reentry_complete > 0` → guaranteed re-entries fire and
  complete (the goal). `pc_count` should exceed the off-run's.
- Score ≥ the off-run / the 845K/785K baseline (no regression). If below, inspect
  `reentry_bail` (wasted setup) vs completions.
- `wall` close to the off-run (~15–20 min). If much higher, the ~16 screens/game are
  too costly → lower `pc_reentry_screen_tails` or tighten the cheap gate, then re-probe.

Record results in the `blitz-recovery-setup` memory.

---

## Self-review notes

- **Spec coverage:** trigger two-stage screen (Task 2 `_rank_reentry` + screen block);
  belief-lead→exact-finish handoff (Task 2 `_continue_lead`, Task 3 tests); state &
  config (Task 1); funnel measurement (Task 1 counters + Task 2/3 increments); knob
  mirror (Task 4); probe (Task 5); off-switch via `min_coverage>=1.1` (Task 4 test +
  Task 5 probe); regression+probe (Task 6). All covered.
- **Off-switch:** `pc_reentry_min_coverage=1.1` makes `_rank_reentry` always return
  None (no candidate clears 1.1), so screens set cooldown and never commit — opener PC
  untouched. Matches the spec.
- **Type consistency:** `_rank_reentry` returns a candidate with `.lock`/
  `.solved_probability` (matches `_FakeCand` and `RustPcBridgeCoverageCandidate`);
  `_continue_lead`/`_bail_lead`/`_solve_reentry_finish` signatures consistent across
  tasks; `state.lead`/`lead_count`/`reentry_in_progress` and funnel
  `screen_attempt`/`guaranteed_commit`/`lead_pieces`/`reentry_complete`/`reentry_bail`
  named identically in Task 1 definitions and Task 2/3 uses.
- **No regression path:** the cheap gate + cooldown still gate all expensive work; the
  value fallback and opener path are untouched; off-switch restores prior scoring.
