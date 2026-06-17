# BLITZ PC Re-Entry from PC-able Boards Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make PCs recur throughout a BLITZ game by triggering a PC re-entry attempt whenever the board is PC-able (low + clean residue), not only when empty.

**Architecture:** A cheap pure-Python gate (`_grid_is_pc_able`) decides when to spend a Rust solve; on a non-empty PC-able board, `_default_pc_hook` calls the existing non-empty PC solver (`choose_rust_pc_bridge_lock`) and emits its first lock tagged `pc-reentry`. `RecoveryPolicy.choose` is taught to read a per-result source label. The value fallback and opener path are unchanged.

**Tech Stack:** Python 3 (stdlib `dataclasses`, `unittest.mock`), existing `ttr` board/heuristic/value-eval/rust machinery. Tests run with `py -3 -m unittest` (no pytest). Windows.

---

## Background facts the implementer needs

- **Spec:** `docs/superpowers/specs/2026-06-17-blitz-pc-reentry-design.md`. Read it for intent.
- **`ttr/agent/blitz/recovery.py`** holds `RecoveryConfig`, `RecoveryPolicy`, and the module functions `_default_pc_hook(board, config, state)`, `_default_bridge_hook(board, config)`, `_default_fallback_hook`, `_occupied_cell_count`, `_CommitmentState`, `_parse_signature`, `_remaining_target`. It already imports `choose_rust_pc_bridge_lock`, `choose_rust_pc_continuation_lock`, `choose_rust_pc_lock` from `.rust_core`, and `visible_blitz_state`, `visible_player_board` from `.visibility`.
- **`RecoveryPolicy.choose`** currently does, for the PC hook: `return self._decision(board, pc.lock, "pc", _pc_plan(pc))` — the source is hardcoded `"pc"`. We change it to read `getattr(pc, "source", "pc")` so a re-entry result can carry its own label. `_pc_plan(pc)` is `getattr(pc, "pc_plan", None)`.
- **`_default_pc_hook` current body** (lines ~183–235): `disable_pc` early return; compute `at_empty = _occupied_cell_count(board) == 0`; if `at_empty` reset `state.active`; if `state.active` try `choose_rust_pc_continuation_lock` (return `follow` if non-None); then `if not at_empty: return None`; else run `choose_rust_pc_lock` (opener), set `_CommitmentState` from `choice.candidate.signature`/`goal_locks`, `return choice`.
- **`choose_rust_pc_bridge_lock(board, *, unseen_length, continuation_limit, first_candidate_limit, min_probability, max_bridge_locks, bridge_beam_width, bridge_candidate_limit, bridge_check_limit, bridge_check_min_depth, preview_pieces, pc_max_locks, pc_max_lines, pc_candidate_limit, pc_max_states, signatures, allow_hold, handling)`** → `RustPcBridgeCoverageCandidate | None` with `.lock: LegalLock`, `.solved_tails: int`, `.tested_tails: int`. It solves a PC from the current (non-empty) residue via `_bottom_region_mask`. `_default_bridge_hook` (still in the file, unused by default) shows the exact call shape.
- **Grid helpers:** `from ..heuristic import max_height`; `from .value_eval import covered_cells`; both take a bool `Grid` (`list[list[bool]]`, `grid[row][col]`, row 0 = top). `from ..placer import grid_from_board_grid, empty_grid`; `grid_from_board_grid(board.grid)` converts a Board's cell grid to a bool `Grid`. `visible_player_board(board, preview_pieces=...).grid` is the cell grid to convert. `from ttr.board import BOARD_COLS, BOARD_ROWS`.
- **Driving pieces in tests:** `from ttr.agent.cost import replay_inputs`; `replay_inputs(board, ("hardDrop",))` drops the current piece (non-empty, low board). `Board(generate_sequence(seed, n))` from `ttr.board` / `ttr.prng`.
- **Commit policy:** the `ttr/agent/blitz/` module is committed locally on branch `blitz-family-graph` (never pushed/merged). Per-task commits are fine.

## File Structure

- **Modify `ttr/agent/blitz/recovery.py`** — add `_grid_is_pc_able`/`_board_is_pc_able`, the `_PcHookResult` carrier, the `RecoveryConfig` trigger/re-entry fields, the source-label read in `choose`, and the re-entry branch in `_default_pc_hook`.
- **Modify `tests/test_blitz_recovery.py`** — gate tests, source-label test, re-entry routing test (mocked solver), integration smoke.

No new files; this is a focused re-wire of existing machinery.

---

## Task 1: PC-able gate (`_grid_is_pc_able` / `_board_is_pc_able`) + trigger config

**Files:**
- Modify: `ttr/agent/blitz/recovery.py`
- Test: `tests/test_blitz_recovery.py`

- [ ] **Step 1: Write the failing test** — APPEND to `tests/test_blitz_recovery.py`:

```python
from ttr.agent.placer import empty_grid
from ttr.board import BOARD_COLS as _COLS, BOARD_ROWS as _ROWS
from ttr.agent.blitz.recovery import RecoveryConfig as _RC, _grid_is_pc_able


class PcAbleGateTest(unittest.TestCase):
    def test_low_clean_board_is_pc_able(self):
        grid = empty_grid()
        for col in range(_COLS - 1):  # partial bottom row, height 1, no holes
            grid[_ROWS - 1][col] = True
        self.assertTrue(_grid_is_pc_able(grid, _RC()))

    def test_tall_board_is_not_pc_able(self):
        grid = empty_grid()
        for r in range(_ROWS - 8, _ROWS):  # column 0 stacked 8 high
            grid[r][0] = True
        self.assertFalse(_grid_is_pc_able(grid, _RC()))

    def test_covered_hole_board_is_not_pc_able(self):
        grid = empty_grid()
        grid[_ROWS - 2][0] = True  # filled cell with an empty cell beneath -> covered hole
        self.assertFalse(_grid_is_pc_able(grid, _RC()))

    def test_thresholds_are_configurable(self):
        grid = empty_grid()
        for r in range(_ROWS - 8, _ROWS):
            grid[r][0] = True
        # height 8 is PC-able only if the threshold is raised to >= 8.
        self.assertTrue(_grid_is_pc_able(grid, _RC(pc_trigger_height=8)))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcAbleGateTest -v`
Expected: FAIL — `_grid_is_pc_able` / `pc_trigger_height` not defined.

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/recovery.py`:

(a) Extend the imports. Add to the top import block:

```python
from ..heuristic import max_height
from ..placer import grid_from_board_grid
from .value_eval import covered_cells
```

(b) Add two fields to `RecoveryConfig` (near the existing `value_config`/`disable_pc` fields):

```python
    pc_trigger_height: int = 6
    pc_trigger_max_covered: int = 0
```

(c) Add the gate functions (place them near `_occupied_cell_count`):

```python
def _grid_is_pc_able(grid, config: RecoveryConfig) -> bool:
    """Cheap pre-filter: is the residue low + clean enough to attempt a PC?"""
    return (
        max_height(grid) <= config.pc_trigger_height
        and covered_cells(grid) <= config.pc_trigger_max_covered
    )


def _board_is_pc_able(board, config: RecoveryConfig) -> bool:
    visible = visible_player_board(board, preview_pieces=config.preview_pieces)
    return _grid_is_pc_able(grid_from_board_grid(visible.grid), config)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcAbleGateTest -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): PC-able gate + trigger thresholds"
```

---

## Task 2: Per-result source label in `RecoveryPolicy.choose` + `_PcHookResult`

**Files:**
- Modify: `ttr/agent/blitz/recovery.py`
- Test: `tests/test_blitz_recovery.py`

- [ ] **Step 1: Write the failing test** — APPEND to `tests/test_blitz_recovery.py`:

```python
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

        # _PcResult has .lock + .candidate but no .source -> defaults to "pc".
        policy = RecoveryPolicy(
            pc_hook=lambda board, score_state: _PcResult(("hardDrop",), "4", 1, 1, 4),
            landing_fn=_landing,
        )
        decision = policy.choose(_FakeBoard(occupied_cells=8), score_state=None)
        self.assertEqual(decision.source, "pc")
```

Note: `_FakeLock2`, `_FakeBoard`, `_landing`, `_PcResult` already exist earlier in this test file.

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcHookSourceLabelTest -v`
Expected: FAIL — `_PcHookResult` not defined / source is hardcoded `"pc"`.

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/recovery.py`:

(a) Add the carrier dataclass (near `RecoveryDecision`, after the `@dataclass(frozen=True)` imports are already present):

```python
@dataclass(frozen=True)
class _PcHookResult:
    """A PC-hook result that carries its own source label (e.g. re-entry)."""

    lock: object
    source: str
    pc_plan: object | None = None
```

(b) In `RecoveryPolicy.choose`, change the PC-hook return line from:

```python
            if pc is not None:
                return self._decision(board, pc.lock, "pc", _pc_plan(pc))
```

to:

```python
            if pc is not None:
                return self._decision(
                    board, pc.lock, getattr(pc, "source", "pc"), _pc_plan(pc)
                )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcHookSourceLabelTest -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Verify the existing precedence tests still pass (backward compat)**

Run: `py -3 -m unittest tests.test_blitz_recovery.RecoveryPrecedenceTest -v`
Expected: PASS (the existing `_PcResult` has no `.source`, so it still maps to `"pc"`).

- [ ] **Step 6: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): per-result source label for PC hook results"
```

---

## Task 3: Re-entry branch in `_default_pc_hook` + re-entry config

**Files:**
- Modify: `ttr/agent/blitz/recovery.py`
- Test: `tests/test_blitz_recovery.py`

- [ ] **Step 1: Write the failing test** — APPEND to `tests/test_blitz_recovery.py`:

```python
import unittest.mock as _mock


class _FakeBridgeCandidate:
    def __init__(self, inputs, solved, tested):
        self.lock = _FakeLock2(inputs)
        self.solved_tails = solved
        self.tested_tails = tested


# Deterministic queue: first piece is I, so a flat hard-drop gives a non-empty,
# height-1, hole-free board (S/Z would create a covered hole and not be PC-able).
_PCABLE_QUEUE = ["I", "L", "J", "O", "T", "S", "Z"] * 5


def _pcable_board():
    from ttr.agent.cost import replay_inputs

    return replay_inputs(Board(list(_PCABLE_QUEUE)), ("hardDrop",))


class PcReentryHookTest(unittest.TestCase):
    def test_reentry_fires_on_nonempty_pcable_board(self):
        import ttr.agent.blitz.recovery as rec

        board = _pcable_board()
        self.assertGreater(rec._occupied_cell_count(board), 0)
        self.assertTrue(rec._board_is_pc_able(board, rec.RecoveryConfig()))

        state = rec._CommitmentState()
        config = rec.RecoveryConfig()
        fake = _FakeBridgeCandidate(("moveLeft", "hardDrop"), 7, 12)
        with _mock.patch.object(rec, "choose_rust_pc_bridge_lock", return_value=fake):
            result = rec._default_pc_hook(board, config, state)
        self.assertIsNotNone(result)
        self.assertEqual(result.source, "pc-reentry:7/12")
        self.assertEqual(result.lock.input_sequence, ("moveLeft", "hardDrop"))

    def test_no_reentry_when_not_pcable(self):
        import ttr.agent.blitz.recovery as rec

        board = _pcable_board()
        state = rec._CommitmentState()
        # Force "not PC-able" by setting the height threshold below the residue.
        config = rec.RecoveryConfig(pc_trigger_height=0)
        with _mock.patch.object(rec, "choose_rust_pc_bridge_lock", return_value=None) as m:
            result = rec._default_pc_hook(board, config, state)
        self.assertIsNone(result)
        m.assert_not_called()  # the gate must prevent the expensive solve

    def test_disable_pc_skips_reentry(self):
        import ttr.agent.blitz.recovery as rec

        board = _pcable_board()
        state = rec._CommitmentState()
        config = rec.RecoveryConfig(disable_pc=True)
        with _mock.patch.object(rec, "choose_rust_pc_bridge_lock") as m:
            result = rec._default_pc_hook(board, config, state)
        self.assertIsNone(result)
        m.assert_not_called()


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
```

Note: `replay_inputs`, `Board`, and `generate_sequence` are imported earlier in this test file; `_pcable_board` imports `replay_inputs` locally to be self-contained.

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcReentryHookTest -v`
Expected: FAIL — `_default_pc_hook` returns `None` on the non-empty board (re-entry branch not implemented; `_PcHookResult` not returned).

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/recovery.py`:

(a) Add two re-entry config fields to `RecoveryConfig` (next to the trigger fields from Task 1):

```python
    pc_reentry_bridge_locks: int = 2
    pc_reentry_max_states: int = 2_000
```

(b) Replace the tail of `_default_pc_hook` — specifically the block:

```python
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
```

with this (opener path when empty; re-entry path when non-empty + PC-able):

```python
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

    # Non-empty: attempt a PC re-entry only when the residue is PC-able.
    if not _board_is_pc_able(board, config):
        return None
    candidate = choose_rust_pc_bridge_lock(
        board,
        unseen_length=config.bridge_unseen_length,
        continuation_limit=config.bridge_tail_limit,
        first_candidate_limit=config.bridge_first_candidate_limit,
        min_probability=config.bridge_min_probability,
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
    if candidate is None:
        return None
    return _PcHookResult(
        lock=candidate.lock,
        source=f"pc-reentry:{candidate.solved_tails}/{candidate.tested_tails}",
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcReentryHookTest -v`
Expected: PASS (3 tests).

- [ ] **Step 4b: Run the slow integration smoke once**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcReentryIntegrationTest -v`
Expected: PASS (1 test; shells out to the Rust bridge solver at a tiny budget — allow a few seconds, or up to a minute on a cold cargo build).

- [ ] **Step 5: Run the fast recovery + value suites (no slow solver tests)**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcAbleGateTest tests.test_blitz_recovery.PcHookSourceLabelTest tests.test_blitz_recovery.PcReentryHookTest tests.test_blitz_recovery.RecoveryPrecedenceTest tests.test_blitz_recovery.CommitmentLogicTest tests.test_blitz_value_eval tests.test_blitz_value_policy -v`
Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): gated PC re-entry from non-empty PC-able boards"
```

---

## Task 4: Stage (b′) measurement + threshold sweep (manual)

**Files:** none committed (throwaway driver at repo root; delete after).

- [ ] **Step 1: Write the driver**

Create `pcreentry_measure.py` at repo root (do NOT commit):

```python
# pcreentry_measure.py (throwaway)
from time import perf_counter

from ttr.agent.blitz.benchmark import (
    evaluate_recovery_seed,
    load_replay_baseline,
    random_blitz_seeds,
)
from ttr.agent.blitz.recovery import RecoveryConfig

baseline = load_replay_baseline("data/blitz")
seeds = random_blitz_seeds(3, rng_seed=2026)  # same seeds as prior probes

configs = {
    "h6/bl2 (default)": RecoveryConfig(),
    "h4/bl1": RecoveryConfig(pc_trigger_height=4, pc_reentry_bridge_locks=1),
    "h8/bl2": RecoveryConfig(pc_trigger_height=8, pc_reentry_bridge_locks=2),
}
for label, cfg in configs.items():
    print(f"\n=== {label} ===", flush=True)
    for seed in seeds:
        t0 = perf_counter()
        ev = evaluate_recovery_seed(seed, config=cfg)
        print(f"  seed={seed} score={ev.score:,} PCs={ev.pc_count} "
              f"streak={ev.longest_pc_streak} pieces={ev.pieces_placed} "
              f"frames={ev.total_frames}/7200 wall={perf_counter()-t0:.0f}s "
              f"src={ev.source_counts}", flush=True)

print(f"\nreplay baseline: mean={baseline.mean_score:,.0f} "
      f"min/max={baseline.min_score:,}/{baseline.max_score:,}", flush=True)
print("stage(a) value-only baseline was ~866K mean, 0.7 PCs/game.", flush=True)
```

- [ ] **Step 2: Run it (in the background — slow)**

Run: `py -3 pcreentry_measure.py`

Expected: per-config, per-seed lines. **Success criteria vs stage (a) (~866K, 0.7 PCs):** PC count ≫ 0.7, `longest_pc_streak > 1`, mean score meaningfully above 866K, and `src` shows a non-trivial `pc-reentry` bucket. **Watch runtime** — if wall time per game blows up far past stage (a) (~20 min), that's the thrash/too-slow signal from the spec (§3) indicating explicit commitment is needed; record it.

- [ ] **Step 3: Interpret + record**

Pick the config with the best mean score at acceptable runtime. Record results (and any thrash/slowness) in memory `blitz-recovery-setup.md`. If the best config beats stage (a), Spec 2 succeeded; if PCs still don't recur, note the failure mode for follow-up (commitment, gate tuning, or budget).

- [ ] **Step 4: Clean up**

```bash
rm pcreentry_measure.py    # PowerShell: Remove-Item pcreentry_measure.py
```

No commit (throwaway).

---

## Final verification

- [ ] Run the new + adjacent fast tests:

Run: `py -3 -m unittest tests.test_blitz_recovery.PcAbleGateTest tests.test_blitz_recovery.PcHookSourceLabelTest tests.test_blitz_recovery.PcReentryHookTest tests.test_blitz_value_eval tests.test_blitz_value_policy -v`
Expected: all PASS.

- [ ] Confirm only `recovery.py` + `tests/test_blitz_recovery.py` changed (plus the throwaway driver, deleted). The `ttr/agent/blitz/` module stays committed-locally on this branch (not pushed).

---

## Notes on scope

- Spec 2 builds the gated re-entry only. **Stateless re-entry** (re-solve each PC-able piece) is implemented first; explicit commitment is added only if Task 4 shows thrash or excessive slowness (spec §3).
- Out of scope (Spec 3): the family-graph `sustain_value(hold, phase)` term in `eval_value`, and steering *which* PC lands in a good `(hold, phase)` family.
- Do NOT change the value layer (`value_eval.py` / `value_policy.py`) or the opener PC path in this plan.
