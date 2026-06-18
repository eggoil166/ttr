# Parity/Feasibility-Aware PC-Able Gate + Findability Funnel — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a sound (necessary-condition) parity/piece-count gate in front of the PC re-entry solver, plus per-piece funnel instrumentation, so one probe game reveals whether PC findability is gated by recognition or by reachability — without regressing the value baseline.

**Architecture:** A new pure module `pc_feasibility.py` computes the gate arithmetic. `recovery.py`'s existing `_grid_is_pc_able` ANDs it onto the current height/covered check, and `_default_pc_hook` records a `PcFunnel` of counters at every gate level. `benchmark.py` surfaces the funnel; `tuning.py` exposes the mode knob; an untracked `probe_pc_funnel.py` runs it.

**Tech Stack:** Python 3, `unittest` (run via `py -3 -m unittest`), existing `ttr.agent.blitz` module. Branch `blitz-family-graph`, commit locally per task — never push.

---

## Key derivation (read before starting)

A PC clears `L` full rows: `occupied + 4·P = 10·L` for `P` placed tetrominoes.
- `occupied` is always even; on a *real* board it is always even by construction (every piece adds 4, every clear removes a multiple of 10), so the pure-parity test passes ~everything in real play. **The discriminating filter is piece-count feasibility:** there must exist an integer `L ≥ max_height` with `(10L − occupied)` divisible by 4 and `P = (10L − occupied)/4 ∈ [0, available_pieces]`. This rejects boards too tall to PC within the pieces we can see — the real cooldown-saver.
- Both tests are **necessary conditions** — they never reject a board from which a PC genuinely exists.

## File structure

- **Create** `ttr/agent/blitz/pc_feasibility.py` — pure gate arithmetic + `FeasibilityMode`.
- **Modify** `ttr/agent/blitz/recovery.py` — config knob, gate wiring, `PcFunnel`, hook instrumentation, policy exposure.
- **Modify** `ttr/agent/blitz/benchmark.py` — surface `pc_funnel` on `RecoverySeedEvaluation`.
- **Modify** `ttr/agent/blitz/tuning.py` — mirror `pc_feasibility_mode`.
- **Create** `tests/test_pc_feasibility.py` — truth-table unit tests.
- **Modify** `tests/test_blitz_recovery.py` — update existing gate tests, add parity/funnel tests.
- **Modify** `tests/test_blitz_tuning.py` — assert knob flows.
- **Modify** `tests/test_blitz_recovery_bench.py` — assert funnel surfaced.
- **Create** `probe_pc_funnel.py` (untracked, repo root) — probe driver.

---

## Task 1: Pure feasibility module

**Files:**
- Create: `ttr/agent/blitz/pc_feasibility.py`
- Test: `tests/test_pc_feasibility.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_pc_feasibility.py`:

```python
import unittest

from ttr.agent.blitz.pc_feasibility import (
    FeasibilityMode,
    pc_feasible,
    pc_funnel_levels,
)


class PcFeasibilityTest(unittest.TestCase):
    def test_off_mode_always_true(self):
        self.assertTrue(pc_feasible(9, 3, 7, FeasibilityMode.OFF))
        self.assertTrue(pc_feasible(7, 5, 7, FeasibilityMode.OFF))

    def test_parity_rejects_odd_accepts_even(self):
        self.assertFalse(pc_feasible(9, 1, 7, FeasibilityMode.PARITY))
        self.assertTrue(pc_feasible(8, 1, 7, FeasibilityMode.PARITY))

    def test_piececount_rejects_odd(self):
        self.assertFalse(pc_feasible(9, 1, 7, FeasibilityMode.PARITY_PIECECOUNT))

    def test_piececount_accepts_feasible_even(self):
        # occupied=8, L=2 -> P=(20-8)/4=3 <= 7
        self.assertTrue(pc_feasible(8, 1, 7, FeasibilityMode.PARITY_PIECECOUNT))

    def test_piececount_respects_available_pieces(self):
        # height-6 board, 8 cells: needs L>=6 -> P=(60-8)/4=13 pieces.
        self.assertFalse(pc_feasible(8, 6, 7, FeasibilityMode.PARITY_PIECECOUNT))
        self.assertTrue(pc_feasible(8, 6, 13, FeasibilityMode.PARITY_PIECECOUNT))

    def test_piececount_respects_max_height(self):
        # height-2, 8 cells: L=2 -> P=3 feasible.
        self.assertTrue(pc_feasible(8, 2, 7, FeasibilityMode.PARITY_PIECECOUNT))

    def test_funnel_levels_reports_both_dimensions(self):
        self.assertEqual(pc_funnel_levels(8, 1, 7), (True, True))
        self.assertEqual(pc_funnel_levels(9, 1, 7), (False, False))
        # parity ok but piececount infeasible (too tall for the pieces):
        self.assertEqual(pc_funnel_levels(8, 6, 7), (True, False))

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            pc_feasible(8, 1, 7, "bogus")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_pc_feasibility -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ttr.agent.blitz.pc_feasibility'`.

- [ ] **Step 3: Write minimal implementation**

Create `ttr/agent/blitz/pc_feasibility.py`:

```python
from __future__ import annotations


class FeasibilityMode:
    """How strict the PC-able gate's parity/feasibility test is."""

    OFF = "off"
    PARITY = "parity"
    PARITY_PIECECOUNT = "parity_piececount"


def _piececount_feasible(occupied: int, max_height: int, available_pieces: int) -> bool:
    # Need an integer L >= max_height with occupied + 4*P = 10*L and
    # P = (10L - occupied)/4 in [0, available_pieces].
    upper = (occupied + 4 * available_pieces) // 10
    for lines in range(max(max_height, 0), upper + 1):
        remaining = 10 * lines - occupied
        if remaining < 0 or remaining % 4 != 0:
            continue
        if 0 <= remaining // 4 <= available_pieces:
            return True
    return False


def pc_funnel_levels(
    occupied: int, max_height: int, available_pieces: int
) -> tuple[bool, bool]:
    """Return (parity_ok, piececount_ok) — cumulative necessary-condition levels."""
    parity_ok = occupied % 2 == 0
    piececount_ok = parity_ok and _piececount_feasible(
        occupied, max_height, available_pieces
    )
    return parity_ok, piececount_ok


def pc_feasible(
    occupied: int, max_height: int, available_pieces: int, mode: str
) -> bool:
    """Necessary-condition gate: never rejects a genuinely PC-able residue."""
    if mode == FeasibilityMode.OFF:
        return True
    parity_ok, piececount_ok = pc_funnel_levels(occupied, max_height, available_pieces)
    if mode == FeasibilityMode.PARITY:
        return parity_ok
    if mode == FeasibilityMode.PARITY_PIECECOUNT:
        return piececount_ok
    raise ValueError(f"unknown feasibility mode: {mode!r}")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_pc_feasibility -v`
Expected: PASS (8 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/pc_feasibility.py tests/test_pc_feasibility.py
git commit -m "feat(blitz): pure parity/piece-count PC feasibility gate"
```

---

## Task 2: Wire the gate into recovery's `_grid_is_pc_able`

**Files:**
- Modify: `ttr/agent/blitz/recovery.py` (RecoveryConfig, helpers, `_grid_is_pc_able`)
- Test: `tests/test_blitz_recovery.py` (update `PcAbleGateTest`, add `PcParityGateTest`)

- [ ] **Step 1: Write the failing test**

In `tests/test_blitz_recovery.py`, REPLACE the existing `PcAbleGateTest` class (currently near line 301) with this isolated-dimension version, and ADD `PcParityGateTest` after it:

```python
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
        # Passes height(<=6)/covered(0) but needs >7 pieces to PC -> rejected.
        self.assertFalse(_grid_is_pc_able(grid, _RC()))
        self.assertTrue(_grid_is_pc_able(grid, _RC(pc_feasibility_mode="off")))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcParityGateTest -v`
Expected: FAIL — `TypeError: __init__() got an unexpected keyword argument 'pc_feasibility_mode'` (config field not added yet).

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/recovery.py`:

(a) Add the import near the other `.` imports (after the `from .value_policy import ...` line):

```python
from .pc_feasibility import FeasibilityMode, pc_feasible, pc_funnel_levels
```

(b) In `RecoveryConfig`, add this field after `pc_reentry_cooldown: int = 7`:

```python
    pc_feasibility_mode: str = FeasibilityMode.PARITY_PIECECOUNT
```

(c) Add these helpers just above `_grid_is_pc_able`:

```python
def _available_pieces(config: RecoveryConfig) -> int:
    return config.preview_pieces + 1 + (1 if config.allow_hold else 0)


def _grid_occupied(grid) -> int:
    return sum(1 for row in grid for cell in row if cell)
```

(d) Replace the body of `_grid_is_pc_able` with:

```python
def _grid_is_pc_able(grid, config: RecoveryConfig) -> bool:
    """Cheap pre-filter: low + clean AND parity/piece-count feasible."""
    if max_height(grid) > config.pc_trigger_height:
        return False
    if covered_cells(grid) > config.pc_trigger_max_covered:
        return False
    return pc_feasible(
        _grid_occupied(grid),
        max_height(grid),
        _available_pieces(config),
        config.pc_feasibility_mode,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcAbleGateTest tests.test_blitz_recovery.PcParityGateTest -v`
Expected: PASS (7 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): AND parity/piece-count feasibility onto the PC-able gate"
```

---

## Task 3: Funnel instrumentation + policy exposure

**Files:**
- Modify: `ttr/agent/blitz/recovery.py` (`PcFunnel`, `_CommitmentState`, `_visible_grid`, `_default_pc_hook`, `with_defaults`, `pc_funnel` property)
- Test: `tests/test_blitz_recovery.py` (add `PcFunnelTest`)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_blitz_recovery.py` (before the `if __name__` block):

```python
class PcFunnelTest(unittest.TestCase):
    def test_funnel_records_levels_on_a_feasible_board(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock

        board = _pcable_board()  # 4 cells: even + piece-count feasible
        state = rec._CommitmentState()
        with mock.patch.object(rec, "solve_rust_pc_bridge", return_value=None):
            rec._default_pc_hook(board, rec.RecoveryConfig(), state)
        f = state.funnel
        self.assertEqual(f.gate_height_covered, 1)
        self.assertEqual(f.gate_parity, 1)
        self.assertEqual(f.gate_piececount, 1)
        self.assertEqual(f.solve_attempt, 1)
        self.assertEqual(f.solve_fail, 1)

    def test_gate_fail_does_not_set_cooldown(self):
        import ttr.agent.blitz.recovery as rec
        import unittest.mock as mock

        board = _pcable_board()
        state = rec._CommitmentState()
        with mock.patch.object(rec, "solve_rust_pc_bridge") as solve, mock.patch.object(
            rec, "pc_feasible", return_value=False
        ):
            result = rec._default_pc_hook(board, rec.RecoveryConfig(), state)
        self.assertIsNone(result)
        self.assertEqual(state.cooldown, 0)
        solve.assert_not_called()

    def test_with_defaults_exposes_funnel(self):
        from ttr.agent.blitz.recovery import RecoveryPolicy, PcFunnel

        policy = RecoveryPolicy.with_defaults()
        self.assertIsInstance(policy.pc_funnel, PcFunnel)
        self.assertEqual(policy.pc_funnel.solve_attempt, 0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcFunnelTest -v`
Expected: FAIL — `AttributeError: '_CommitmentState' object has no attribute 'funnel'`.

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/recovery.py`:

(a) Change the dataclasses import at the top from `from dataclasses import dataclass` to:

```python
from dataclasses import dataclass, field
```

(b) Add `PcFunnel` and a `funnel` field on `_CommitmentState`. Replace the existing `_CommitmentState` definition with:

```python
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

    def items(self) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(vars(self).items()))


@dataclass
class _CommitmentState:
    signature: tuple[int, ...] = ()
    max_locks: int = 0
    start_lock_count: int = 0
    active: bool = False
    queued: tuple = ()
    cooldown: int = 0
    funnel: PcFunnel = field(default_factory=PcFunnel)
```

(c) Add a `_visible_grid` helper just above `_grid_is_pc_able`, and rewrite `_board_is_pc_able` to use it (DRY):

```python
def _visible_grid(board, config: RecoveryConfig):
    visible = visible_player_board(board, preview_pieces=config.preview_pieces)
    return grid_from_board_grid(visible.grid)
```

Replace the body of `_board_is_pc_able` with:

```python
def _board_is_pc_able(board, config: RecoveryConfig) -> bool:
    return _grid_is_pc_able(_visible_grid(board, config), config)
```

(d) Replace the non-empty re-entry block at the end of `_default_pc_hook` (the block starting `# Non-empty: attempt a COMMITTED PC re-entry ...` through the final `return None`) with:

```python
    # Non-empty: attempt a COMMITTED PC re-entry when PC-able and off cooldown.
    grid = _visible_grid(board, config)
    funnel = state.funnel
    occ = _grid_occupied(grid)
    mh = max_height(grid)
    avail = _available_pieces(config)
    height_covered_ok = (
        mh <= config.pc_trigger_height
        and covered_cells(grid) <= config.pc_trigger_max_covered
    )
    if height_covered_ok:
        funnel.gate_height_covered += 1
        parity_ok, piececount_ok = pc_funnel_levels(occ, mh, avail)
        if parity_ok:
            funnel.gate_parity += 1
        if piececount_ok:
            funnel.gate_piececount += 1
    gate = height_covered_ok and pc_feasible(occ, mh, avail, config.pc_feasibility_mode)
    if gate and state.cooldown == 0:
        funnel.solve_attempt += 1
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
            funnel.solve_success += 1
            state.queued = tuple(result.bridge_locks) + tuple(result.pc_locks)
            emitted = _emit_queued(board, state, config)
            if emitted is not None:
                return emitted
        else:
            funnel.solve_fail += 1
            state.cooldown = config.pc_reentry_cooldown
            return None
    elif gate and state.cooldown > 0:
        funnel.cooldown_skip += 1
    if state.cooldown > 0:
        state.cooldown -= 1
    return None
```

(e) In `RecoveryPolicy.with_defaults`, capture the state on the policy. Replace the `return cls(...)` at the end of `with_defaults` with:

```python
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
```

(f) Add a `pc_funnel` property to `RecoveryPolicy` (e.g. right after the `choose` method):

```python
    @property
    def pc_funnel(self) -> "PcFunnel":
        state = getattr(self, "_commitment_state", None)
        return state.funnel if state is not None else PcFunnel()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `py -3 -m unittest tests.test_blitz_recovery.PcFunnelTest tests.test_blitz_recovery.CommittedReentryTest tests.test_blitz_recovery.CommitQueueTest -v`
Expected: PASS (all). (Re-runs the existing commit/cooldown tests to confirm the rewrite preserved behavior.)

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): PC findability funnel + cooldown-only-on-real-failure"
```

---

## Task 4: Surface the funnel through the benchmark

**Files:**
- Modify: `ttr/agent/blitz/benchmark.py` (`RecoverySeedEvaluation`, `evaluate_recovery_seed`)
- Test: `tests/test_blitz_recovery_bench.py` (extend `RecoveryEvaluationTest`)

- [ ] **Step 1: Write the failing test**

In `tests/test_blitz_recovery_bench.py`, add this assertion at the END of the existing `test_single_seed_produces_score_and_sustain_stats` method:

```python
        self.assertIsInstance(evaluation.pc_funnel, tuple)
        for name, count in evaluation.pc_funnel:
            self.assertIsInstance(name, str)
            self.assertIsInstance(count, int)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery_bench.RecoveryEvaluationTest -v`
Expected: FAIL — `AttributeError: 'RecoverySeedEvaluation' object has no attribute 'pc_funnel'`.

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/benchmark.py`:

(a) Add a field to `RecoverySeedEvaluation` (after `source_counts: tuple[tuple[str, int], ...]`):

```python
    pc_funnel: tuple[tuple[str, int], ...] = ()
```

(b) In `evaluate_recovery_seed`, change the `return RecoverySeedEvaluation(...)` to include the funnel read from the policy (the `policy` local is already in scope):

```python
        source_counts=tuple(sorted(sources.items())),
        pc_funnel=policy.pc_funnel.items(),
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery_bench.RecoveryEvaluationTest -v`
Expected: PASS (slow — runs a 40-piece game at tiny budget; ~tens of seconds).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/benchmark.py tests/test_blitz_recovery_bench.py
git commit -m "feat(blitz): surface PC findability funnel on RecoverySeedEvaluation"
```

---

## Task 5: Mirror the mode knob in `BlitzTuning`

**Files:**
- Modify: `ttr/agent/blitz/tuning.py`
- Test: `tests/test_blitz_tuning.py`

- [ ] **Step 1: Write the failing test**

In `tests/test_blitz_tuning.py`, add to `BlitzTuningTest`:

```python
    def test_feasibility_mode_flows(self):
        cfg = BlitzTuning().to_recovery_config()
        self.assertEqual(cfg.pc_feasibility_mode, "parity_piececount")
        cfg2 = BlitzTuning(pc_feasibility_mode="off").to_recovery_config()
        self.assertEqual(cfg2.pc_feasibility_mode, "off")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_tuning.BlitzTuningTest.test_feasibility_mode_flows -v`
Expected: FAIL — `TypeError: __init__() got an unexpected keyword argument 'pc_feasibility_mode'`.

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/tuning.py`:

(a) Add the import after the existing imports:

```python
from .pc_feasibility import FeasibilityMode
```

(b) Add a field to `BlitzTuning` after `pc_reentry_cooldown: int = 7`:

```python
    pc_feasibility_mode: str = FeasibilityMode.PARITY_PIECECOUNT
```

(c) In `to_recovery_config`, pass it through — add to the `RecoveryConfig(...)` call:

```python
            pc_feasibility_mode=self.pc_feasibility_mode,
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_tuning -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/tuning.py tests/test_blitz_tuning.py
git commit -m "feat(blitz): expose pc_feasibility_mode in BlitzTuning"
```

---

## Task 6: Probe driver script

**Files:**
- Create: `probe_pc_funnel.py` (repo root, untracked)

- [ ] **Step 1: Create the probe script**

Create `probe_pc_funnel.py`:

```python
"""Probe the PC findability funnel on 1-2 seeds. Run in the background.

    py -3 probe_pc_funnel.py parity_piececount 255808013 686087737

Prints score / pc_count / longest_streak / source_counts / pc_funnel per seed so
we can read whether re-entry fires and where the funnel collapses.
"""
import sys

from ttr.agent.blitz.benchmark import evaluate_recovery_seed
from ttr.agent.blitz.recovery import RecoveryConfig


def main(argv):
    mode = argv[1] if len(argv) > 1 else "parity_piececount"
    seeds = [int(s) for s in argv[2:]] or [255808013, 686087737]
    config = RecoveryConfig(pc_feasibility_mode=mode)
    print(f"mode={mode}")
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

Run: `py -3 -c "import probe_pc_funnel"`
Expected: no output, exit 0 (imports cleanly).

- [ ] **Step 3: Commit**

The module dir is untracked WIP; `probe_pc_funnel.py` is a throwaway probe and need not be committed. If you do commit it:

```bash
git add probe_pc_funnel.py
git commit -m "chore(blitz): PC findability funnel probe driver"
```

---

## Task 7: Full regression + probe run

- [ ] **Step 1: Run the full affected test suite**

Run: `py -3 -m unittest tests.test_pc_feasibility tests.test_blitz_recovery tests.test_blitz_tuning tests.test_blitz_recovery_bench -v`
Expected: all PASS. (The bench module includes slow real-solver tests; allow a few minutes.)

- [ ] **Step 2: Background probe — funnel at default mode**

Run (in the background; you'll be notified on completion):
`py -3 probe_pc_funnel.py parity_piececount 255808013 686087737`

Compare against an `off`-mode run to confirm the gate behaves and to read the funnel:
`py -3 probe_pc_funnel.py off 255808013`

- [ ] **Step 3: Interpret**

- `gate_piececount` ≫ `solve_success` ≈ 0 → recognition/budget problem → next lever budget/shape steering.
- `gate_parity` ≈ `gate_height_covered` (expected — real boards are always even) and `gate_piececount` much smaller → the piece-count test is doing the filtering.
- Few boards reach `gate_piececount` at all → reachability problem → next lever value-layer steering (Spec 3).
- `solve_success > 0` and `pc-reentry` appears in sources → re-entry is alive; proceed to tune for recurrence.

Record the numbers in the `blitz-recovery-setup` memory.

---

## Self-review notes

- **Spec coverage:** pc_feasibility module (Task 1) ✓; gate wiring + config knob (Task 2) ✓; funnel + cooldown-fix + policy exposure (Task 3) ✓; benchmark surfacing (Task 4) ✓; tuning knob (Task 5) ✓; probe (Task 6) ✓; read-the-result (Task 7) ✓.
- **Soundness:** the gate only ANDs necessary conditions; mode `off` restores exact current behavior, so the ~866K baseline cannot regress.
- **Type consistency:** `FeasibilityMode` string constants used identically across modules; `pc_feasible(occupied, max_height, available_pieces, mode)` / `pc_funnel_levels(occupied, max_height, available_pieces)` signatures match every call site; `PcFunnel.items()` returns `tuple[tuple[str, int], ...]` consumed as `pc_funnel` everywhere.
- **Note recorded in derivation:** real boards always have even `occupied`, so `parity` mode ≈ `off` in live play; the discriminating filter is piece-count feasibility. The funnel will confirm this empirically.
