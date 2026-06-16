# BLITZ Value-Driven Recovery Layer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `RecoveryPolicy`'s weak fallback with a Cold-Clear-style value-driven placement layer (board quality + BLITZ clear rewards + T-slot setup detection + PC-able bias) so the bot survives a full 2-minute game, scores via all-spin/tetris, and funnels back toward PC chains.

**Architecture:** A pure board evaluator (`value_eval.py`) of small, independently-tested feature functions over a `Grid`, combined by `eval_value`; a receding-horizon beam controller (`value_policy.py`) that ranks `cached_legal_locks` by accumulated clear reward + terminal state value; and integration that makes the value controller `RecoveryPolicy`'s fallback (PC chaining stays primary). Weights seeded from Cold Clear, retargeted to BLITZ score.

**Tech Stack:** Python 3 (stdlib `dataclasses`), existing `ttr` board/score/heuristic/search machinery. Tests run with `py -3 -m unittest` (no pytest). Windows.

---

## Background facts the implementer needs

- **Grid:** `from ttr.agent.placer import Grid` — `Grid = list[list[bool]]`, indexed `grid[row][col]`, `row 0` = TOP of the board, `row BOARD_ROWS-1` = BOTTOM. `True` = filled. `from ttr.board import BOARD_COLS, BOARD_ROWS` (10 × 20). "Above" = smaller row index; "below" = larger row index.
- **Reusable eval helpers** in `ttr/agent/heuristic.py` (operate on `Grid`): `col_height(grid, col)` (= `BOARD_ROWS - first_filled_row`, 0 if empty column), `max_height(grid)`, `aggregate_height(grid)`, `surface_bumpiness(grid, well_col)` (sum of |adjacent height diffs| over non-well columns), `well_depth(grid, well_col)`, `hole_count(grid)`.
- **`LegalLock`** (`ttr/agent/input_planner.py`): `.input_sequence: tuple[str,...]`, `.frames: int`, `.kappa: int`, `.lines_cleared: int`, `.new_grid: Grid` (resulting grid after the lock + any line clears), `.board: Board` (post-lock board; `.board.lock_metadata[-1]` has `.spin_kind: SpinKind`, `.all_clear: bool`, `.lines_cleared: int`).
- **`cached_legal_locks(board, *, allow_hold, handling)`** (`ttr/agent/input_planner.py`) → `list[LegalLock]` of all legal placements (incl. hold). `from ttr.agent.cost import DEFAULT_HANDLING, HandlingProfile`.
- **Spin/scoring:** `from ttr.board import SpinKind` → `SpinKind.NONE | SpinKind.MINI | SpinKind.FULL`. `from ttr.agent.blitz_score import is_difficult_clear` → `is_difficult_clear(lines_cleared, spin_kind) -> bool` (True for tetris or any spin with lines>0).
- **Existing beam pattern** to mirror: `ttr/agent/search.py::beam_search_40l_any` (receding-horizon over `cached_legal_locks`, accumulates a score, keeps top-`width`, returns first lock of best line).
- **Phase-1 recovery policy** (`ttr/agent/blitz/recovery.py`): `RecoveryPolicy.with_defaults(config)` wires `pc_hook`/`bridge_hook`/`fallback_hook`. This plan swaps the fallback hook to the value controller and removes bridge from the default precedence (keeps the seam, default off). `RecoveryConfig` is the small config dataclass.
- **Commit policy:** the `ttr/agent/blitz/` module is committed locally on branch `blitz-family-graph` for this work (never pushed/merged). Each task's commit is fine; do not push.

## File Structure

- **Create `ttr/agent/blitz/value_eval.py`** — pure board evaluator: `ValueWeights`, dynamic-well selection, board-quality features (hole taxonomy, tiered height, transitions, bumpiness, well, b2b), clear reward, T-slot detection, PC-proximity, and `eval_value`/`state_value`. ~250 lines.
- **Create `ttr/agent/blitz/value_policy.py`** — `ValueConfig`, `choose_value_lock` beam controller. ~90 lines.
- **Modify `ttr/agent/blitz/recovery.py`** — add `value_config` to `RecoveryConfig`; make the default fallback hook call `choose_value_lock`; drop bridge from default precedence (seam retained).
- **Modify `ttr/agent/blitz/benchmark.py`** — surface value-layer source buckets (no structural change; the existing `_source_bucket` already handles them).
- **Create `tests/test_blitz_value_eval.py`** and **`tests/test_blitz_value_policy.py`**.

A note on grid construction in tests: build a `Grid` with `from ttr.agent.placer import empty_grid` then set cells `grid[row][col] = True`. Remember row 0 is the top, so a "floor" cell is `grid[BOARD_ROWS-1][col] = True`.

---

## Task 1: `ValueWeights` + dynamic well + tiered height

**Files:**
- Create: `ttr/agent/blitz/value_eval.py`
- Test: `tests/test_blitz_value_eval.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_blitz_value_eval.py
import unittest

from ttr.board import BOARD_COLS, BOARD_ROWS
from ttr.agent.placer import empty_grid
from ttr.agent.blitz.value_eval import ValueWeights, choose_well, tiered_height_penalty


class WellAndHeightTest(unittest.TestCase):
    def test_choose_well_picks_shortest_column(self):
        grid = empty_grid()
        # Fill the bottom row in every column except column 3, then stack col 0.
        for col in range(BOARD_COLS):
            if col != 3:
                grid[BOARD_ROWS - 1][col] = True
        grid[BOARD_ROWS - 2][0] = True  # col 0 taller
        self.assertEqual(choose_well(grid), 3)  # the empty column is shortest

    def test_choose_well_ties_pick_lowest_index(self):
        grid = empty_grid()  # all columns height 0
        self.assertEqual(choose_well(grid), 0)

    def test_tiered_height_penalty_escalates(self):
        weights = ValueWeights()
        # max-height 5 -> only base height term; 12 -> base + top_half; 17 -> + top_quarter
        low = tiered_height_penalty(5, weights)
        mid = tiered_height_penalty(12, weights)
        high = tiered_height_penalty(17, weights)
        self.assertLess(mid, low)   # more negative
        self.assertLess(high, mid)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_value_eval -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ttr.agent.blitz.value_eval'`.

- [ ] **Step 3: Write minimal implementation**

```python
# ttr/agent/blitz/value_eval.py
from __future__ import annotations

from dataclasses import dataclass

from ttr.board import BOARD_COLS, BOARD_ROWS
from ..heuristic import col_height
from ..placer import Grid


@dataclass(frozen=True)
class ValueWeights:
    """Cold-Clear-seeded feature weights, retargeted to BLITZ score. Tunable."""

    # Board quality (penalties are negative).
    height: float = -39.0
    top_half: float = -150.0       # extra penalty for height above 10
    top_quarter: float = -511.0    # severe penalty for height above 15
    bumpiness: float = -24.0
    bumpiness_sq: float = -7.0
    row_transitions: float = -5.0
    cavity_cells: float = -173.0   # enclosed holes (deadly)
    cavity_cells_sq: float = -3.0
    overhang_cells: float = -34.0  # overhangs (mild — they permit spins)
    covered_cells: float = -17.0   # filled cells stacked over a hole
    well_depth: float = 57.0
    max_well_depth: int = 17
    back_to_back: float = 52.0     # transient: b2b currently active

    # Clear rewards (transient, applied to the lock that clears).
    clear1: float = -143.0
    clear2: float = -100.0
    clear3: float = -58.0
    clear4: float = 390.0
    tspin1: float = 121.0
    tspin2: float = 410.0
    tspin3: float = 602.0
    mini_tspin1: float = -158.0
    mini_tspin2: float = -93.0
    perfect_clear: float = 999.0
    b2b_clear: float = 104.0       # bonus when a difficult clear continues b2b

    # PC-able / clean-board bias (reward, positive).
    pc_proximity: float = 6.0


def choose_well(grid: Grid) -> int:
    """The dynamic well = the shortest column (lowest index on a tie)."""
    best_col = 0
    best_height = col_height(grid, 0)
    for col in range(1, BOARD_COLS):
        height = col_height(grid, col)
        if height < best_height:
            best_height = height
            best_col = col
    return best_col


def tiered_height_penalty(max_h: int, weights: ValueWeights) -> float:
    penalty = weights.height * max_h
    if max_h > 10:
        penalty += weights.top_half * (max_h - 10)
    if max_h > 15:
        penalty += weights.top_quarter * (max_h - 15)
    return penalty
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_value_eval -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/value_eval.py tests/test_blitz_value_eval.py
git commit -m "feat(blitz): value-eval weights, dynamic well, tiered height"
```

---

## Task 2: Hole taxonomy + row transitions

**Files:**
- Modify: `ttr/agent/blitz/value_eval.py`
- Test: `tests/test_blitz_value_eval.py`

Definitions (column-scan, top to bottom):
- **covered_cells**: filled cells that have at least one empty cell somewhere below them in the same column (they "cover" a hole).
- **cavity_cells**: empty cells whose cell directly above (`row-1`) is filled — immediately-enclosed holes.
- **overhang_cells**: empty cells that lie below a filled cell in the column (a hole) but whose cell directly above is empty — accessible overhang gaps (milder than cavities).
- **row_transitions**: count of horizontal filled↔empty transitions across each row (board edges count as filled), summed over all rows.

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_blitz_value_eval.py
from ttr.agent.blitz.value_eval import (
    cavity_cells,
    covered_cells,
    overhang_cells,
    row_transitions,
)


class HoleTaxonomyTest(unittest.TestCase):
    def _column_grid(self, col, filled_rows):
        grid = empty_grid()
        for r in filled_rows:
            grid[r][col] = True
        return grid

    def test_cavity_is_empty_cell_directly_under_filled(self):
        # col 0: filled at bottom-2, empty at bottom-1 -> that empty is a cavity.
        grid = self._column_grid(0, [BOARD_ROWS - 2])
        self.assertEqual(cavity_cells(grid), 1)

    def test_overhang_is_hole_not_directly_covered(self):
        # col 0: filled at bottom-3, empty bottom-2 and bottom-1.
        # bottom-2 is directly under the filled cell -> cavity.
        # bottom-1 is under an empty cell but below a filled cell -> overhang.
        grid = self._column_grid(0, [BOARD_ROWS - 3])
        self.assertEqual(cavity_cells(grid), 1)
        self.assertEqual(overhang_cells(grid), 1)

    def test_covered_cells_counts_filled_over_a_hole(self):
        # Two filled cells stacked above one empty cell -> 2 covered cells.
        grid = empty_grid()
        grid[BOARD_ROWS - 3][0] = True
        grid[BOARD_ROWS - 2][0] = True
        # bottom-1 empty -> the two filled above it are covered.
        self.assertEqual(covered_cells(grid), 2)

    def test_row_transitions_counts_edges_as_filled(self):
        grid = empty_grid()
        # A full bottom row: no internal transitions, edges filled -> 0 transitions.
        for col in range(BOARD_COLS):
            grid[BOARD_ROWS - 1][col] = True
        # Each empty row contributes 2 (filled edge -> empty -> filled edge).
        expected_empty_rows = (BOARD_ROWS - 1) * 2
        self.assertEqual(row_transitions(grid), expected_empty_rows)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_value_eval.HoleTaxonomyTest -v`
Expected: FAIL — names not defined.

- [ ] **Step 3: Write minimal implementation**

Append to `ttr/agent/blitz/value_eval.py`:

```python
def covered_cells(grid: Grid) -> int:
    total = 0
    for col in range(BOARD_COLS):
        empty_below = False
        # Scan bottom -> top; a filled cell is "covered" if an empty cell sits below it.
        for row in range(BOARD_ROWS - 1, -1, -1):
            if grid[row][col]:
                if empty_below:
                    total += 1
            else:
                empty_below = True
    return total


def cavity_cells(grid: Grid) -> int:
    total = 0
    for col in range(BOARD_COLS):
        for row in range(1, BOARD_ROWS):
            if not grid[row][col] and grid[row - 1][col]:
                total += 1
    return total


def overhang_cells(grid: Grid) -> int:
    total = 0
    for col in range(BOARD_COLS):
        seen_filled = False
        for row in range(BOARD_ROWS):
            if grid[row][col]:
                seen_filled = True
            elif seen_filled and not grid[row - 1][col]:
                # empty, below some filled cell, but not directly covered
                total += 1
    return total


def row_transitions(grid: Grid) -> int:
    total = 0
    for row in range(BOARD_ROWS):
        prev = True  # left border counts as filled
        for col in range(BOARD_COLS):
            cell = grid[row][col]
            if cell != prev:
                total += 1
            prev = cell
        if not prev:  # right border counts as filled
            total += 1
    return total
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_value_eval.HoleTaxonomyTest -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/value_eval.py tests/test_blitz_value_eval.py
git commit -m "feat(blitz): hole taxonomy (cavity/overhang/covered) + row transitions"
```

---

## Task 3: `board_quality` (combine quality features)

**Files:**
- Modify: `ttr/agent/blitz/value_eval.py`
- Test: `tests/test_blitz_value_eval.py`

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_blitz_value_eval.py
from ttr.agent.blitz.value_eval import board_quality


class BoardQualityTest(unittest.TestCase):
    def test_clean_low_board_beats_holey_board(self):
        weights = ValueWeights()
        clean = empty_grid()
        for col in range(BOARD_COLS - 1):  # leave a well at the last column
            clean[BOARD_ROWS - 1][col] = True
        holey = empty_grid()
        for col in range(BOARD_COLS - 1):
            holey[BOARD_ROWS - 1][col] = True
        holey[BOARD_ROWS - 2][0] = True   # creates a covered cavity below it? no:
        holey[BOARD_ROWS - 3][0] = True   # stack col 0 with a gap -> cavity + covered
        holey[BOARD_ROWS - 1][0] = False  # open a hole under the col-0 stack
        self.assertGreater(
            board_quality(clean, weights=weights),
            board_quality(holey, weights=weights),
        )

    def test_b2b_active_adds_bonus(self):
        weights = ValueWeights()
        grid = empty_grid()
        without = board_quality(grid, weights=weights, b2b_active=False)
        with_b2b = board_quality(grid, weights=weights, b2b_active=True)
        self.assertEqual(with_b2b - without, weights.back_to_back)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_value_eval.BoardQualityTest -v`
Expected: FAIL — `board_quality` not defined.

- [ ] **Step 3: Write minimal implementation**

Append to `ttr/agent/blitz/value_eval.py` (add `max_height`, `surface_bumpiness`, `well_depth` to the `..heuristic` import):

```python
# update the heuristic import at the top of the file to:
# from ..heuristic import col_height, max_height, surface_bumpiness, well_depth


def board_quality(
    grid: Grid,
    *,
    weights: ValueWeights,
    well: int | None = None,
    b2b_active: bool = False,
) -> float:
    if well is None:
        well = choose_well(grid)
    bump = surface_bumpiness(grid, well)
    depth = min(well_depth(grid, well), weights.max_well_depth)
    quality = (
        tiered_height_penalty(max_height(grid), weights)
        + weights.bumpiness * bump
        + weights.bumpiness_sq * bump * bump
        + weights.row_transitions * row_transitions(grid)
        + weights.cavity_cells * cavity_cells(grid)
        + weights.cavity_cells_sq * cavity_cells(grid) ** 2
        + weights.overhang_cells * overhang_cells(grid)
        + weights.covered_cells * covered_cells(grid)
        + weights.well_depth * depth
    )
    if b2b_active:
        quality += weights.back_to_back
    return quality
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_value_eval.BoardQualityTest -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/value_eval.py tests/test_blitz_value_eval.py
git commit -m "feat(blitz): board_quality feature combination"
```

---

## Task 4: Clear reward by clear type

**Files:**
- Modify: `ttr/agent/blitz/value_eval.py`
- Test: `tests/test_blitz_value_eval.py`

`clear_reward(lines_cleared, spin_kind, all_clear, *, b2b_active, weights)` maps the realized clear to a transient reward, plus a `b2b_clear` bonus when a difficult clear continues B2B.

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_blitz_value_eval.py
from ttr.board import SpinKind
from ttr.agent.blitz.value_eval import clear_reward


class ClearRewardTest(unittest.TestCase):
    def setUp(self):
        self.w = ValueWeights()

    def test_tetris_beats_single_and_double(self):
        tetris = clear_reward(4, SpinKind.NONE, False, b2b_active=False, weights=self.w)
        single = clear_reward(1, SpinKind.NONE, False, b2b_active=False, weights=self.w)
        double = clear_reward(2, SpinKind.NONE, False, b2b_active=False, weights=self.w)
        self.assertGreater(tetris, single)
        self.assertGreater(tetris, double)
        self.assertLess(single, 0)  # singles are penalized to protect b2b

    def test_tsd_rewarded_highly(self):
        tsd = clear_reward(2, SpinKind.FULL, False, b2b_active=False, weights=self.w)
        self.assertEqual(tsd, self.w.tspin2)
        self.assertGreater(tsd, self.w.clear4)  # TSD beats a tetris (BLITZ meta)

    def test_perfect_clear_dominates(self):
        pc = clear_reward(4, SpinKind.NONE, True, b2b_active=False, weights=self.w)
        self.assertGreaterEqual(pc, self.w.perfect_clear)

    def test_b2b_bonus_added_for_difficult_clear(self):
        no_b2b = clear_reward(4, SpinKind.NONE, False, b2b_active=False, weights=self.w)
        with_b2b = clear_reward(4, SpinKind.NONE, False, b2b_active=True, weights=self.w)
        self.assertEqual(with_b2b - no_b2b, self.w.b2b_clear)

    def test_no_clear_is_zero(self):
        self.assertEqual(
            clear_reward(0, SpinKind.NONE, False, b2b_active=True, weights=self.w), 0.0
        )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_value_eval.ClearRewardTest -v`
Expected: FAIL — `clear_reward` not defined.

- [ ] **Step 3: Write minimal implementation**

Append to `ttr/agent/blitz/value_eval.py` (add `from ttr.board import SpinKind` and `from ..blitz_score import is_difficult_clear` to imports):

```python
def clear_reward(
    lines_cleared: int,
    spin_kind: "SpinKind",
    all_clear: bool,
    *,
    b2b_active: bool,
    weights: ValueWeights,
) -> float:
    if lines_cleared <= 0:
        return 0.0
    if all_clear:
        return weights.perfect_clear
    if spin_kind is SpinKind.FULL:
        reward = {1: weights.tspin1, 2: weights.tspin2, 3: weights.tspin3}.get(
            lines_cleared, weights.tspin3
        )
    elif spin_kind is SpinKind.MINI:
        reward = {1: weights.mini_tspin1, 2: weights.mini_tspin2}.get(
            lines_cleared, weights.mini_tspin2
        )
    else:
        reward = {
            1: weights.clear1,
            2: weights.clear2,
            3: weights.clear3,
            4: weights.clear4,
        }.get(lines_cleared, weights.clear4)
    if b2b_active and is_difficult_clear(lines_cleared, spin_kind):
        reward += weights.b2b_clear
    return reward
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_value_eval.ClearRewardTest -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/value_eval.py tests/test_blitz_value_eval.py
git commit -m "feat(blitz): BLITZ-retargeted clear reward by clear type"
```

---

## Task 5: T-slot setup detection

**Files:**
- Modify: `ttr/agent/blitz/value_eval.py`
- Test: `tests/test_blitz_value_eval.py`

Detect a *ready* TSD slot: a 3-wide notch where a T can be twisted in. The minimal tractable pattern (a "sky T-slot"): a cell `(r, c)` is empty, the cell directly above it `(r-1, c)` is empty, the two side cells `(r, c-1)` and `(r, c+1)` are filled, and there is an **overhang on exactly one side above** — `(r-1, c-1)` filled XOR `(r-1, c+1)` filled — which is what makes it a T-spin rather than an open notch. Count such slots; reward `tslot_ready`.

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_blitz_value_eval.py
from ttr.agent.blitz.value_eval import count_tslots, tslot_reward


class TslotTest(unittest.TestCase):
    def _tsd_grid(self):
        grid = empty_grid()
        b = BOARD_ROWS - 1
        # Floor across, leaving a T-notch at column 4 on the bottom row.
        for col in range(BOARD_COLS):
            if col != 4:
                grid[b][col] = True
        # Side walls of the notch one row up at columns 3 and 5.
        grid[b - 1][3] = True
        grid[b - 1][5] = True
        # Overhang on exactly one side above the notch -> T-spin shape.
        grid[b - 2][3] = True
        return grid

    def test_detects_a_ready_tsd_slot(self):
        self.assertGreaterEqual(count_tslots(self._tsd_grid()), 1)

    def test_flat_board_has_no_tslot(self):
        grid = empty_grid()
        for col in range(BOARD_COLS):
            grid[BOARD_ROWS - 1][col] = True
        self.assertEqual(count_tslots(grid), 0)

    def test_tslot_reward_positive_when_present(self):
        weights = ValueWeights()
        self.assertGreater(tslot_reward(self._tsd_grid(), weights=weights), 0.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_value_eval.TslotTest -v`
Expected: FAIL — names not defined.

- [ ] **Step 3: Write minimal implementation**

Append to `ttr/agent/blitz/value_eval.py` (add `tslot_ready: float = 148.0` to `ValueWeights` board-quality section):

```python
def _filled(grid: Grid, row: int, col: int) -> bool:
    if row < 0 or row >= BOARD_ROWS or col < 0 or col >= BOARD_COLS:
        return True  # treat out-of-bounds as wall (filled)
    return grid[row][col]


def count_tslots(grid: Grid) -> int:
    """Count ready 'sky' TSD slots (a one-sided overhang T-notch)."""
    total = 0
    for row in range(1, BOARD_ROWS):
        for col in range(1, BOARD_COLS - 1):
            if grid[row][col]:
                continue  # notch floor must be empty
            if grid[row - 1][col]:
                continue  # cell above the notch must be open (T head fits)
            if not (_filled(grid, row, col - 1) and _filled(grid, row, col + 1)):
                continue  # both side walls present
            left_over = _filled(grid, row - 1, col - 1)
            right_over = _filled(grid, row - 1, col + 1)
            if left_over != right_over:  # exactly one overhang -> T-spin shape
                total += 1
    return total


def tslot_reward(grid: Grid, *, weights: ValueWeights) -> float:
    return weights.tslot_ready * count_tslots(grid)
```

Also add the field to `ValueWeights` (in the board-quality block):

```python
    tslot_ready: float = 148.0     # reward a ready TSD slot on the board
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_value_eval.TslotTest -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/value_eval.py tests/test_blitz_value_eval.py
git commit -m "feat(blitz): ready T-slot setup detection + reward"
```

---

## Task 6: PC-proximity bias + `state_value` + `eval_value`

**Files:**
- Modify: `ttr/agent/blitz/value_eval.py`
- Test: `tests/test_blitz_value_eval.py`

- **`pc_proximity(grid, weights)`**: reward a low, clean residue (closer to PC-able). Use `reward = weights.pc_proximity * max(0, (4 - max_height(grid)))` when there are no covered cells, else 0 — i.e. only reward genuinely low+clean boards. (Tunable; the point is a gentle funnel toward PC-able shapes.)
- **`state_value(grid, *, weights, well, b2b_active)`** = `board_quality + tslot_reward + pc_proximity`.
- **`eval_value(lock, *, b2b_active, weights, well=None)`** = `clear_reward(lock fields) + state_value(lock.new_grid)`.

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_blitz_value_eval.py
from ttr.agent.blitz.value_eval import eval_value, pc_proximity, state_value


class _FakeMeta:
    def __init__(self, lines_cleared, spin_kind, all_clear):
        self.lines_cleared = lines_cleared
        self.spin_kind = spin_kind
        self.all_clear = all_clear


class _FakeLockBoard:
    def __init__(self, meta):
        self.lock_metadata = [meta]


class _FakeLock:
    def __init__(self, grid, lines_cleared, spin_kind=SpinKind.NONE, all_clear=False):
        self.new_grid = grid
        self.lines_cleared = lines_cleared
        self.board = _FakeLockBoard(_FakeMeta(lines_cleared, spin_kind, all_clear))


class StateAndEvalTest(unittest.TestCase):
    def test_pc_proximity_rewards_low_clean_board(self):
        weights = ValueWeights()
        empty = empty_grid()
        tall = empty_grid()
        for r in range(BOARD_ROWS - 6, BOARD_ROWS):
            tall[r][0] = True
        self.assertGreater(
            pc_proximity(empty, weights=weights), pc_proximity(tall, weights=weights)
        )

    def test_eval_value_prefers_tetris_over_single(self):
        weights = ValueWeights()
        grid = empty_grid()
        for col in range(BOARD_COLS - 1):
            grid[BOARD_ROWS - 1][col] = True
        tetris = _FakeLock(grid, 4)
        single = _FakeLock(grid, 1)
        self.assertGreater(
            eval_value(tetris, b2b_active=False, weights=weights),
            eval_value(single, b2b_active=False, weights=weights),
        )

    def test_state_value_is_board_quality_plus_terms(self):
        weights = ValueWeights()
        grid = empty_grid()
        well = choose_well(grid)
        expected = (
            board_quality(grid, weights=weights, well=well, b2b_active=False)
            + tslot_reward(grid, weights=weights)
            + pc_proximity(grid, weights=weights)
        )
        self.assertAlmostEqual(
            state_value(grid, weights=weights, well=well, b2b_active=False), expected
        )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_value_eval.StateAndEvalTest -v`
Expected: FAIL — names not defined.

- [ ] **Step 3: Write minimal implementation**

Append to `ttr/agent/blitz/value_eval.py`:

```python
def pc_proximity(grid: Grid, *, weights: ValueWeights) -> float:
    if covered_cells(grid) > 0:
        return 0.0
    return weights.pc_proximity * max(0, 4 - max_height(grid))


def state_value(
    grid: Grid,
    *,
    weights: ValueWeights,
    well: int | None = None,
    b2b_active: bool = False,
) -> float:
    if well is None:
        well = choose_well(grid)
    return (
        board_quality(grid, weights=weights, well=well, b2b_active=b2b_active)
        + tslot_reward(grid, weights=weights)
        + pc_proximity(grid, weights=weights)
    )


def eval_value(
    lock,
    *,
    b2b_active: bool,
    weights: ValueWeights,
    well: int | None = None,
) -> float:
    metadata = lock.board.lock_metadata[-1]
    reward = clear_reward(
        lock.lines_cleared,
        metadata.spin_kind,
        metadata.all_clear,
        b2b_active=b2b_active,
        weights=weights,
    )
    return reward + state_value(
        lock.new_grid, weights=weights, well=well, b2b_active=b2b_active
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_value_eval.StateAndEvalTest -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Run the whole eval module**

Run: `py -3 -m unittest tests.test_blitz_value_eval -v`
Expected: PASS (all tests).

- [ ] **Step 6: Commit**

```bash
git add ttr/agent/blitz/value_eval.py tests/test_blitz_value_eval.py
git commit -m "feat(blitz): pc_proximity, state_value, eval_value composition"
```

---

## Task 7: `value_policy.py` beam controller

**Files:**
- Create: `ttr/agent/blitz/value_policy.py`
- Test: `tests/test_blitz_value_policy.py`

The beam mirrors `search.py::beam_search_40l_any`: nodes carry `(board, first_lock, reward_sum, b2b)`; a candidate's priority = `reward_sum + clear_reward(lock) + state_value(lock.new_grid)`. Each expansion adds `clear_reward(lock)` to `reward_sum` and updates `b2b` via `is_difficult_clear`. Returns the first lock of the best line.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_blitz_value_policy.py
import unittest

from ttr.board import Board, BOARD_COLS, BOARD_ROWS
from ttr.prng import generate_sequence
from ttr.agent.blitz.value_policy import ValueConfig, choose_value_lock


class ValuePolicyTest(unittest.TestCase):
    def test_returns_a_legal_lock_on_a_fresh_board(self):
        board = Board(generate_sequence(12345, 30))
        lock = choose_value_lock(
            board, score_state=None, config=ValueConfig(beam_depth=2, beam_width=20)
        )
        self.assertIsNotNone(lock)
        self.assertTrue(lock.input_sequence)

    def test_survives_many_pieces_without_returning_none(self):
        # Survival guarantee: a legal lock is returned every piece for a long run.
        from ttr.agent.cost import replay_inputs

        board = Board(generate_sequence(777, 60))
        config = ValueConfig(beam_depth=2, beam_width=20)
        for _ in range(30):
            lock = choose_value_lock(board, score_state=None, config=config)
            self.assertIsNotNone(lock)
            board = replay_inputs(board, lock.input_sequence)
            if board.current is None:
                break


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_value_policy -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ttr.agent.blitz.value_policy'`.

- [ ] **Step 3: Write minimal implementation**

```python
# ttr/agent/blitz/value_policy.py
from __future__ import annotations

from dataclasses import dataclass, field

from ttr.board import Board

from ..blitz_score import BlitzScoreState, is_difficult_clear
from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock, cached_legal_locks
from .value_eval import ValueWeights, choose_well, clear_reward, state_value


@dataclass(frozen=True)
class ValueConfig:
    weights: ValueWeights = field(default_factory=ValueWeights)
    beam_depth: int = 3
    beam_width: int = 24
    dynamic_well: bool = True
    well_col: int = 9
    allow_hold: bool = True
    handling: HandlingProfile = DEFAULT_HANDLING


def _well_for(grid, config: ValueConfig) -> int:
    return choose_well(grid) if config.dynamic_well else config.well_col


def choose_value_lock(
    board: Board,
    *,
    score_state: BlitzScoreState | None,
    config: ValueConfig | None = None,
) -> LegalLock | None:
    """Receding-horizon beam ranking placements by clear reward + state value."""
    config = config or ValueConfig()
    weights = config.weights
    b2b0 = bool(score_state.b2b) if score_state is not None else False
    # Beam node: (board, first_lock, reward_sum, b2b)
    beam: list[tuple[Board, LegalLock | None, float, bool]] = [
        (board, None, 0.0, b2b0)
    ]
    for _ in range(config.beam_depth):
        candidates: list[tuple[float, Board, LegalLock, float, bool]] = []
        for b, first, reward_sum, b2b in beam:
            if b.current is None:
                continue
            for lock in cached_legal_locks(
                b, allow_hold=config.allow_hold, handling=config.handling
            ):
                metadata = lock.board.lock_metadata[-1]
                step_reward = clear_reward(
                    lock.lines_cleared,
                    metadata.spin_kind,
                    metadata.all_clear,
                    b2b_active=b2b,
                    weights=weights,
                )
                next_b2b = (
                    True
                    if is_difficult_clear(lock.lines_cleared, metadata.spin_kind)
                    else (b2b if lock.lines_cleared == 0 else False)
                )
                next_reward = reward_sum + step_reward
                well = _well_for(lock.new_grid, config)
                priority = next_reward + state_value(
                    lock.new_grid, weights=weights, well=well, b2b_active=next_b2b
                )
                candidates.append(
                    (priority, lock.board, first or lock, next_reward, next_b2b)
                )
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = [
            (b, first, reward_sum, b2b)
            for _p, b, first, reward_sum, b2b in candidates[: config.beam_width]
        ]
    return beam[0][1] if beam and beam[0][1] is not None else None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_value_policy -v`
Expected: PASS (2 tests). May take a few seconds (pure Python beam over legal locks; no Rust).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/value_policy.py tests/test_blitz_value_policy.py
git commit -m "feat(blitz): value-driven beam placement controller"
```

---

## Task 8: Integrate the value layer as `RecoveryPolicy`'s fallback

**Files:**
- Modify: `ttr/agent/blitz/recovery.py`
- Test: `tests/test_blitz_recovery.py`

Make the default fallback hook call `choose_value_lock`, add `value_config` to `RecoveryConfig`, and drop bridge from the default precedence (keep the `bridge_hook` parameter/seam, default unused).

- [ ] **Step 1: Write the failing test**

```python
# Append to tests/test_blitz_recovery.py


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
        self.assertGreaterEqual(placed, 40)  # no top-out over 40 pieces
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_recovery.RecoveryValueFallbackTest -v`
Expected: FAIL — the default fallback is still the weak fast/beam stacker (may top out, or the source differs); more directly, `RecoveryConfig` has no `value_config` and the fallback isn't the value controller yet.

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/recovery.py`:

1. Add the import near the other local imports:

```python
from .value_policy import ValueConfig, choose_value_lock
```

2. Add a `value_config` field and a `disable_pc` flag to `RecoveryConfig` (in the dataclass, near the fallback fields):

```python
    value_config: "ValueConfig | None" = None
    disable_pc: bool = False  # measurement aid: skip the PC primary path (stage a)
```

And make `_default_pc_hook` honor it — add at the very top of `_default_pc_hook`:

```python
    if config.disable_pc:
        return None
```

3. Replace the body of `_default_fallback_hook` with the value controller:

```python
def _default_fallback_hook(board, config: RecoveryConfig, score_state):
    value_config = config.value_config or ValueConfig(
        allow_hold=config.allow_hold, handling=config.handling
    )
    return choose_value_lock(board, score_state=score_state, config=value_config)
```

(Leave the `beam_search_40l_any` / `choose_fast_blitz_lock` imports in place only if still used elsewhere; if they are now unused in recovery.py, remove those two imports.)

4. The bridge hook stays a parameter on `RecoveryPolicy` and is still set by `with_defaults`. To drop bridge from the DEFAULT precedence, change `with_defaults` to pass `bridge_hook=None`:

```python
            bridge_hook=None,
```

(The `_default_bridge_hook` function and the `bridge_hook` constructor parameter remain for experiments; they are simply not wired by default.)

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_blitz_recovery.RecoveryValueFallbackTest -v`
Expected: PASS (1 test; a few seconds).

- [ ] **Step 5: Run the full recovery + value suites (fast subset)**

Run: `py -3 -m unittest tests.test_blitz_recovery.RecoveryDataTypesTest tests.test_blitz_recovery.RecoveryPrecedenceTest tests.test_blitz_recovery.CommitmentLogicTest tests.test_blitz_recovery.RecoveryValueFallbackTest tests.test_blitz_value_eval tests.test_blitz_value_policy -v`
Expected: PASS (all).

- [ ] **Step 6: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_recovery.py
git commit -m "feat(blitz): value controller is the recovery fallback; bridge off by default"
```

---

## Task 9: Staged measurement (manual)

**Files:** none committed (a throwaway driver at repo root; delete after).

Measure the value-layer recovery policy on the real metric, staged per the spec. This is slow (full games); run in the background.

- [ ] **Step 1: Stage (a) — value layer alone, PC disabled**

Create `value_measure.py` at repo root (do NOT commit):

```python
# value_measure.py  (throwaway)
from ttr.agent.blitz.benchmark import (
    evaluate_recovery_seed,
    format_recovery_report,
    load_replay_baseline,
    run_recovery_benchmark,
)
from ttr.agent.blitz.recovery import RecoveryConfig
from ttr.agent.blitz.benchmark import random_blitz_seeds


def progress(i, n, ev):
    print(f"[{i}/{n}] seed={ev.seed} score={ev.score:,} PCs={ev.pc_count} "
          f"streak={ev.longest_pc_streak} pieces={ev.pieces_placed} "
          f"frames={ev.total_frames} src={ev.source_counts}", flush=True)


baseline = load_replay_baseline("data/blitz")
seeds = random_blitz_seeds(12, rng_seed=2026)

# Stage (a): value layer alone (PC disabled) — proves survival + all-spin score.
print("=== STAGE (a): value layer only (disable_pc=True) ===", flush=True)
summary_a = run_recovery_benchmark(
    seeds, config=RecoveryConfig(disable_pc=True), progress=progress
)
print(format_recovery_report(summary_a, baseline))

# Stage (b): full policy (PC primary + value fallback).
print("=== STAGE (b): PC primary + value fallback ===", flush=True)
summary_b = run_recovery_benchmark(
    seeds, config=RecoveryConfig(), progress=progress
)
print(format_recovery_report(summary_b, baseline))
```

Run in the background: `py -3 value_measure.py`

Expected: two reports. The key checks vs the diagnostic (68K, top-out at 27s): stage (a) scores should be far higher and games should reach near 7200 frames (no early top-out), `pieces_placed` high (not ~184). Stage (b) adds opportunistic PCs — compare its score and PC rate to stage (a). If stage (b) is too slow (Rust PC at every empty boundary), record stage (a) first and note stage (b) timing.

- [ ] **Step 2: Interpret**

Compare the recovery distribution to the `data/blitz` replay band (1.73M–2.42M). Note PC rate and whether the value layer stops the top-out. Record findings (session notes / memory update `blitz-recovery-setup.md`).

- [ ] **Step 3: Clean up**

```bash
rm value_measure.py    # PowerShell: Remove-Item value_measure.py
```

No commit (throwaway).

---

## Final verification

- [ ] Run the new test modules:

Run: `py -3 -m unittest tests.test_blitz_value_eval tests.test_blitz_value_policy -v`
Expected: all PASS.

- [ ] Run the recovery fast subset (no slow solver tests):

Run: `py -3 -m unittest tests.test_blitz_recovery.RecoveryDataTypesTest tests.test_blitz_recovery.RecoveryPrecedenceTest tests.test_blitz_recovery.CommitmentLogicTest tests.test_blitz_recovery.RecoveryValueFallbackTest -v`
Expected: all PASS.

- [ ] Confirm only intended files changed (`value_eval.py`, `value_policy.py`, `recovery.py`, two test files); the `ttr/agent/blitz/` module stays committed-locally on this branch (not pushed).

---

## Notes on scope and the roadmap

- This is **Spec 1 of 3**. It builds the value-driven recovery/fallback layer only. PC chaining is unchanged and remains the primary score engine.
- **Spec 2:** opportunistic-PC tuning + funnel weighting + the full 10–15-seed sweep at production budget.
- **Spec 3:** family-graph `sustain_value(hold, phase)` term inside `eval_value` (the original Phase-2 seam) + verified bridge/landing integration.
- Do NOT build the family-graph term, weight auto-tuning, or finesse in this plan.
