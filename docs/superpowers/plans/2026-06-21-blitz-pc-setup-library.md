# Canonical PC-able Setup Library (Offline) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline, verified library of canonical PC-able setup templates `(mask, hold, phase) → guarantee + witness plan` harvested from real value-layer play, plus a recurrence analysis that doubles as the feasibility check for oracle sub-projects 2–3.

**Architecture:** One new pure-ish module `ttr/agent/blitz/pc_setup_library.py` (dataclasses, canonical key, JSON save/load, recurrence stats, and a harvester with injectable solver hooks), a driver script, and a JSON artifact. No live-play changes. Spec: `docs/superpowers/specs/2026-06-21-blitz-pc-setup-library-design.md`.

**Tech Stack:** Python 3, `unittest` (`py -3 -m unittest`). Branch `blitz-family-graph`, commit locally per task — never push.

---

## Grounding facts (verified against current code)

- `_bottom_region_mask(board, region_lines)` (in `ttr/agent/blitz/rust_core.py`) returns an `int` bitmask of the bottom `region_lines` rows, or `None` if any cell sits above that region. Private but imported across the package (cf. `diag_resolve.py`).
- `visible_blitz_state(board, preview_pieces=...)` (in `ttr/agent/blitz/visibility.py`) returns a state with `.hold` (`str | None`), `.current` (`str`), `.preview` (sequence of `str`), `.next_queue_bag_index` (`int`). The family graph uses `phase = next_queue_bag_index`.
- `rank_rust_pc_bridge_locks(board, **kwargs)` (in `rust_core.py`) returns a best-first tuple of candidates each with `.lock` and `.solved_probability` (float).
- `solve_rust_pc_bridge(board, *, preview_pieces, ...)` returns a `RustPcBridgeResult` with `.bridge_locks` and `.pc_locks` (tuples of locks, each with `.input_sequence`), or `None`. A non-`None` result is already internally verified to replay to an all-clear.
- Value-only play loop pattern (from `diag_resolve.harvest`): `Board(generate_sequence(seed, 1800))`, `_default_fallback_hook(board, config, score_state)` → lock, `replay_inputs(board, lock.input_sequence, handling=config.handling)`, `score_lock_metadata(score_state, nb.lock_metadata[-1], frames=lock.frames)`. Gate via `_occupied_cell_count(board) > 0` and `_board_is_pc_able(board, config)`.

## File structure

- **Create** `ttr/agent/blitz/pc_setup_library.py` — all library logic.
- **Create** `tests/test_pc_setup_library.py` — unit + one slow smoke test.
- **Create** `build_pc_setup_library.py` (repo root) — driver.
- **Artifact** `data/blitz/pc_setup_library.json` — produced by the pilot run (Task 6), not hand-written.

---

## Task 1: Keys, template dataclass, canonical_key

**Files:**
- Create: `ttr/agent/blitz/pc_setup_library.py`
- Test: `tests/test_pc_setup_library.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_pc_setup_library.py`:

```python
import unittest

from ttr.board import Board
from ttr.agent.cost import replay_inputs
from ttr.agent.blitz.pc_setup_library import (
    TemplateKey,
    SetupTemplate,
    canonical_key,
)

_QUEUE = ["I", "L", "J", "O", "T", "S", "Z"] * 6


def _low_board():
    # One flat I-piece hard-dropped: height 1, nothing above the bottom region.
    return replay_inputs(Board(list(_QUEUE)), ("hardDrop",))


def _tall_board():
    # Fill a single column high so _bottom_region_mask sees cells above the region.
    board = Board(list(_QUEUE))
    b = board
    for _ in range(8):
        b = replay_inputs(b, ("hardDrop",))  # stack I-pieces flat... still low
    return b


class CanonicalKeyTest(unittest.TestCase):
    def test_low_board_has_key(self):
        key = canonical_key(_low_board(), region_lines=6)
        self.assertIsNotNone(key)
        self.assertIsInstance(key.mask, int)
        self.assertGreater(key.mask, 0)

    def test_same_board_same_key(self):
        b = _low_board()
        self.assertEqual(
            canonical_key(b, region_lines=6), canonical_key(b, region_lines=6)
        )

    def test_above_region_returns_none(self):
        # region_lines=1 means only the bottom row is the region; a height-1 flat
        # piece occupies exactly the bottom row, but a second stacked piece puts
        # cells above row 39 -> mask None.
        b = _low_board()
        b2 = replay_inputs(b, ("hardDrop",))  # second piece raises height in a col
        # With region_lines=1, any cell above the last row -> None.
        self.assertIsNone(canonical_key(b2, region_lines=1))

    def test_template_key_is_hashable_and_frozen(self):
        k = TemplateKey(mask=5, hold="O", phase=3)
        d = {k: 1}
        self.assertEqual(d[TemplateKey(mask=5, hold="O", phase=3)], 1)

    def test_setup_template_fields(self):
        t = SetupTemplate(
            key=TemplateKey(mask=5, hold="O", phase=3),
            witness_plan=(("hardDrop",), ("moveLeft", "hardDrop")),
            coverage=1.0,
            occurrences=2,
            visible_sample=("O", "J", ("S", "T", "L", "Z", "O")),
        )
        self.assertEqual(t.coverage, 1.0)
        self.assertEqual(t.occurrences, 2)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run to verify it fails**

Run: `py -3 -m unittest tests.test_pc_setup_library.CanonicalKeyTest -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ttr.agent.blitz.pc_setup_library'`.

- [ ] **Step 3: Write minimal implementation**

Create `ttr/agent/blitz/pc_setup_library.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

from .visibility import visible_blitz_state


@dataclass(frozen=True)
class TemplateKey:
    mask: int
    hold: str | None
    phase: int


@dataclass(frozen=True)
class SetupTemplate:
    key: TemplateKey
    witness_plan: tuple[tuple[str, ...], ...]
    coverage: float
    occurrences: int
    visible_sample: tuple[str | None, str, tuple[str, ...]]


def canonical_key(board, *, region_lines: int) -> TemplateKey | None:
    """The runtime-cheap library key: (bottom-region mask, hold, bag phase).

    Returns None when any cell sits above the bottom ``region_lines`` rows (such
    a residue is not a template candidate).
    """
    from .rust_core import _bottom_region_mask

    mask = _bottom_region_mask(board, region_lines)
    if mask is None:
        return None
    state = visible_blitz_state(board)
    return TemplateKey(mask=mask, hold=state.hold, phase=state.next_queue_bag_index)
```

- [ ] **Step 4: Run to verify it passes**

Run: `py -3 -m unittest tests.test_pc_setup_library.CanonicalKeyTest -v`
Expected: PASS (5 tests). If `test_above_region_returns_none` does not produce a `None` (because the two flat I-drops still fit in row 39 via line clears), adjust the test board to guarantee height ≥ 2: replace `_tall_board` usage by stacking an `O` piece without clearing — but do NOT change the implementation. The implementation is correct; only the test fixture may need a taller board. Acceptable fix: build `b2` by dropping an `O` after the `I` (`replay_inputs(b, ("moveLeft","moveLeft","moveLeft","moveLeft","hardDrop"))`) so a column reaches height 2, then assert `canonical_key(b2, region_lines=1) is None`.

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/pc_setup_library.py tests/test_pc_setup_library.py
git commit -m "feat(blitz): canonical PC-able setup template key + dataclasses"
```

---

## Task 2: JSON save/load round-trip

**Files:**
- Modify: `ttr/agent/blitz/pc_setup_library.py`
- Test: `tests/test_pc_setup_library.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_pc_setup_library.py` (before the `if __name__` block):

```python
import tempfile
from pathlib import Path
from ttr.agent.blitz.pc_setup_library import save_library, load_library


class SaveLoadTest(unittest.TestCase):
    def _templates(self):
        return [
            SetupTemplate(
                key=TemplateKey(mask=(1 << 45) + 7, hold="O", phase=3),
                witness_plan=(("hardDrop",), ("moveLeft", "hardDrop")),
                coverage=1.0,
                occurrences=2,
                visible_sample=("O", "J", ("S", "T", "L", "Z", "O")),
            ),
            SetupTemplate(
                key=TemplateKey(mask=42, hold=None, phase=0),
                witness_plan=(("hardDrop",),),
                coverage=0.97,
                occurrences=1,
                visible_sample=(None, "I", ("L", "J", "O", "T", "S")),
            ),
        ]

    def test_round_trip_preserves_everything(self):
        templates = self._templates()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lib.json"
            save_library(templates, path)
            loaded = load_library(path)
        self.assertEqual(len(loaded), 2)
        big = loaded[TemplateKey(mask=(1 << 45) + 7, hold="O", phase=3)]
        self.assertEqual(big.coverage, 1.0)
        self.assertEqual(big.occurrences, 2)
        self.assertEqual(big.witness_plan, (("hardDrop",), ("moveLeft", "hardDrop")))
        self.assertEqual(big.visible_sample, ("O", "J", ("S", "T", "L", "Z", "O")))
        small = loaded[TemplateKey(mask=42, hold=None, phase=0)]
        self.assertIsNone(small.key.hold)
        self.assertEqual(small.witness_plan, (("hardDrop",),))

    def test_load_returns_dict_keyed_by_templatekey(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lib.json"
            save_library(self._templates(), path)
            loaded = load_library(path)
        self.assertIsInstance(loaded, dict)
        for k in loaded:
            self.assertIsInstance(k, TemplateKey)
```

- [ ] **Step 2: Run to verify it fails**

Run: `py -3 -m unittest tests.test_pc_setup_library.SaveLoadTest -v`
Expected: FAIL — `ImportError: cannot import name 'save_library'`.

- [ ] **Step 3: Write minimal implementation**

Add to `ttr/agent/blitz/pc_setup_library.py` (imports at top, functions at end):

```python
import json
from pathlib import Path
```

```python
def _template_to_dict(t: SetupTemplate) -> dict:
    return {
        "mask": str(t.key.mask),  # decimal string: masks exceed JSON int safety
        "hold": t.key.hold,
        "phase": t.key.phase,
        "witness_plan": [list(seq) for seq in t.witness_plan],
        "coverage": t.coverage,
        "occurrences": t.occurrences,
        "visible_sample": [
            t.visible_sample[0],
            t.visible_sample[1],
            list(t.visible_sample[2]),
        ],
    }


def _template_from_dict(d: dict) -> SetupTemplate:
    return SetupTemplate(
        key=TemplateKey(mask=int(d["mask"]), hold=d["hold"], phase=int(d["phase"])),
        witness_plan=tuple(tuple(seq) for seq in d["witness_plan"]),
        coverage=float(d["coverage"]),
        occurrences=int(d["occurrences"]),
        visible_sample=(
            d["visible_sample"][0],
            d["visible_sample"][1],
            tuple(d["visible_sample"][2]),
        ),
    )


def save_library(templates, path) -> None:
    Path(path).write_text(
        json.dumps([_template_to_dict(t) for t in templates], indent=2),
        encoding="utf-8",
    )


def load_library(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for item in data:
        t = _template_from_dict(item)
        out[t.key] = t
    return out
```

- [ ] **Step 4: Run to verify it passes**

Run: `py -3 -m unittest tests.test_pc_setup_library.SaveLoadTest -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/pc_setup_library.py tests/test_pc_setup_library.py
git commit -m "feat(blitz): JSON save/load for the PC setup library"
```

---

## Task 3: Aggregation + recurrence stats

**Files:**
- Modify: `ttr/agent/blitz/pc_setup_library.py`
- Test: `tests/test_pc_setup_library.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_pc_setup_library.py`:

```python
from ttr.agent.blitz.pc_setup_library import (
    aggregate_templates,
    analyze_recurrence,
    RecurrenceStats,
)


class AggregateAnalyzeTest(unittest.TestCase):
    def _rec(self, mask, cov):
        return SetupTemplate(
            key=TemplateKey(mask=mask, hold="O", phase=1),
            witness_plan=(("hardDrop",),),
            coverage=cov,
            occurrences=1,
            visible_sample=("O", "J", ("S", "T", "L", "Z", "O")),
        )

    def test_aggregate_collapses_same_key_sums_occurrences_keeps_max_cov(self):
        out = aggregate_templates([self._rec(5, 0.96), self._rec(5, 1.0), self._rec(9, 0.97)])
        self.assertEqual(len(out), 2)
        by_mask = {t.key.mask: t for t in out}
        self.assertEqual(by_mask[5].occurrences, 2)
        self.assertEqual(by_mask[5].coverage, 1.0)
        self.assertEqual(by_mask[9].occurrences, 1)

    def test_analyze_recurrence_math(self):
        templates = [
            SetupTemplate(TemplateKey(5, "O", 1), (("hardDrop",),), 1.0, 3,
                          ("O", "J", ())),
            SetupTemplate(TemplateKey(9, "I", 0), (("hardDrop",),), 0.96, 1,
                          (None, "I", ())),
        ]
        stats = analyze_recurrence(templates)
        self.assertIsInstance(stats, RecurrenceStats)
        self.assertEqual(stats.distinct_keys, 2)
        self.assertEqual(stats.total_residues_kept, 4)  # 3 + 1
        self.assertEqual(stats.max_occurrences, 3)
        self.assertAlmostEqual(stats.mean_occurrences, 2.0)
        self.assertAlmostEqual(stats.coverage_min, 0.96)
        self.assertAlmostEqual(stats.coverage_mean, 0.98)

    def test_analyze_recurrence_empty(self):
        stats = analyze_recurrence([])
        self.assertEqual(stats.distinct_keys, 0)
        self.assertEqual(stats.total_residues_kept, 0)
        self.assertEqual(stats.mean_occurrences, 0.0)
```

- [ ] **Step 2: Run to verify it fails**

Run: `py -3 -m unittest tests.test_pc_setup_library.AggregateAnalyzeTest -v`
Expected: FAIL — `ImportError: cannot import name 'aggregate_templates'`.

- [ ] **Step 3: Write minimal implementation**

Add to `ttr/agent/blitz/pc_setup_library.py`:

```python
@dataclass(frozen=True)
class RecurrenceStats:
    total_residues_kept: int
    distinct_keys: int
    max_occurrences: int
    mean_occurrences: float
    coverage_min: float
    coverage_mean: float


def aggregate_templates(records) -> list:
    """Collapse records sharing a key: sum occurrences, keep the max-coverage
    witness/sample."""
    by_key: dict = {}
    for r in records:
        cur = by_key.get(r.key)
        if cur is None:
            by_key[r.key] = r
            continue
        keep = cur if cur.coverage >= r.coverage else r
        by_key[r.key] = SetupTemplate(
            key=r.key,
            witness_plan=keep.witness_plan,
            coverage=max(cur.coverage, r.coverage),
            occurrences=cur.occurrences + r.occurrences,
            visible_sample=keep.visible_sample,
        )
    return list(by_key.values())


def analyze_recurrence(templates) -> RecurrenceStats:
    if not templates:
        return RecurrenceStats(0, 0, 0, 0.0, 0.0, 0.0)
    occurrences = [t.occurrences for t in templates]
    coverages = [t.coverage for t in templates]
    return RecurrenceStats(
        total_residues_kept=sum(occurrences),
        distinct_keys=len(templates),
        max_occurrences=max(occurrences),
        mean_occurrences=sum(occurrences) / len(templates),
        coverage_min=min(coverages),
        coverage_mean=sum(coverages) / len(coverages),
    )
```

- [ ] **Step 4: Run to verify it passes**

Run: `py -3 -m unittest tests.test_pc_setup_library.AggregateAnalyzeTest -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/pc_setup_library.py tests/test_pc_setup_library.py
git commit -m "feat(blitz): aggregate + recurrence analysis for the setup library"
```

---

## Task 4: Harvester (injectable hooks) + fast unit test + slow smoke test

**Files:**
- Modify: `ttr/agent/blitz/pc_setup_library.py`
- Test: `tests/test_pc_setup_library.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_pc_setup_library.py`:

```python
from ttr.agent.blitz.pc_setup_library import _residue_template, harvest_templates
from ttr.agent.blitz.recovery import RecoveryConfig


class _FakeCand:
    def __init__(self, prob):
        self.lock = None
        self.solved_probability = prob


class _FakeLock:
    def __init__(self, seq):
        self.input_sequence = seq


class _FakeResult:
    def __init__(self):
        self.bridge_locks = (_FakeLock(("moveLeft", "hardDrop")),)
        self.pc_locks = (_FakeLock(("hardDrop",)),)


class ResidueTemplateTest(unittest.TestCase):
    def _kwargs(self):
        return dict(
            region_lines=6,
            coverage_threshold=0.95,
            rank_kwargs={},
            witness_kwargs={},
            witness_preview=11,
        )

    def test_builds_template_on_high_coverage_and_solve(self):
        t = _residue_template(
            _low_board(), RecoveryConfig(),
            rank_fn=lambda board, **k: (_FakeCand(1.0),),
            solve_fn=lambda board, **k: _FakeResult(),
            **self._kwargs(),
        )
        self.assertIsNotNone(t)
        self.assertEqual(t.coverage, 1.0)
        self.assertEqual(t.occurrences, 1)
        self.assertEqual(
            t.witness_plan, (("moveLeft", "hardDrop"), ("hardDrop",))
        )

    def test_below_threshold_returns_none(self):
        t = _residue_template(
            _low_board(), RecoveryConfig(),
            rank_fn=lambda board, **k: (_FakeCand(0.5),),
            solve_fn=lambda board, **k: _FakeResult(),
            **self._kwargs(),
        )
        self.assertIsNone(t)

    def test_no_witness_returns_none(self):
        t = _residue_template(
            _low_board(), RecoveryConfig(),
            rank_fn=lambda board, **k: (_FakeCand(1.0),),
            solve_fn=lambda board, **k: None,
            **self._kwargs(),
        )
        self.assertIsNone(t)

    def test_empty_candidates_returns_none(self):
        t = _residue_template(
            _low_board(), RecoveryConfig(),
            rank_fn=lambda board, **k: (),
            solve_fn=lambda board, **k: _FakeResult(),
            **self._kwargs(),
        )
        self.assertIsNone(t)


class HarvestSmokeTest(unittest.TestCase):
    """Slow: real solver at tiny budget. Asserts the pipeline runs end-to-end."""

    def test_harvest_runs_end_to_end(self):
        config = RecoveryConfig()
        rank_kwargs = dict(
            unseen_length=3, continuation_limit=4, first_candidate_limit=6,
            max_bridge_locks=2, preview_pieces=5, pc_max_states=400,
            pc_candidate_limit=8,
        )
        witness_kwargs = dict(max_bridge_locks=2, pc_max_states=400)
        templates = harvest_templates(
            [255808013], config,
            region_lines=6, coverage_threshold=0.95,
            rank_kwargs=rank_kwargs, witness_kwargs=witness_kwargs,
            witness_preview=7, max_pieces=30, stride=10, target=1,
        )
        # Finding zero templates at this tiny budget is acceptable; if any are
        # produced, the witness must be well-formed and coverage above threshold.
        self.assertIsInstance(templates, list)
        for t in templates:
            self.assertTrue(all(isinstance(seq, tuple) for seq in t.witness_plan))
            self.assertGreaterEqual(t.coverage, 0.95)
```

The smoke test deliberately does NOT reconstruct the residue board to replay the
witness (the harvester does not return the source board). Real all-clear
verification of witnesses is a pilot/sub-project-2 concern; here we only assert the
pipeline runs end-to-end and any template has a well-formed witness.

- [ ] **Step 2: Run to verify they fail**

Run: `py -3 -m unittest tests.test_pc_setup_library.ResidueTemplateTest -v`
Expected: FAIL — `ImportError: cannot import name '_residue_template'`.

- [ ] **Step 3: Write minimal implementation**

Add imports at the top of `ttr/agent/blitz/pc_setup_library.py`:

```python
from ttr.board import Board
from ttr.prng import generate_sequence
from ..blitz_score import BlitzScoreState, score_lock_metadata
from ..cost import replay_inputs
from .recovery import (
    _board_is_pc_able,
    _default_fallback_hook,
    _occupied_cell_count,
)
from .rust_core import rank_rust_pc_bridge_locks, solve_rust_pc_bridge
```

Add these functions to `ttr/agent/blitz/pc_setup_library.py`:

```python
def _residue_template(
    board,
    config,
    *,
    region_lines,
    coverage_threshold,
    rank_kwargs,
    witness_kwargs,
    witness_preview,
    rank_fn=None,
    solve_fn=None,
):
    """Evaluate one residue: keep it as a template iff belief coverage at 5
    preview clears the threshold AND an offline-lookahead witness solve succeeds.
    Returns a single-occurrence SetupTemplate or None."""
    rank_fn = rank_fn or rank_rust_pc_bridge_locks
    solve_fn = solve_fn or solve_rust_pc_bridge
    key = canonical_key(board, region_lines=region_lines)
    if key is None:
        return None
    candidates = rank_fn(board, **rank_kwargs)
    if not candidates or candidates[0].solved_probability < coverage_threshold:
        return None
    result = solve_fn(board, preview_pieces=witness_preview, **witness_kwargs)
    if result is None:
        return None
    witness_plan = tuple(
        tuple(lock.input_sequence)
        for lock in (*result.bridge_locks, *result.pc_locks)
    )
    state = visible_blitz_state(board, preview_pieces=5)
    visible_sample = (state.hold, state.current, tuple(state.preview[:5]))
    return SetupTemplate(
        key=key,
        witness_plan=witness_plan,
        coverage=candidates[0].solved_probability,
        occurrences=1,
        visible_sample=visible_sample,
    )


def harvest_templates(
    seeds,
    config,
    *,
    region_lines,
    coverage_threshold,
    rank_kwargs,
    witness_kwargs,
    witness_preview,
    max_pieces=400,
    stride=25,
    target=8,
    queue_len=1800,
    rank_fn=None,
    solve_fn=None,
    on_keep=None,
):
    """Play value-only games; on strided gate-passing residues, keep the ones that
    pass guarantee+witness. Returns an aggregated list of SetupTemplates."""
    records = []
    for seed in seeds:
        board = Board(generate_sequence(seed, queue_len))
        score_state = BlitzScoreState()
        last = -stride
        kept = 0
        pieces = 0
        while board.current is not None and pieces < max_pieces:
            if (
                _occupied_cell_count(board) > 0
                and pieces - last >= stride
                and _board_is_pc_able(board, config)
            ):
                last = pieces
                t = _residue_template(
                    board,
                    config,
                    region_lines=region_lines,
                    coverage_threshold=coverage_threshold,
                    rank_kwargs=rank_kwargs,
                    witness_kwargs=witness_kwargs,
                    witness_preview=witness_preview,
                    rank_fn=rank_fn,
                    solve_fn=solve_fn,
                )
                if t is not None:
                    records.append(t)
                    if on_keep is not None:
                        on_keep(seed, pieces, t)
                    kept += 1
                    if target is not None and kept >= target:
                        break
            lock = _default_fallback_hook(board, config, score_state)
            if lock is None:
                break
            nb = replay_inputs(board, lock.input_sequence, handling=config.handling)
            if not nb.lock_history:
                break
            score_state, _scored = score_lock_metadata(
                score_state, nb.lock_metadata[-1], frames=lock.frames
            )
            board = nb
            pieces += 1
    return aggregate_templates(records)
```

- [ ] **Step 4: Run to verify they pass**

Run: `py -3 -m unittest tests.test_pc_setup_library.ResidueTemplateTest -v`
Expected: PASS (4 tests).
Run: `py -3 -m unittest tests.test_pc_setup_library.HarvestSmokeTest -v`
Expected: PASS (1 test; slow — runs the real solver at tiny budget; may take a few minutes; finding zero templates is acceptable).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/pc_setup_library.py tests/test_pc_setup_library.py
git commit -m "feat(blitz): harvest_templates with guarantee+witness and injectable hooks"
```

---

## Task 5: Driver script

**Files:**
- Create: `build_pc_setup_library.py` (repo root)

- [ ] **Step 1: Create the driver**

Create `build_pc_setup_library.py`:

```python
"""Build the canonical PC-able setup library from real value-layer play.

    py -3 build_pc_setup_library.py 255808013            # pilot: 1 seed
    py -3 build_pc_setup_library.py 255808013 686087737  # more seeds

Multi-hour (the belief ranker is ~10 min/residue); run in the background. Saves
data/blitz/pc_setup_library.json and prints the recurrence analysis.
"""
import sys

from ttr.agent.blitz.recovery import RecoveryConfig
from ttr.agent.blitz.rust_core import DEFAULT_RUST_PC_SIGNATURES
from ttr.agent.blitz.pc_setup_library import (
    harvest_templates,
    save_library,
    analyze_recurrence,
)

LIBRARY_PATH = "data/blitz/pc_setup_library.json"
REGION_LINES = 6
COVERAGE_THRESHOLD = 0.95
WITNESS_PREVIEW = 11

# Guarantee budget: belief coverage at REALISTIC 5 preview over sampled tails.
RANK_KWARGS = dict(
    unseen_length=5,
    continuation_limit=50,
    first_candidate_limit=12,
    max_bridge_locks=3,
    bridge_beam_width=80,
    bridge_candidate_limit=24,
    bridge_check_limit=20,
    bridge_check_min_depth=1,
    preview_pieces=5,
    pc_max_locks=15,
    pc_max_lines=6,
    pc_candidate_limit=8,
    pc_max_states=4_000,
    signatures=DEFAULT_RUST_PC_SIGNATURES,
)

# Witness budget: concrete plan with OFFLINE lookahead (deep preview, big budget).
WITNESS_KWARGS = dict(
    max_bridge_locks=4,
    bridge_beam_width=200,
    bridge_candidate_limit=48,
    bridge_check_limit=200,
    bridge_check_min_depth=0,
    pc_max_locks=15,
    pc_max_lines=6,
    pc_candidate_limit=32,
    pc_max_states=80_000,
    signatures=DEFAULT_RUST_PC_SIGNATURES,
)


def _log(seed, pieces, t):
    print(
        f"  KEEP seed={seed} piece={pieces} mask_bits={bin(t.key.mask).count('1')} "
        f"hold={t.key.hold} phase={t.key.phase} cov={t.coverage:.2f} "
        f"witness_locks={len(t.witness_plan)}"
    )
    sys.stdout.flush()


def main(argv):
    seeds = [int(s) for s in argv[1:]] or [255808013]
    config = RecoveryConfig()
    print(f"building library from seeds={seeds} (region_lines={REGION_LINES})")
    sys.stdout.flush()
    templates = harvest_templates(
        seeds,
        config,
        region_lines=REGION_LINES,
        coverage_threshold=COVERAGE_THRESHOLD,
        rank_kwargs=RANK_KWARGS,
        witness_kwargs=WITNESS_KWARGS,
        witness_preview=WITNESS_PREVIEW,
        max_pieces=400,
        stride=25,
        target=None,  # no per-seed cap; harvest the whole game
        on_keep=_log,
    )
    save_library(templates, LIBRARY_PATH)
    stats = analyze_recurrence(templates)
    print(f"\nsaved {len(templates)} templates -> {LIBRARY_PATH}")
    print(f"  total_residues_kept: {stats.total_residues_kept}")
    print(f"  distinct_keys:       {stats.distinct_keys}")
    print(f"  max_occurrences:     {stats.max_occurrences}")
    print(f"  mean_occurrences:    {stats.mean_occurrences:.2f}")
    print(f"  coverage min/mean:   {stats.coverage_min:.2f} / {stats.coverage_mean:.2f}")


if __name__ == "__main__":
    main(sys.argv)
```

- [ ] **Step 2: Smoke-check it imports**

Run: `py -3 -c "import build_pc_setup_library"`
Expected: exit 0, no output.

- [ ] **Step 3: Commit**

```bash
git add build_pc_setup_library.py
git commit -m "chore(blitz): driver to build the PC setup library"
```

---

## Task 6: Pilot run + recurrence interpretation

- [ ] **Step 1: Full fast suite**

Run: `py -3 -m unittest tests.test_pc_setup_library`
Expected: all PASS (the `HarvestSmokeTest` is slow — allow a few minutes).

- [ ] **Step 2: Background pilot — 1 seed**

Run in the background (you'll be notified on completion; this is multi-hour):
`py -3 build_pc_setup_library.py 255808013`

- [ ] **Step 3: Independent witness verification**

After the pilot, in a Python shell / quick script, load the library and replay each
witness on a fresh empty board to confirm an all-clear (defense-in-depth on the
artifact):

```python
from ttr.board import Board
from ttr.prng import generate_sequence
from ttr.agent.cost import replay_inputs, DEFAULT_HANDLING
from ttr.agent.blitz.pc_setup_library import load_library

lib = load_library("data/blitz/pc_setup_library.json")
print(f"{len(lib)} templates")
```

(The witnesses are residue-specific, so a standalone all-clear replay needs the
source residue; full re-verification is a sub-project-2 concern. For the pilot,
confirm the library is non-empty and the recurrence stats printed.)

- [ ] **Step 4: Interpret + record**

Read the recurrence stats:
- `max_occurrences > 1` / `mean_occurrences > 1` → keys RECUR across the game →
  `(mask, hold, phase)` templates are reusable → construction/steering is viable;
  sub-project 2 can recognize by exact key.
- `mean_occurrences ≈ 1` (all unique) → keys rarely recur → the library is a memo of
  specific residues → sub-project 3 steering must target masks more generically
  (e.g. mask families / symmetry), and sub-project 2 recognition needs a looser match.
- `distinct_keys` small and `coverage_mean ≈ 1.0` → a tight, high-quality set →
  promising.

Record the numbers and the recurrence verdict in the `blitz-recovery-setup` memory,
and commit the artifact:

```bash
git add data/blitz/pc_setup_library.json
git commit -m "data(blitz): pilot PC setup library + recurrence stats"
```

---

## Self-review notes

- **Spec coverage:** representation/key (Task 1); save/load JSON with mask-as-string
  (Task 2); recurrence analysis + aggregation (Task 3); harvest with guarantee
  (5-preview coverage) + witness (offline-lookahead solve) + injectable hooks
  (Task 4); driver + artifact (Task 5); pilot + recurrence interpretation + memory
  (Task 6). All spec sections covered.
- **Witness vs guarantee:** `rank_kwargs.preview_pieces=5` (guarantee transfers to
  real play) vs `witness_preview=11` with a big `witness_kwargs` budget (existence
  proof via offline lookahead) — matches the corrected spec.
- **Trust of non-None witness:** `harvest_templates` trusts a non-None
  `solve_rust_pc_bridge` result (already all-clear-verified internally); independent
  re-replay is a test/pilot concern, not production code — consistent across Task 4
  and Task 6.
- **Type consistency:** `TemplateKey(mask:int, hold:str|None, phase:int)`,
  `SetupTemplate(key, witness_plan, coverage, occurrences, visible_sample)`,
  `canonical_key(board, *, region_lines)`, `aggregate_templates`,
  `analyze_recurrence -> RecurrenceStats`, `harvest_templates(...)`,
  `_residue_template(...)` — names identical across tasks and the driver.
- **No live-play change:** the module is offline-only; no `recovery.py`/`RecoveryConfig`
  default edits; no regression path to the value baseline.
