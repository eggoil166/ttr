# Committed Guaranteed Opener Route Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the BLITZ opener complete a Perfect Clear deterministically by executing a pre-computed route, instead of re-deriving a 10-lock plan from 5-preview belief every piece.

**Architecture:** A `PcRoute` (an ordered list of board-independent `PcTarget` placements) is committed at the empty board and executed one target per piece, each target resolved against the live board by lookup rather than search. The opener splits at the point where bag 2 becomes necessary: stage 1 is the 6-piece `STANDARD_PCO_HOLD_I` setup, fully determined by bag 1; stage 2 is the completion (held I + 3 bag-2 pieces), looked up once those pieces are visible. Routes are generated offline by the existing `pc_core` Rust solver and validated by replay through ttr's own `Board`.

**Tech Stack:** Python 3.11+, `unittest`, the existing `pc_core` Rust crate (Rust 1.96, release binary already built).

**Spec:** `docs/superpowers/specs/2026-08-24-blitz-committed-opener-route-design.md`

## Global Constraints

- Branch is `blitz-family-graph`. Never push, never merge to `main`.
- Tests run with `py -3 -m unittest`, **not** pytest.
- Windows / PowerShell.
- The current default config is the value layer with PC re-entry **off**
  (`RecoveryConfig.pc_reentry_min_coverage = 1.1`). It must stay off, and the
  ~866K full-game / ~845K-785K recovery-harness baseline must not regress.
- The new opener path is **opt-in** via a config field defaulting to `None`, so
  every existing test and benchmark keeps today's behaviour until explicitly enabled.
- Preview stays realistic (5) for any score claim.
- Route targets are board-independent. Never pre-bake a `LegalLock` into a
  commitment: `input_sequence` is computed for one specific board and goes stale.

---

## File Structure

| File | Responsibility |
|---|---|
| `ttr/agent/blitz/patterns.py` (modify) | Add `used_hold` to `PcTarget` + serializers. Route vocabulary lives here already. |
| `ttr/agent/blitz/route_exec.py` (create) | Target→lock resolution, route replay, the PC validation gate. Shared by generator and executor, so neither `recovery.py` nor the driver grows. |
| `ttr/agent/blitz/recovery.py` (modify) | Commitment state, `_emit_route`, opener wiring. |
| `build_opener_routes.py` (create, repo root) | Offline generator. Sits with the other drivers (`build_pc_setup_library.py`). |
| `data/blitz/pco_setup_routes.json` (generated) | Stage-1 library. |
| `data/blitz/pco_completion_routes.json` (generated) | Stage-2 library. |
| `tests/test_blitz_opener_routes.py` (create) | Unit tests + the route validation gate. |

---

### Task 1: Record hold usage on a route target

`RustPcSolveLock` carries `used_hold`; `PcTarget` does not. Without it a target is
ambiguous — the same `(piece, rot, row, col)` is reachable both directly and via
hold, and picking the wrong one desyncs hold for every later target. The spec's
"hold discipline" risk is exactly this.

`used_hold` is appended **last** so existing positional construction and every
already-saved JSON payload keep working.

**Files:**
- Modify: `ttr/agent/blitz/patterns.py` (`PcTarget`, `pc_target_to_data`, `pc_target_from_data`)
- Test: `tests/test_blitz_opener_routes.py`

**Interfaces:**
- Produces: `PcTarget(..., used_hold: bool = False)`; `pc_target_to_data` emits key
  `"used_hold"`; `pc_target_from_data` reads it with default `False`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_blitz_opener_routes.py`:

```python
from __future__ import annotations

import unittest

from ttr.agent.blitz.patterns import (
    PcTarget,
    pc_target_from_data,
    pc_target_to_data,
)


class PcTargetHoldTest(unittest.TestCase):
    def test_round_trip_preserves_used_hold(self) -> None:
        target = PcTarget(piece="I", rot=1, row=38, col=0, cleared=0, used_hold=True)
        restored = pc_target_from_data(pc_target_to_data(target))
        self.assertTrue(restored.used_hold)
        self.assertEqual(restored, target)

    def test_legacy_payload_without_used_hold_defaults_false(self) -> None:
        legacy = {"piece": "T", "rot": 0, "row": 39, "col": 4, "cleared": 0}
        self.assertFalse(pc_target_from_data(legacy).used_hold)

    def test_default_is_false(self) -> None:
        self.assertFalse(PcTarget(piece="O", rot=0, row=38, col=0, cleared=0).used_hold)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: FAIL — `TypeError: PcTarget.__init__() got an unexpected keyword argument 'used_hold'`

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/patterns.py`, append the field to `PcTarget` (last, after
`expected_score_delta`):

```python
@dataclass(frozen=True)
class PcTarget:
    piece: str
    rot: int
    row: int
    col: int
    cleared: int
    expected_spin_kind: SpinKind | None = None
    expected_hard_drop_cells: int | None = None
    expected_soft_drop_cells: int | None = None
    expected_score_delta: int | None = None
    used_hold: bool = False
```

In `pc_target_to_data`, add to the returned dict:

```python
        "used_hold": target.used_hold,
```

In `pc_target_from_data`, add to the `PcTarget(...)` call:

```python
        used_hold=bool(data.get("used_hold", False)),
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: PASS (3 tests)

Then confirm nothing else broke:

Run: `py -3 -m unittest`
Expected: PASS — same result as before this task.

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/patterns.py tests/test_blitz_opener_routes.py
git commit -m "feat(blitz): record hold usage on PcTarget"
```

---

### Task 2: Resolve a target against a live board, and replay a route

A target names a landing; the live board either admits it or the route is dead.
This is a lookup over already-enumerated legal locks — **not** a search. Keeping it
in its own module lets both the generator and the executor use it.

**Files:**
- Create: `ttr/agent/blitz/route_exec.py`
- Test: `tests/test_blitz_opener_routes.py`

**Interfaces:**
- Consumes: `PcTarget.used_hold` (Task 1).
- Produces:
  - `resolve_target(board, target, *, allow_hold=True, handling=DEFAULT_HANDLING) -> LegalLock | None`
  - `replay_route(board, route, *, allow_hold=True, handling=DEFAULT_HANDLING) -> Board | None`
  - `target_from_lock(lock) -> PcTarget`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_blitz_opener_routes.py`:

```python
from ttr.agent.blitz.patterns import PcRoute
from ttr.agent.blitz.route_exec import (
    replay_route,
    resolve_target,
    target_from_lock,
)
from ttr.agent.input_planner import cached_legal_locks
from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary


def _osilz_board():
    current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
    return _board_from_blitz_rust_boundary(current, hold, preview, bag_index)


class ResolveTargetTest(unittest.TestCase):
    def test_resolves_a_lock_taken_from_the_same_board(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        resolved = resolve_target(board, target_from_lock(lock))
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.piece, lock.piece)
        self.assertEqual(resolved.final_rot, lock.final_rot)
        self.assertEqual(resolved.final_row, lock.final_row)
        self.assertEqual(resolved.final_col, lock.final_col)
        self.assertEqual(resolved.used_hold, lock.used_hold)

    def test_unreachable_target_returns_none(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        bogus = target_from_lock(lock)
        # Row 0 is the top of a 40-row board; no hard-dropped lock lands there.
        resolved = resolve_target(board, PcTarget(
            piece=bogus.piece, rot=bogus.rot, row=0, col=bogus.col, cleared=0,
            used_hold=bogus.used_hold,
        ))
        self.assertIsNone(resolved)

    def test_hold_flag_discriminates(self) -> None:
        board = _osilz_board()
        locks = cached_legal_locks(board)
        held = next(lock for lock in locks if lock.used_hold)
        flipped = PcTarget(
            piece=held.piece, rot=held.final_rot, row=held.final_row,
            col=held.final_col, cleared=held.lines_cleared, used_hold=False,
        )
        # Same landing, wrong provenance: must not resolve to the hold lock.
        resolved = resolve_target(board, flipped)
        self.assertTrue(resolved is None or resolved.used_hold is False)


class ReplayRouteTest(unittest.TestCase):
    def test_replays_a_route_built_from_real_locks(self) -> None:
        board = _osilz_board()
        first = cached_legal_locks(board)[0]
        second = cached_legal_locks(first.board)[0]
        route = PcRoute(
            name="two-step",
            targets=(target_from_lock(first), target_from_lock(second)),
        )
        result = replay_route(board, route)
        self.assertIsNotNone(result)
        self.assertEqual(len(result.lock_history), len(board.lock_history) + 2)

    def test_returns_none_when_a_target_is_unreachable(self) -> None:
        board = _osilz_board()
        first = cached_legal_locks(board)[0]
        dead = PcTarget(piece=first.piece, rot=first.final_rot, row=0,
                        col=first.final_col, cleared=0, used_hold=first.used_hold)
        route = PcRoute(name="dead", targets=(target_from_lock(first), dead))
        self.assertIsNone(replay_route(board, route))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'ttr.agent.blitz.route_exec'`

- [ ] **Step 3: Write minimal implementation**

Create `ttr/agent/blitz/route_exec.py`:

```python
"""Execute a pre-computed PC route against a live board.

A route target names a concrete landing, not an input sequence: input
sequences are board-dependent and go stale as the board fills, whereas
``(piece, rot, row, col, used_hold)`` is a property of the placement itself.
Resolving a target is therefore a lookup over the already-enumerated legal
locks, never a search.
"""

from __future__ import annotations

from ttr.board import Board

from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock, cached_legal_locks
from .patterns import PcRoute, PcTarget


def target_from_lock(lock: LegalLock) -> PcTarget:
    """Describe a lock as a board-independent route target."""
    return PcTarget(
        piece=lock.piece,
        rot=lock.final_rot,
        row=lock.final_row,
        col=lock.final_col,
        cleared=lock.lines_cleared,
        used_hold=lock.used_hold,
    )


def resolve_target(
    board: Board,
    target: PcTarget,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> LegalLock | None:
    """Return the legal lock on ``board`` that realises ``target``, else None."""
    for lock in cached_legal_locks(board, allow_hold=allow_hold, handling=handling):
        if (
            lock.piece == target.piece
            and lock.final_rot == target.rot
            and lock.final_row == target.row
            and lock.final_col == target.col
            and lock.used_hold == target.used_hold
        ):
            return lock
    return None


def replay_route(
    board: Board,
    route: PcRoute,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> Board | None:
    """Execute every target in order; return the final board, else None."""
    current = board
    for target in route.targets:
        lock = resolve_target(
            current, target, allow_hold=allow_hold, handling=handling
        )
        if lock is None:
            return None
        current = lock.board
    return current
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/route_exec.py tests/test_blitz_opener_routes.py
git commit -m "feat(blitz): resolve route targets against a live board"
```

---

### Task 3: The route validation gate

The spec's highest-likelihood failure is a coordinate/orientation mismatch producing
routes that look structurally valid and clear nothing. The defence is that a route
claiming to be a PC must **demonstrably empty the board** when replayed through
ttr's own `Board`.

**Files:**
- Modify: `ttr/agent/blitz/route_exec.py`
- Test: `tests/test_blitz_opener_routes.py`

**Interfaces:**
- Consumes: `replay_route` (Task 2).
- Produces:
  - `board_is_empty(board) -> bool`
  - `route_reaches_empty(board, route, *, allow_hold=True, handling=DEFAULT_HANDLING) -> bool`
  - `validate_routes(board_for, routes) -> tuple[PcRoute, ...]` — raises `RouteValidationError` on the first route that does not empty the board.
  - `RouteValidationError(Exception)`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_blitz_opener_routes.py`:

```python
from ttr.agent.blitz.route_exec import (
    RouteValidationError,
    board_is_empty,
    route_reaches_empty,
    validate_routes,
)


class RouteGateTest(unittest.TestCase):
    def test_fresh_board_is_empty(self) -> None:
        self.assertTrue(board_is_empty(_osilz_board()))

    def test_board_with_one_lock_is_not_empty(self) -> None:
        board = _osilz_board()
        placed = cached_legal_locks(board)[0].board
        self.assertFalse(board_is_empty(placed))

    def test_route_that_does_not_clear_fails_the_gate(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        route = PcRoute(name="one-piece", targets=(target_from_lock(lock),))
        self.assertFalse(route_reaches_empty(board, route))

    def test_validate_routes_raises_on_a_non_clearing_route(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        route = PcRoute(name="one-piece", targets=(target_from_lock(lock),))
        with self.assertRaises(RouteValidationError):
            validate_routes(lambda _route: _osilz_board(), (route,))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: FAIL — `ImportError: cannot import name 'RouteValidationError'`

- [ ] **Step 3: Write minimal implementation**

Append to `ttr/agent/blitz/route_exec.py`:

```python
from collections.abc import Callable, Iterable

from ttr.board import BOARD_COLS, BOARD_ROWS


class RouteValidationError(Exception):
    """A route in a generated library does not actually perfect-clear."""


def board_is_empty(board: Board) -> bool:
    """True when no cell on the board is occupied."""
    return not any(
        board.grid[row][col]
        for row in range(BOARD_ROWS)
        for col in range(BOARD_COLS)
    )


def route_reaches_empty(
    board: Board,
    route: PcRoute,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> bool:
    """True when replaying every target leaves a genuinely empty board."""
    result = replay_route(board, route, allow_hold=allow_hold, handling=handling)
    return result is not None and board_is_empty(result)


def validate_routes(
    board_for: Callable[[PcRoute], Board],
    routes: Iterable[PcRoute],
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> tuple[PcRoute, ...]:
    """Return the routes, having proved each one empties its starting board.

    ``board_for`` builds the board a route claims to start from. A route that
    does not empty that board indicates a generator or coordinate bug and is
    raised rather than skipped: silently dropping it would hide the bug.
    """
    checked: list[PcRoute] = []
    for route in routes:
        if not route_reaches_empty(
            board_for(route), route, allow_hold=allow_hold, handling=handling
        ):
            raise RouteValidationError(
                f"route {route.name!r} does not perfect-clear its start board"
            )
        checked.append(route)
    return tuple(checked)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/route_exec.py tests/test_blitz_opener_routes.py
git commit -m "feat(blitz): route validation gate proves a route perfect-clears"
```

---

### Task 4: Commitment state and the route emitter

`state.queued` holds `LegalLock` objects and `_emit_queued` validates them by
replaying `input_sequence`. Routes need a parallel path that stores targets and
resolves per piece. The existing `queued` path is left untouched for the (disabled)
re-entry feature.

**Files:**
- Modify: `ttr/agent/blitz/recovery.py` (`_CommitmentState`, new `_emit_route`, `PcFunnel`)
- Test: `tests/test_blitz_opener_routes.py`

**Interfaces:**
- Consumes: `resolve_target` (Task 2).
- Produces:
  - `_CommitmentState.route: PcRoute | None = None`, `.route_index: int = 0`
  - `_emit_route(board, state, config) -> _PcHookResult | None`
  - `PcFunnel.route_commit`, `.route_pieces`, `.route_complete`, `.route_bail` counters

- [ ] **Step 1: Write the failing test**

Append to `tests/test_blitz_opener_routes.py`:

```python
from ttr.agent.blitz.recovery import RecoveryConfig, _CommitmentState, _emit_route


class EmitRouteTest(unittest.TestCase):
    def test_emits_targets_in_order_and_advances(self) -> None:
        board = _osilz_board()
        first = cached_legal_locks(board)[0]
        second = cached_legal_locks(first.board)[0]
        state = _CommitmentState()
        state.route = PcRoute(
            name="two-step",
            targets=(target_from_lock(first), target_from_lock(second)),
        )
        config = RecoveryConfig()

        emitted = _emit_route(board, state, config)
        self.assertIsNotNone(emitted)
        self.assertEqual(emitted.source, "pc-route")
        self.assertEqual(state.route_index, 1)
        self.assertEqual(emitted.lock.final_col, first.final_col)

        emitted2 = _emit_route(first.board, state, config)
        self.assertIsNotNone(emitted2)
        self.assertEqual(state.route_index, 2)

    def test_clears_route_when_exhausted(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        state = _CommitmentState()
        state.route = PcRoute(name="one", targets=(target_from_lock(lock),))
        config = RecoveryConfig()

        self.assertIsNotNone(_emit_route(board, state, config))
        self.assertIsNone(_emit_route(lock.board, state, config))
        self.assertIsNone(state.route)
        self.assertEqual(state.route_index, 0)

    def test_abandons_route_when_target_unresolvable(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        state = _CommitmentState()
        state.route = PcRoute(
            name="dead",
            targets=(PcTarget(piece=lock.piece, rot=lock.final_rot, row=0,
                              col=lock.final_col, cleared=0,
                              used_hold=lock.used_hold),),
        )
        config = RecoveryConfig()

        self.assertIsNone(_emit_route(board, state, config))
        self.assertIsNone(state.route)
        self.assertEqual(state.funnel.route_bail, 1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: FAIL — `ImportError: cannot import name '_emit_route'`

- [ ] **Step 3: Write minimal implementation**

In `ttr/agent/blitz/recovery.py`, add the import near the other local imports:

```python
from .patterns import PcRoute
from .route_exec import resolve_target
```

Add the counters to `PcFunnel` (after `reentry_bail`):

```python
    route_commit: int = 0
    route_pieces: int = 0
    route_complete: int = 0
    route_bail: int = 0
    route_miss_setup: int = 0
    route_miss_completion: int = 0
```

`route_miss_setup` and `route_miss_completion` are counted separately on purpose.
A stage-2 miss is the PCO's genuine ~15% failure rate and is expected; a stage-1
miss should be near zero once every ordering is covered, so the two must never be
summed into one number.

Add the fields to `_CommitmentState` (after `reentry_in_progress`):

```python
    route: PcRoute | None = None
    route_index: int = 0
```

Add `_emit_route` next to `_emit_queued`:

```python
def _emit_route(board, state, config: RecoveryConfig):
    """Emit the next target of a committed route, or abandon the route.

    Targets are resolved against the live board each piece: the route stores
    landings, not input sequences, so nothing here can go stale. A target that
    the board will not admit means the route is no longer executable, and the
    commitment is dropped immediately rather than retried per piece.
    """
    route = state.route
    if route is None:
        return None
    if state.route_index >= len(route.targets):
        state.route = None
        state.route_index = 0
        return None
    target = route.targets[state.route_index]
    lock = resolve_target(
        board,
        target,
        allow_hold=config.allow_hold,
        handling=config.handling,
    )
    if lock is None:
        state.route = None
        state.route_index = 0
        state.funnel.route_bail += 1
        return None
    state.route_index += 1
    state.funnel.route_pieces += 1
    return _PcHookResult(lock=lock, source="pc-route")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: PASS

Then: `py -3 -m unittest`
Expected: PASS — unchanged from baseline.

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_opener_routes.py
git commit -m "feat(blitz): deterministic route emitter in the commitment state"
```

---

### Task 5: Commit a stage-1 route at the empty board

Wire the emitter into `_default_pc_hook`. Gated on a new config field defaulting to
`None`, so the current default behaviour is bit-identical until a library is
supplied.

**Files:**
- Modify: `ttr/agent/blitz/recovery.py` (`RecoveryConfig`, `_default_pc_hook`)
- Test: `tests/test_blitz_opener_routes.py`

**Interfaces:**
- Consumes: `_emit_route` (Task 4).
- Produces: `RecoveryConfig.opener_route_library: PcTransitionLibrary | None = None`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_blitz_opener_routes.py`:

```python
from ttr.agent.blitz.patterns import PcTransitionLibrary
from ttr.agent.blitz.recovery import RecoveryPolicy


class OpenerRouteWiringTest(unittest.TestCase):
    def test_library_defaults_to_none_so_behaviour_is_unchanged(self) -> None:
        self.assertIsNone(RecoveryConfig().opener_route_library)

    def test_empty_board_commits_a_matching_route(self) -> None:
        board = _osilz_board()
        first = cached_legal_locks(board)[0]
        second = cached_legal_locks(first.board)[0]
        route = PcRoute(
            name="stage1",
            targets=(target_from_lock(first), target_from_lock(second)),
            start_observation=_route_observation(board),
        )
        config = RecoveryConfig(
            opener_route_library=PcTransitionLibrary((route,)),
        )
        policy = RecoveryPolicy.with_defaults(config)

        decision = policy.choose(board, score_state=None)
        self.assertIsNotNone(decision)
        self.assertEqual(decision.source, "pc-route")
        self.assertEqual(policy.pc_funnel.route_commit, 1)

    def test_no_matching_route_falls_through(self) -> None:
        board = _osilz_board()
        other = _parse_blitz_rust_boundary("S,-,ZJLIO,1")
        mismatched = PcRoute(
            name="elsewhere",
            targets=(),
            start_observation=PcRouteObservation(
                current=other[0], hold=None, preview=tuple(other[2]),
                next_queue_bag_index=other[3],
            ),
        )
        config = RecoveryConfig(
            opener_route_library=PcTransitionLibrary((mismatched,)),
        )
        policy = RecoveryPolicy.with_defaults(config)

        decision = policy.choose(board, score_state=None)
        # Falls through to the existing hooks rather than erroring.
        self.assertTrue(decision is None or decision.source != "pc-route")
```

Add the imports this test needs at the top of the file:

```python
from ttr.agent.blitz.patterns import PcRouteObservation, _route_observation
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: FAIL — `TypeError: RecoveryConfig.__init__() got an unexpected keyword argument 'opener_route_library'`

- [ ] **Step 3: Write minimal implementation**

In `recovery.py`, extend the import:

```python
from .patterns import PcRoute, PcTransitionLibrary, _route_observation
```

Add to `RecoveryConfig` (after `pc_reentry_max_lead`):

```python
    # Committed opener routes. None = disabled, which is today's behaviour.
    # A library here replaces the opener's per-piece belief re-search with
    # deterministic execution of a pre-computed, replay-validated route.
    opener_route_library: "PcTransitionLibrary | None" = None
```

In `_default_pc_hook`, drain an active route **before** any other work (right after
the `at_empty` reset block, ahead of the `state.queued` check):

```python
    if state.route is not None:
        emitted = _emit_route(board, state, config)
        if emitted is not None:
            return emitted
```

Then, inside the existing `if at_empty:` branch, commit a route ahead of the
`choose_rust_pc_lock` call:

```python
    if at_empty and config.opener_route_library is not None:
        candidates = config.opener_route_library.routes_for_observation(
            _route_observation(board)
        )
        for candidate in candidates:
            if not candidate.targets:
                continue
            state.route = candidate
            state.route_index = 0
            emitted = _emit_route(board, state, config)
            if emitted is not None:
                state.funnel.route_commit += 1
                return emitted
        # No committed route fired; fall through to existing behaviour.
        state.funnel.route_miss_setup += 1
```

Also clear the route in the `at_empty` reset block, alongside the other resets:

```python
        if state.route is not None:
            state.funnel.route_complete += 1
        state.route = None
        state.route_index = 0
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: PASS

Then: `py -3 -m unittest`
Expected: PASS — unchanged from baseline, because the library defaults to `None`.

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_opener_routes.py
git commit -m "feat(blitz): commit a stage-1 opener route at the empty board"
```

---

### Task 6: Hand off to the stage-2 completion route

When the stage-1 route exhausts, the board holds the PCO residue and bag-2 pieces
are now visible. Look up the completion and commit it the same way. The boundary is
read from the route (`state.route is None` after exhaustion), never from a lock index.

**Files:**
- Modify: `ttr/agent/blitz/recovery.py` (`RecoveryConfig`, `_default_pc_hook`)
- Test: `tests/test_blitz_opener_routes.py`

**Interfaces:**
- Consumes: Task 5's commit path.
- Produces: `RecoveryConfig.completion_route_library: PcTransitionLibrary | None = None`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_blitz_opener_routes.py`:

```python
class CompletionHandoffTest(unittest.TestCase):
    def test_completion_library_defaults_to_none(self) -> None:
        self.assertIsNone(RecoveryConfig().completion_route_library)

    def test_commits_a_completion_route_after_stage_one(self) -> None:
        board = _osilz_board()
        first = cached_legal_locks(board)[0]
        after_first = first.board
        second = cached_legal_locks(after_first)[0]

        stage1 = PcRoute(
            name="stage1",
            targets=(target_from_lock(first),),
            start_observation=_route_observation(board),
        )
        stage2 = PcRoute(
            name="stage2",
            targets=(target_from_lock(second),),
            start_observation=_route_observation(after_first),
        )
        config = RecoveryConfig(
            opener_route_library=PcTransitionLibrary((stage1,)),
            completion_route_library=PcTransitionLibrary((stage2,)),
        )
        policy = RecoveryPolicy.with_defaults(config)

        first_decision = policy.choose(board, score_state=None)
        self.assertEqual(first_decision.source, "pc-route")

        second_decision = policy.choose(after_first, score_state=None)
        self.assertIsNotNone(second_decision)
        self.assertEqual(second_decision.source, "pc-route")
        self.assertEqual(policy.pc_funnel.route_commit, 2)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: FAIL — `TypeError: RecoveryConfig.__init__() got an unexpected keyword argument 'completion_route_library'`

- [ ] **Step 3: Write minimal implementation**

Add to `RecoveryConfig`, directly after `opener_route_library`:

```python
    # Stage-2 completion routes, looked up once bag 2 is visible.
    completion_route_library: "PcTransitionLibrary | None" = None
```

In `_default_pc_hook`, after the stage-1 commit block, add the non-empty-board
completion lookup. It runs only when no route is active and the board is not empty:

```python
    if (
        not at_empty
        and state.route is None
        and config.completion_route_library is not None
    ):
        candidates = config.completion_route_library.routes_for_observation(
            _route_observation(board)
        )
        for candidate in candidates:
            if not candidate.targets:
                continue
            state.route = candidate
            state.route_index = 0
            emitted = _emit_route(board, state, config)
            if emitted is not None:
                state.funnel.route_commit += 1
                return emitted
        state.funnel.route_miss_completion += 1
```

Guard this so it only fires once per residue rather than every piece of the rest of
the game: it must run only while the board still looks like a PCO residue. Reuse the
existing cheap pre-filter already in this module:

```python
    if (
        not at_empty
        and state.route is None
        and config.completion_route_library is not None
        and _board_is_pc_able(board, config)
    ):
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: PASS

Then: `py -3 -m unittest`
Expected: PASS — unchanged from baseline.

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/recovery.py tests/test_blitz_opener_routes.py
git commit -m "feat(blitz): hand off to the stage-2 completion route"
```

---

### Task 7: Generate the stage-1 setup routes

`STANDARD_PCO_HOLD_I` assigns a fixed cell set to each of Z, T, S, J, O, L — six
pieces, 24 cells in rows 36-39, I excluded because it is held. For a given bag-1
ordering the *order* is forced (you may only place the current piece or the held
one), so the search is a DFS with at most two branches per step. Not every ordering
can realise the pattern; those are stage-1 misses and are counted.

**Files:**
- Create: `build_opener_routes.py`
- Test: `tests/test_blitz_opener_routes.py`

**Interfaces:**
- Consumes: `target_from_lock` (Task 2), `route_reaches_empty` (Task 3).
- Produces:
  - `added_cells(before, after) -> frozenset[tuple[int, int]]`
  - `build_setup_route(bag_order, *, pattern=STANDARD_PCO_HOLD_I) -> PcRoute | None`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_blitz_opener_routes.py`:

```python
from build_opener_routes import added_cells, build_setup_route
from ttr.agent.blitz.patterns import STANDARD_PCO_HOLD_I


class SetupRouteTest(unittest.TestCase):
    def test_added_cells_reports_exactly_the_new_cells(self) -> None:
        board = _osilz_board()
        lock = cached_legal_locks(board)[0]
        cells = added_cells(board.grid, lock.new_grid)
        self.assertEqual(len(cells), 4)

    def test_known_pco_order_builds_a_six_target_route(self) -> None:
        # I first so it goes straight to hold, then the six pattern pieces.
        route = build_setup_route("ISZLOTJ")
        self.assertIsNotNone(route)
        self.assertEqual(len(route.targets), 6)
        self.assertNotIn("I", {target.piece for target in route.targets})

    def test_route_fills_exactly_the_pattern_cells(self) -> None:
        route = build_setup_route("ISZLOTJ")
        expected = frozenset().union(*STANDARD_PCO_HOLD_I.values())
        self.assertEqual(len(expected), 24)
        placed = frozenset().union(
            *(STANDARD_PCO_HOLD_I[target.piece] for target in route.targets)
        )
        self.assertEqual(placed, expected)

    def test_returns_none_when_the_pattern_is_unreachable(self) -> None:
        # A bag that cannot be a bag: duplicate pieces, no valid assignment.
        self.assertIsNone(build_setup_route("IIIIIII"))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'build_opener_routes'`

- [ ] **Step 3: Write minimal implementation**

Create `build_opener_routes.py` at the repo root:

```python
"""Generate the committed opener route libraries.

Run once; the JSON output is committed to git and loaded at play time. This
script is never invoked during play.

    py -3 build_opener_routes.py
"""

from __future__ import annotations

from ttr.agent.blitz.patterns import (
    STANDARD_PCO_HOLD_I,
    PcRoute,
    Pattern,
    _route_observation,
)
from ttr.agent.blitz.route_exec import target_from_lock
from ttr.agent.input_planner import cached_legal_locks
from ttr.board import BOARD_COLS, BOARD_ROWS, Board

BAG = "IJLOSTZ"


def added_cells(before, after) -> frozenset[tuple[int, int]]:
    """Cells occupied in ``after`` but not in ``before``."""
    return frozenset(
        (row, col)
        for row in range(BOARD_ROWS)
        for col in range(BOARD_COLS)
        if after[row][col] and not before[row][col]
    )


def build_setup_route(
    bag_order: str,
    *,
    pattern: Pattern = STANDARD_PCO_HOLD_I,
) -> PcRoute | None:
    """Realise ``pattern`` from a bag-1 ordering, holding the piece it omits.

    At each step only two pieces are placeable — the current one and the held
    one — so this is a DFS with branching factor two, not a search over
    placements. Returns None when the ordering cannot realise the pattern.
    """
    # Board.__init__ spawns the first piece itself; do not advance the queue.
    board = Board(list(bag_order) + list(BAG))
    # Key the route with the same function the executor uses at runtime, so a
    # library lookup cannot miss on a subtly different observation.
    observation = _route_observation(board)

    def walk(state: Board, remaining: frozenset[str]) -> tuple | None:
        if not remaining:
            return ()
        for lock in cached_legal_locks(state, allow_hold=True):
            if lock.piece not in remaining:
                continue
            if lock.lines_cleared:
                continue
            if added_cells(state.grid, lock.new_grid) != pattern[lock.piece]:
                continue
            tail = walk(lock.board, remaining - {lock.piece})
            if tail is not None:
                return (target_from_lock(lock),) + tail
        return None

    targets = walk(board, frozenset(pattern))
    if targets is None:
        return None
    return PcRoute(
        name=f"pco-setup-{bag_order}",
        targets=targets,
        start_observation=observation,
    )


if __name__ == "__main__":
    raise SystemExit(main())
```

> `start_observation` is **required**, not decorative: `PcTransitionLibrary` files
> a route with no observation under `_unkeyed` and then returns it for *every*
> lookup, so an unkeyed setup route would be committed against boards it was never
> built for. `main()` arrives in Task 8; until then run the tests, not the script.

- [ ] **Step 4: Run tests to verify they pass**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add build_opener_routes.py tests/test_blitz_opener_routes.py
git commit -m "feat(blitz): generate PCO stage-1 setup routes"
```

---

### Task 8: Generate stage-2 completions and write both libraries

Because the pattern is a fixed cell set, **every** ordering that completes stage 1
lands on the same residue. So the completion search is one residue against the bag-2
prefixes that matter (7·6·5·4 = 840), solved by the existing `pc_core` binary. The
pure-Python solver cross-checks a sample.

**Files:**
- Modify: `build_opener_routes.py`
- Test: `tests/test_blitz_opener_routes.py`

**Interfaces:**
- Consumes: `build_setup_route` (Task 7), `validate_routes` (Task 3).
- Produces:
  - `residue_board(setup_route) -> Board`
  - `build_completion_routes(residue, prefixes) -> tuple[tuple[PcRoute, ...], dict]`
  - `main() -> int`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_blitz_opener_routes.py`:

```python
from build_opener_routes import residue_board


class ResidueTest(unittest.TestCase):
    def test_residue_has_sixteen_free_cells_in_the_bottom_four_rows(self) -> None:
        board = residue_board("ISZLOTJ")
        free = sum(
            1
            for row in range(36, 40)
            for col in range(10)
            if not board.grid[row][col]
        )
        # 40 cells in rows 36-39, 24 filled by the six pattern pieces.
        self.assertEqual(free, 16)

    def test_every_ordering_lands_on_the_same_residue(self) -> None:
        if build_setup_route("IZSTOLJ") is None:
            self.skipTest("ordering cannot realise the pattern")
        occupied_a = [
            [bool(cell) for cell in row] for row in residue_board("ISZLOTJ").grid
        ]
        occupied_b = [
            [bool(cell) for cell in row] for row in residue_board("IZSTOLJ").grid
        ]
        self.assertEqual(occupied_a, occupied_b)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: FAIL — `ImportError: cannot import name 'residue_board'`

- [ ] **Step 3: Write minimal implementation**

Append to `build_opener_routes.py`:

```python
import itertools
import json
from pathlib import Path

from ttr.agent.blitz.patterns import (
    PcRouteObservation,
    save_pc_routes_json,
)
from ttr.agent.blitz.route_exec import RouteValidationError, replay_route
from ttr.agent.blitz.rust_core import solve_rust_pc_boundary

SETUP_PATH = Path("data/blitz/pco_setup_routes.json")
COMPLETION_PATH = Path("data/blitz/pco_completion_routes.json")
COVERAGE_PATH = Path("data/blitz/pco_route_coverage.json")


def residue_board(bag_order: str) -> Board:
    """The board left after the stage-1 setup route for ``bag_order`` executes."""
    route = build_setup_route(bag_order)
    if route is None:
        raise RouteValidationError(f"{bag_order} cannot realise the pattern")
    board = Board(list(bag_order) + list(BAG))
    result = replay_route(board, route)
    if result is None:
        raise RouteValidationError(f"setup route {route.name!r} does not replay")
    return result


def _bottom_four_mask(board: Board) -> int:
    """Bitmask of occupied cells in rows 36-39, row-major from row 36."""
    mask = 0
    for index, (row, col) in enumerate(
        (r, c) for r in range(36, 40) for c in range(BOARD_COLS)
    ):
        if board.grid[row][col]:
            mask |= 1 << index
    return mask


def build_completion_routes(
    residue: Board,
    prefixes: tuple[str, ...],
) -> tuple[tuple[PcRoute, ...], dict]:
    """Solve the PC completion for each bag-2 prefix against one residue."""
    mask = _bottom_four_mask(residue)
    routes: list[PcRoute] = []
    solved = 0
    for prefix in prefixes:
        result = solve_rust_pc_boundary(
            current=prefix[0],
            hold="I",
            preview=prefix[1:],
            bag_index=0,
            initial_mask=mask,
            max_locks=4,
            max_lines=4,
        )
        if not result.plans:
            continue
        plan = result.plans[0]
        routes.append(
            PcRoute(
                name=f"pco-completion-{prefix}",
                targets=tuple(
                    PcTarget(
                        piece=lock.piece,
                        rot=lock.rot,
                        row=lock.row,
                        col=lock.col,
                        cleared=lock.lines_cleared,
                        used_hold=lock.used_hold,
                    )
                    for lock in plan.locks
                ),
                start_observation=PcRouteObservation(
                    current=prefix[0],
                    hold="I",
                    preview=tuple(prefix[1:]),
                    next_queue_bag_index=0,
                ),
            )
        )
        solved += 1
    coverage = {
        "prefixes_tested": len(prefixes),
        "prefixes_solved": solved,
        "rate": solved / len(prefixes) if prefixes else 0.0,
    }
    return tuple(routes), coverage


def main() -> int:
    setup_routes = []
    setup_misses = 0
    first_order: str | None = None
    for order in itertools.permutations(BAG):
        text = "".join(order)
        route = build_setup_route(text)
        if route is None:
            setup_misses += 1
            continue
        if first_order is None:
            first_order = text
        setup_routes.append(route)

    if first_order is None:
        raise RouteValidationError("no bag ordering realises the pattern")

    residue = residue_board(first_order)
    prefixes = tuple(
        "".join(p) for p in itertools.permutations(BAG, 4)
    )
    completion_routes, coverage = build_completion_routes(residue, prefixes)

    save_pc_routes_json(tuple(setup_routes), SETUP_PATH)
    save_pc_routes_json(completion_routes, COMPLETION_PATH)
    coverage.update(
        {
            "setup_orderings_tested": 5040,
            "setup_orderings_solved": len(setup_routes),
            "setup_misses": setup_misses,
        }
    )
    COVERAGE_PATH.write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    print(json.dumps(coverage, indent=2))
    return 0
```

Add `PcTarget` to the imports at the top of the file.

- [ ] **Step 4: Run tests, then generate**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: PASS

Run: `py -3 build_opener_routes.py`
Expected: prints a coverage JSON block and writes three files under `data/blitz/`.

**Acceptance check on the printed coverage.** The product of the setup and
completion rates should land near the published PCO-with-I-held figure of **84.64%**.
Materially below that — especially near 61.19%, the no-hold-I rate — means hold is
being spent somewhere it shouldn't be. Investigate before continuing; do not tune
the number.

- [ ] **Step 5: Commit**

```bash
git add build_opener_routes.py tests/test_blitz_opener_routes.py data/blitz/pco_setup_routes.json data/blitz/pco_completion_routes.json data/blitz/pco_route_coverage.json
git commit -m "feat(blitz): generate PCO completion routes and both libraries"
```

---

### Task 9: Prove the routes clear, and that nothing regressed

Two gates. First, every generated route must empty its board when replayed through
ttr's `Board` — the defence against a coordinate bug. Second, the value-layer
default must not move.

**Files:**
- Modify: `tests/test_blitz_opener_routes.py`
- Test: same file

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_blitz_opener_routes.py`:

```python
from ttr.agent.blitz.patterns import load_pc_routes_json
from ttr.agent.blitz.route_exec import board_is_empty


class GeneratedLibraryTest(unittest.TestCase):
    def test_completion_routes_actually_perfect_clear(self) -> None:
        from build_opener_routes import (
            COMPLETION_PATH,
            SETUP_PATH,
            residue_board,
        )

        setups = load_pc_routes_json(SETUP_PATH)
        completions = load_pc_routes_json(COMPLETION_PATH)
        self.assertTrue(setups)
        self.assertTrue(completions)

        residue = residue_board("ISZLOTJ")
        checked = 0
        for route in completions[:25]:
            result = replay_route(residue, route)
            self.assertIsNotNone(result, f"{route.name} did not replay")
            self.assertTrue(board_is_empty(result), f"{route.name} did not clear")
            checked += 1
        self.assertGreater(checked, 0)

    def test_setup_routes_fill_the_pattern(self) -> None:
        from build_opener_routes import SETUP_PATH

        expected = frozenset().union(*STANDARD_PCO_HOLD_I.values())
        for route in load_pc_routes_json(SETUP_PATH)[:25]:
            placed = frozenset().union(
                *(STANDARD_PCO_HOLD_I[t.piece] for t in route.targets)
            )
            self.assertEqual(placed, expected, route.name)

    def test_python_solver_agrees_with_the_rust_generated_completions(self) -> None:
        """Independent cross-check on the coordinate bridge.

        The routes were produced by the Rust solver. The pure-Python exact
        solver is a separately written implementation; where the library says a
        residue plus a bag-2 prefix is PC-able, Python must agree. Disagreement
        means one side's board conventions are wrong, which is precisely the
        failure the import gate alone could miss if both the generator and the
        gate shared a mistaken assumption.
        """
        from build_opener_routes import COMPLETION_PATH, residue_board
        from ttr.agent.blitz.pc_solver import solve_visible_pc_completion

        residue = residue_board("ISZLOTJ")
        checked = 0
        for route in load_pc_routes_json(COMPLETION_PATH)[:10]:
            observation = route.start_observation
            self.assertIsNotNone(observation)
            board = Board([observation.current, *observation.preview])
            board.hold = observation.hold
            board.hold_used = False
            for row in range(BOARD_ROWS):
                for col in range(BOARD_COLS):
                    board.grid[row][col] = residue.grid[row][col]
            self.assertIsNotNone(
                solve_visible_pc_completion(board),
                f"python solver found no completion the rust solver claimed: {route.name}",
            )
            checked += 1
        self.assertGreater(checked, 0)
```

Add these imports to the test file if not already present:

```python
from ttr.agent.blitz.route_exec import replay_route
from ttr.board import BOARD_COLS, BOARD_ROWS, Board
```

- [ ] **Step 2: Run test to verify it fails or passes for the right reason**

Run: `py -3 -m unittest tests.test_blitz_opener_routes -v`
Expected: PASS if the generator is correct. **A failure here is the coordinate bug
the spec predicted** — fix the generator, not the test.

- [ ] **Step 3: Run the regression gate**

Run: `py -3 -m unittest`
Expected: PASS, identical to the pre-task baseline.

Then confirm the default config is untouched. Probe **two seeds first** — the handoff
is explicit that no multi-hour sweep starts without a short probe:

```bash
py -3 -c "from ttr.agent.blitz.benchmark import evaluate_recovery_seed; \
[print(s, evaluate_recovery_seed(s).score) for s in (255808013, 550069346)]"
```

Expected: scores in the ~845K/785K band, unchanged from before this branch of work.

- [ ] **Step 4: Measure the opener with routes enabled**

```bash
py -3 -c "
from ttr.agent.blitz.benchmark import evaluate_recovery_seed
from ttr.agent.blitz.patterns import PcTransitionLibrary, load_pc_routes_json
from ttr.agent.blitz.recovery import RecoveryConfig
from build_opener_routes import COMPLETION_PATH, SETUP_PATH
config = RecoveryConfig(
    opener_route_library=PcTransitionLibrary(load_pc_routes_json(SETUP_PATH)),
    completion_route_library=PcTransitionLibrary(load_pc_routes_json(COMPLETION_PATH)),
)
for seed in (255808013, 550069346):
    result = evaluate_recovery_seed(seed, config=config)
    print(seed, result.score, dict(result.pc_funnel))
"
```

Expected on the probe: `route_commit >= 1` and `route_complete >= 1` on at least one
of the two seeds, with `route_miss_setup` at or near zero.

Only then widen to a full seed sweep, in the background. Success is
`route_complete >= 1` on roughly **85%** of seeds, attributable to the committed
route rather than an incidental fallback all-clear, with full-game score at or above
the ~866K baseline.

If `route_complete` lands near **61%**, hold is being spent somewhere the route
assumed it would be kept — check `used_hold` on the stage-1 targets before touching
anything else.

- [ ] **Step 5: Commit**

```bash
git add tests/test_blitz_opener_routes.py
git commit -m "test(blitz): gate generated opener routes on an actual perfect clear"
```

---

## Notes for the executor

- If `build_setup_route` returns `None` for a large fraction of orderings, the DFS is
  probably rejecting locks that need a soft drop. `cached_legal_locks` defaults to
  `include_soft_drop=False`; try `True` before changing the pattern.
- `solve_rust_pc_boundary` spawns `pc_core` per call. 840 calls is fine. If a later
  task needs far more, add a batch subcommand to `pc_core` rather than switching to
  the Python solver.
- `_route_observation` and `_bottom_four_mask` bake in ttr's 40-row board geometry
  (rows 36-39 are the bottom four). If a test shows an off-by-four, check that first.
- **The likeliest reason stage 2 never fires** is `next_queue_bag_index`. Task 8
  writes `bag_index=0` into the completion routes' `start_observation`, but the
  executor keys its lookup on whatever `_route_observation(board)` computes at the
  residue. If `route_commit` stops at 1 per game while `route_miss_completion`
  climbs, print both values and make the generator record the observed index rather
  than a literal. `_bottom_four_mask`'s bit order matches
  `_board_from_blitz_rust_boundary` (`local_row * BOARD_COLS + col`, local row 0 =
  board row 36) — verified, so the mask is not the suspect.
- Do not enable `pc_reentry_min_coverage <= 1.0`. That path is refuted and expensive.
