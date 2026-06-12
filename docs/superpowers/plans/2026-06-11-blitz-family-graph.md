# BLITZ Family Graph Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the `(hold, bag-phase)` family graph from the BLITZ boundary `T,-,OSILZ,1` and compute its closed recurrent set, to decide whether a sustainable PC loop exists.

**Architecture:** Lazy BFS over concrete boundaries reachable from OSILZ. Per node, compute candidate committed-first-move edges whose belief coverage over hidden tails is exact (when the tail set is small enough) or sampled, recording the set of `(hold,phase)` landings. Project to `(hold,phase)` and run a greatest-fixpoint closed-set analysis. Reuses the validated coverage labeler and escalating height-mix solver.

**Tech Stack:** Python 3 (stdlib `dataclasses`, `json`, `random`, `collections`), `unittest` (run via `py -3 -m unittest`). Existing modules: `ttr.agent.blitz.coverage`, `ttr.agent.blitz.rust_core`, `ttr.agent.blitz.visibility`, `ttr.agent.cost`.

Reference spec: `docs/superpowers/specs/2026-06-11-blitz-family-graph-design.md`.

---

## File Structure

- Create `ttr/agent/blitz/family_graph.py` — data model (`FineNode`, `CoarseNode`, `Edge`), projection helpers (`advance_phase`, `fine_node_from_board`, `coarse_of_board`), `compute_edges`, `explore`, `closed_set`, JSON (de)serialization.
- Create `build_family_graph.py` (repo root) — driver: explore from OSILZ, write `graph.json` + human-readable report.
- Create `tests/test_family_graph.py` — unit + integration tests.

Conventions in this repo: tests are `unittest.TestCase`, run with `py -3 -m unittest tests.test_family_graph -v`. There is no `pytest`. `hold` is `str | None` (None = empty hold). Phase is `pieces_dealt % 7` as surfaced by `visible_blitz_state(...).next_queue_bag_index`.

---

## Task 1: Data model + coarse projection

**Files:**
- Create: `ttr/agent/blitz/family_graph.py`
- Test: `tests/test_family_graph.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_family_graph.py
import unittest

from ttr.agent.blitz.family_graph import FineNode, Edge


class DataModelTests(unittest.TestCase):
    def test_fine_node_projects_to_coarse_hold_phase(self):
        node = FineNode(current="T", hold=None, preview=("O", "S", "I", "L", "Z"), phase=1)
        self.assertEqual(node.coarse, (None, 1))

    def test_fine_node_with_hold(self):
        node = FineNode(current="S", hold="T", preview=("I", "L", "Z", "J", "O"), phase=4)
        self.assertEqual(node.coarse, ("T", 4))

    def test_edge_is_hashable_and_holds_landing(self):
        edge = Edge(
            source=(None, 1), opener=("O", 0, 0, True), coverage=1.0, tested=210,
            exact=True, landing=((("T", 4), 207),), fail_tails=("JSZ",),
        )
        self.assertEqual(edge.coverage, 1.0)
        self.assertEqual(edge.landing[0], (("T", 4), 207))
        # frozen dataclass -> hashable
        self.assertIsInstance(hash(edge), int)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_family_graph.DataModelTests -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ttr.agent.blitz.family_graph'`.

- [ ] **Step 3: Write minimal implementation**

```python
# ttr/agent/blitz/family_graph.py
"""(hold, bag-phase) family graph for BLITZ PC looping.

Builds the belief PC-transition graph reachable from a seed boundary and finds
its closed recurrent set. See docs/superpowers/specs/2026-06-11-blitz-family-graph-design.md.
"""
from __future__ import annotations

from dataclasses import dataclass

# A coarse loop state: (hold piece or None, bag phase 0..6).
CoarseNode = tuple[str | None, int]


@dataclass(frozen=True)
class FineNode:
    """A concrete visible boundary: everything known at a PC boundary."""

    current: str
    hold: str | None
    preview: tuple[str, ...]
    phase: int

    @property
    def coarse(self) -> CoarseNode:
        return (self.hold, self.phase)


@dataclass(frozen=True)
class Edge:
    """One committed first move out of a coarse node and where its PC lands.

    ``coverage`` is the fraction of tested hidden tails that reach a PC after the
    committed ``opener`` move (exact upper bound on belief-guarantee). ``landing``
    maps each reachable ``CoarseNode`` to how many tails landed there. ``exact``
    is True when the tail set was exhaustively enumerated, False when sampled.
    """

    source: CoarseNode
    opener: tuple[str, int, int, bool]  # (piece, final_rot, final_col, used_hold)
    coverage: float
    tested: int
    exact: bool
    landing: tuple[tuple[CoarseNode, int], ...]
    fail_tails: tuple[str, ...] = ()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_family_graph.DataModelTests -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/family_graph.py tests/test_family_graph.py
git commit -m "feat(blitz): family-graph data model (FineNode, Edge, CoarseNode)"
```

---

## Task 2: Phase-advance arithmetic

**Files:**
- Modify: `ttr/agent/blitz/family_graph.py`
- Test: `tests/test_family_graph.py`

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_family_graph.py
from ttr.agent.blitz.family_graph import advance_phase


class PhaseArithmeticTests(unittest.TestCase):
    def test_four_line_pc_advances_phase_by_three(self):
        # 4-line PC = 10 pieces, 10 % 7 = 3
        self.assertEqual(advance_phase(1, 4), (1 + 3) % 7)
        self.assertEqual(advance_phase(5, 4), (5 + 3) % 7)

    def test_six_line_pc_advances_phase_by_one(self):
        # 6-line PC = 15 pieces, 15 % 7 = 1
        self.assertEqual(advance_phase(0, 6), 1)
        self.assertEqual(advance_phase(6, 6), 0)

    def test_eight_line_pc_advances_phase_by_six(self):
        # 8-line PC = 20 pieces, 20 % 7 = 6
        self.assertEqual(advance_phase(0, 8), 6)

    def test_odd_height_rejected(self):
        with self.assertRaises(ValueError):
            advance_phase(0, 5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_family_graph.PhaseArithmeticTests -v`
Expected: FAIL with `ImportError: cannot import name 'advance_phase'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to ttr/agent/blitz/family_graph.py (after the dataclasses)

def advance_phase(phase: int, height: int) -> int:
    """Bag phase after a PC clearing ``height`` lines.

    A PC clearing L lines consumes 2.5*L pieces (4L cells / 4 per piece over a
    10-wide board), so the phase advances by (2.5*L) mod 7. L must be even.
    """
    if height % 2 != 0:
        raise ValueError(f"PC height (lines) must be even, got {height}")
    pieces = (height * 5) // 2  # 2.5 * height
    return (phase + pieces) % 7
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_family_graph.PhaseArithmeticTests -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/family_graph.py tests/test_family_graph.py
git commit -m "feat(blitz): family-graph phase-advance arithmetic"
```

---

## Task 3: Board → node projection

**Files:**
- Modify: `ttr/agent/blitz/family_graph.py`
- Test: `tests/test_family_graph.py`

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_family_graph.py
from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.blitz.family_graph import fine_node_from_board, coarse_of_board


class ProjectionTests(unittest.TestCase):
    def test_osilz_boundary_projects_to_expected_fine_node(self):
        current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
        board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
        node = fine_node_from_board(board)
        self.assertEqual(node.current, "T")
        self.assertIsNone(node.hold)
        self.assertEqual(node.preview, ("O", "S", "I", "L", "Z"))
        self.assertEqual(node.phase, 1)
        self.assertEqual(node.coarse, (None, 1))

    def test_coarse_of_board_matches_fine(self):
        current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
        board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
        self.assertEqual(coarse_of_board(board), (None, 1))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_family_graph.ProjectionTests -v`
Expected: FAIL with `ImportError: cannot import name 'fine_node_from_board'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add imports at top of ttr/agent/blitz/family_graph.py
from ttr.board import Board

from .visibility import visible_blitz_state

# add functions
def fine_node_from_board(board: Board, *, preview_pieces: int = 5) -> FineNode | None:
    """Project a board's visible boundary to a FineNode, or None if no current."""
    state = visible_blitz_state(board, preview_pieces=preview_pieces)
    if state.current is None:
        return None
    return FineNode(
        current=state.current,
        hold=state.hold,
        preview=tuple(state.preview),
        phase=state.next_queue_bag_index,
    )


def coarse_of_board(board: Board) -> CoarseNode | None:
    node = fine_node_from_board(board)
    return None if node is None else node.coarse
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_family_graph.ProjectionTests -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/family_graph.py tests/test_family_graph.py
git commit -m "feat(blitz): family-graph board->node projection"
```

---

## Task 4: Closed-set greatest fixpoint

**Files:**
- Modify: `ttr/agent/blitz/family_graph.py`
- Test: `tests/test_family_graph.py`

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_family_graph.py
from ttr.agent.blitz.family_graph import closed_set


def _edge(source, landing, coverage=1.0):
    return Edge(
        source=source, opener=("O", 0, 0, True), coverage=coverage, tested=1,
        exact=True, landing=tuple((b, 1) for b in landing), fail_tails=(),
    )


class ClosedSetTests(unittest.TestCase):
    def test_two_cycle_survives(self):
        a, b = ("T", 1), ("I", 4)
        edges = {a: [_edge(a, [b])], b: [_edge(b, [a])]}
        self.assertEqual(closed_set(edges, theta=1.0), {a, b})

    def test_node_landing_outside_set_is_dropped(self):
        a, b, dead = ("T", 1), ("I", 4), ("S", 2)
        # dead has no outgoing edges -> dropped; b only lands in dead -> dropped;
        # a lands in b -> dropped. Nothing survives.
        edges = {a: [_edge(a, [b])], b: [_edge(b, [dead])]}
        self.assertEqual(closed_set(edges, theta=1.0), set())

    def test_feeder_into_cycle_survives(self):
        a, b, c = ("T", 1), ("I", 4), ("O", 0)
        # a<->b cycle; c feeds into a. All can sustain infinite play.
        edges = {a: [_edge(a, [b])], b: [_edge(b, [a])], c: [_edge(c, [a])]}
        self.assertEqual(closed_set(edges, theta=1.0), {a, b, c})

    def test_threshold_excludes_low_coverage_edges(self):
        a, b = ("T", 1), ("I", 4)
        edges = {a: [_edge(a, [b], coverage=0.9)], b: [_edge(b, [a], coverage=1.0)]}
        # at theta=0.95 a's only edge is too weak -> a dropped -> b dropped.
        self.assertEqual(closed_set(edges, theta=0.95), set())
        # at theta=0.85 both qualify.
        self.assertEqual(closed_set(edges, theta=0.85), {a, b})
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_family_graph.ClosedSetTests -v`
Expected: FAIL with `ImportError: cannot import name 'closed_set'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to ttr/agent/blitz/family_graph.py

def _has_staying_strategy(
    node_edges: list[Edge], survivors: set[CoarseNode], theta: float
) -> bool:
    for edge in node_edges:
        if edge.coverage + 1e-9 < theta:
            continue
        if all(target in survivors for target, _count in edge.landing):
            return True
    return False


def closed_set(
    edges: dict[CoarseNode, list[Edge]], *, theta: float
) -> set[CoarseNode]:
    """Greatest fixpoint: the maximal set of nodes from which infinite in-set PC
    play is possible. A node stays iff it has at least one edge with
    coverage >= theta whose every landing target is also in the set.
    """
    survivors = set(edges.keys())
    changed = True
    while changed:
        changed = False
        for node in list(survivors):
            if not _has_staying_strategy(edges.get(node, []), survivors, theta):
                survivors.discard(node)
                changed = True
    return survivors
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_family_graph.ClosedSetTests -v`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/family_graph.py tests/test_family_graph.py
git commit -m "feat(blitz): family-graph closed-set greatest fixpoint"
```

---

## Task 5: JSON serialization round-trip

**Files:**
- Modify: `ttr/agent/blitz/family_graph.py`
- Test: `tests/test_family_graph.py`

- [ ] **Step 1: Write the failing test**

```python
# add to tests/test_family_graph.py
from ttr.agent.blitz.family_graph import graph_to_json, graph_from_json


class SerializationTests(unittest.TestCase):
    def test_round_trip_preserves_edges(self):
        a, b = (None, 1), ("T", 4)
        edges = {
            a: [Edge(source=a, opener=("O", 0, 0, True), coverage=0.98, tested=210,
                     exact=True, landing=((b, 207),), fail_tails=("JSZ", "JZS"))],
            b: [Edge(source=b, opener=("T", 0, 6, False), coverage=1.0, tested=60,
                     exact=False, landing=((a, 40), (b, 20)), fail_tails=())],
        }
        restored = graph_from_json(graph_to_json(edges))
        self.assertEqual(restored, edges)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_family_graph.SerializationTests -v`
Expected: FAIL with `ImportError: cannot import name 'graph_to_json'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add import at top of ttr/agent/blitz/family_graph.py
import json

# add functions
def graph_to_json(edges: dict[CoarseNode, list[Edge]]) -> str:
    rows = []
    for node in edges:
        for edge in edges[node]:
            rows.append(
                {
                    "source": [edge.source[0], edge.source[1]],
                    "opener": list(edge.opener),
                    "coverage": edge.coverage,
                    "tested": edge.tested,
                    "exact": edge.exact,
                    "landing": [[b[0], b[1], c] for b, c in edge.landing],
                    "fail_tails": list(edge.fail_tails),
                }
            )
    return json.dumps({"edges": rows}, indent=2)


def graph_from_json(text: str) -> dict[CoarseNode, list[Edge]]:
    obj = json.loads(text)
    edges: dict[CoarseNode, list[Edge]] = {}
    for row in obj["edges"]:
        source: CoarseNode = (row["source"][0], int(row["source"][1]))
        edge = Edge(
            source=source,
            opener=(row["opener"][0], int(row["opener"][1]), int(row["opener"][2]), bool(row["opener"][3])),
            coverage=float(row["coverage"]),
            tested=int(row["tested"]),
            exact=bool(row["exact"]),
            landing=tuple(((l[0], int(l[1])), int(l[2])) for l in row["landing"]),
            fail_tails=tuple(row["fail_tails"]),
        )
        edges.setdefault(source, []).append(edge)
    return edges
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_family_graph.SerializationTests -v`
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/family_graph.py tests/test_family_graph.py
git commit -m "feat(blitz): family-graph json serialization"
```

---

## Task 6: compute_edges (per-node belief transitions)

**Files:**
- Modify: `ttr/agent/blitz/family_graph.py`
- Test: `tests/test_family_graph.py`

This reuses `coverage.enumerate_openers`, `coverage.boundary_tails`, `coverage.opener_post_state`, the escalating solver, and the projection helpers. Tails are enumerated exhaustively when `len(tails) <= max_exact_tails`, otherwise sampled to that many (recorded via `exact`).

- [ ] **Step 1: Write the failing test (integration smoke, small budget)**

```python
# add to tests/test_family_graph.py
from ttr.agent.blitz.family_graph import compute_edges, EdgeBudget


class ComputeEdgesTests(unittest.TestCase):
    def test_osilz_seed_yields_well_formed_edges(self):
        current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
        board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
        node = fine_node_from_board(board)
        budget = EdgeBudget(top_k=1, unseen_length=4, max_exact_tails=210,
                            max_states=20_000, branch_limit=8, candidate_limit=20)
        edges = compute_edges(node, budget=budget)
        self.assertGreaterEqual(len(edges), 1)
        edge = edges[0]
        self.assertEqual(edge.source, (None, 1))
        self.assertEqual(edge.tested, 210)
        self.assertTrue(edge.exact)
        self.assertGreater(edge.coverage, 0.0)
        self.assertLessEqual(edge.coverage, 1.0)
        # landing counts sum to the covered tails
        covered = round(edge.coverage * edge.tested)
        self.assertEqual(sum(c for _b, c in edge.landing), covered)
        # every landing target is a valid coarse node
        for (h, p), _c in edge.landing:
            self.assertIn(p, range(7))
```

Note: this test runs the real solver and may take a few minutes. It is an integration smoke test (asserts shape, not exact numbers).

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_family_graph.ComputeEdgesTests -v`
Expected: FAIL with `ImportError: cannot import name 'compute_edges'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add imports at top of ttr/agent/blitz/family_graph.py
import random
from collections import Counter

from ..cost import DEFAULT_HANDLING, clone_board, replay_inputs
from .coverage import boundary_tails, enumerate_openers, opener_post_state, screen_opener, SCREEN_BUDGET
from .rust_core import solve_rust_pc_chain_escalating, _bottom_region_mask


@dataclass(frozen=True)
class EdgeBudget:
    top_k: int = 3
    unseen_length: int = 4
    max_exact_tails: int = 400
    # escalating-solver budget (one PC deep):
    max_states: int = 40_000
    branch_limit: int = 12
    candidate_limit: int = 64
    base_max_lines: int = 4
    base_max_locks: int = 10
    escalate_max_lines: int = 6
    escalate_max_locks: int = 15
    rng_seed: int = 1234


def _board_from_fine(node: FineNode) -> Board:
    queue = [node.current, *node.preview]
    board = Board(queue)
    board.hold = node.hold
    board.pieces_dealt = node.phase
    return board


def _one_pc_landing(board: Board, opener, tail: str, budget: EdgeBudget) -> CoarseNode | None:
    """Commit the opener on (board+tail), complete one PC with height escalation,
    and return the landing coarse node, or None if no PC completes."""
    full = clone_board(board)
    full._queue = list(board._queue) + list(tail)
    post = replay_inputs(full, opener.inputs, handling=DEFAULT_HANDLING)
    root_mask = _bottom_region_mask(post, budget.base_max_lines)
    if root_mask is None:
        return None
    result = solve_rust_pc_chain_escalating(
        post,
        max_pcs=1,
        max_total_locks=(budget.escalate_max_locks + 5),
        preview_pieces=16,
        base_max_lines=budget.base_max_lines,
        base_max_locks=budget.base_max_locks,
        escalate_max_lines=budget.escalate_max_lines,
        escalate_max_locks=budget.escalate_max_locks,
        candidate_limit=budget.candidate_limit,
        branch_limit=budget.branch_limit,
        max_states=budget.max_states,
        signatures="any",
        root_initial_mask=root_mask,
    )
    if result.all_clears < 1:
        return None
    return coarse_of_board(result.final_board)


def compute_edges(node: FineNode, *, budget: EdgeBudget = EdgeBudget()) -> list[Edge]:
    """Top-k committed-first-move edges out of a fine node, with belief coverage
    and landing sets measured over the node's consistent hidden tails."""
    board = _board_from_fine(node)
    all_tails = boundary_tails(board, unseen_length=budget.unseen_length)
    if not all_tails:
        return []
    exact = len(all_tails) <= budget.max_exact_tails
    if exact:
        tails = list(all_tails)
    else:
        rng = random.Random(budget.rng_seed)
        tails = rng.sample(list(all_tails), budget.max_exact_tails)

    openers = enumerate_openers(board, region_lines=budget.base_max_lines)
    # Cheap screen on a tail sample to pick the top-k openers worth full measurement.
    sample = tails[: min(len(tails), 40)]
    screened = sorted(
        openers,
        key=lambda op: -screen_opener(
            board, op, sample, region_lines=budget.base_max_lines, budget=SCREEN_BUDGET
        ),
    )
    chosen = screened[: budget.top_k]

    edges: list[Edge] = []
    for opener in chosen:
        landing: Counter[CoarseNode] = Counter()
        fails: list[str] = []
        for tail in tails:
            target = _one_pc_landing(board, opener, tail, budget)
            if target is None:
                fails.append(tail)
            else:
                landing[target] += 1
        tested = len(tails)
        covered = tested - len(fails)
        edges.append(
            Edge(
                source=node.coarse,
                opener=opener.key,
                coverage=covered / tested if tested else 0.0,
                tested=tested,
                exact=exact,
                landing=tuple(sorted(landing.items())),
                fail_tails=tuple(sorted(fails)),
            )
        )
    edges.sort(key=lambda e: -e.coverage)
    return edges
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_family_graph.ComputeEdgesTests -v`
Expected: PASS (1 test; may take a few minutes).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/family_graph.py tests/test_family_graph.py
git commit -m "feat(blitz): family-graph per-node edge computation"
```

---

## Task 7: explore (lazy BFS from a seed)

**Files:**
- Modify: `ttr/agent/blitz/family_graph.py`
- Test: `tests/test_family_graph.py`

- [ ] **Step 1: Write the failing test (integration smoke, tiny caps)**

```python
# add to tests/test_family_graph.py
from ttr.agent.blitz.family_graph import explore, ExploreCaps


class ExploreTests(unittest.TestCase):
    def test_explore_osilz_returns_finite_graph(self):
        current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
        board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
        seed = fine_node_from_board(board)
        budget = EdgeBudget(top_k=1, unseen_length=4, max_exact_tails=60,
                            max_states=12_000, branch_limit=6, candidate_limit=16)
        caps = ExploreCaps(max_fine_nodes=3, max_rounds=2)
        edges = explore(seed, budget=budget, caps=caps)
        self.assertIn((None, 1), edges)  # seed coarse node present
        self.assertGreaterEqual(len(edges), 1)
        # every edge's source is a key in the graph
        for node, elist in edges.items():
            for e in elist:
                self.assertEqual(e.source, node)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3 -m unittest tests.test_family_graph.ExploreTests -v`
Expected: FAIL with `ImportError: cannot import name 'explore'`.

- [ ] **Step 3: Write minimal implementation**

```python
# add to ttr/agent/blitz/family_graph.py

@dataclass(frozen=True)
class ExploreCaps:
    max_fine_nodes: int = 40
    max_rounds: int = 6  # stop after this many BFS rounds even if frontier remains


def _fine_from_coarse_landing(board_after_pc_queue, target: CoarseNode) -> FineNode:
    # Landing coarse nodes carry (hold, phase) only; we re-seed exploration with a
    # representative concrete boundary by sampling consistent previews is overkill
    # for the first build. Instead we expand using the actual post-PC boards
    # captured during edge computation (see explore()).
    raise NotImplementedError  # not used; see explore()


def explore(
    seed: FineNode, *, budget: EdgeBudget = EdgeBudget(), caps: ExploreCaps = ExploreCaps()
) -> dict[CoarseNode, list[Edge]]:
    """Lazy BFS from ``seed`` over concrete boundaries, returning the coarse
    (hold,phase) edge map. To keep landing nodes concrete, edges are computed on
    fine nodes and we re-derive representative fine nodes for newly reached coarse
    nodes by replaying one covered tail. Terminates on either cap."""
    edges: dict[CoarseNode, list[Edge]] = {}
    seen_coarse: set[CoarseNode] = set()
    # frontier holds concrete fine nodes to expand.
    frontier: list[FineNode] = [seed]
    explored_fine = 0
    rounds = 0
    while frontier and explored_fine < caps.max_fine_nodes and rounds < caps.max_rounds:
        rounds += 1
        next_frontier: list[FineNode] = []
        for fine in frontier:
            if fine.coarse in seen_coarse:
                continue
            if explored_fine >= caps.max_fine_nodes:
                break
            node_edges = compute_edges(fine, budget=budget)
            explored_fine += 1
            seen_coarse.add(fine.coarse)
            if node_edges:
                edges[fine.coarse] = node_edges
            # enqueue representative fine nodes for newly reached coarse landings
            for fine_landing in _representative_landings(fine, node_edges, budget):
                if fine_landing.coarse not in seen_coarse:
                    next_frontier.append(fine_landing)
        frontier = next_frontier
    return edges


def _representative_landings(
    fine: FineNode, node_edges: list[Edge], budget: EdgeBudget
) -> list[FineNode]:
    """Re-derive one concrete post-PC boundary per distinct landing coarse node by
    replaying the first covered tail that reaches it. Reuses the same opener as the
    edge."""
    board = _board_from_fine(fine)
    results: dict[CoarseNode, FineNode] = {}
    all_tails = boundary_tails(board, unseen_length=budget.unseen_length)
    for edge in node_edges:
        # find the opener object matching the edge's recorded key
        opener = next(
            (op for op in enumerate_openers(board, region_lines=budget.base_max_lines)
             if op.key == edge.opener),
            None,
        )
        if opener is None:
            continue
        for tail in all_tails:
            target = _one_pc_landing(board, opener, tail, budget)
            if target is None or target in results:
                continue
            full = clone_board(board)
            full._queue = list(board._queue) + list(tail)
            post = replay_inputs(full, opener.inputs, handling=DEFAULT_HANDLING)
            result = solve_rust_pc_chain_escalating(
                post, max_pcs=1, max_total_locks=(budget.escalate_max_locks + 5),
                preview_pieces=16, base_max_lines=budget.base_max_lines,
                base_max_locks=budget.base_max_locks,
                escalate_max_lines=budget.escalate_max_lines,
                escalate_max_locks=budget.escalate_max_locks,
                candidate_limit=budget.candidate_limit, branch_limit=budget.branch_limit,
                max_states=budget.max_states, signatures="any",
                root_initial_mask=_bottom_region_mask(post, budget.base_max_lines),
            )
            landing_fine = fine_node_from_board(result.final_board)
            if landing_fine is not None:
                results[target] = landing_fine
    return list(results.values())
```

Remove the unused `_fine_from_coarse_landing` stub before committing (it exists only to document why we expand via concrete boards):

```python
# delete the _fine_from_coarse_landing function entirely
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3 -m unittest tests.test_family_graph.ExploreTests -v`
Expected: PASS (1 test; may take several minutes).

- [ ] **Step 5: Commit**

```bash
git add ttr/agent/blitz/family_graph.py tests/test_family_graph.py
git commit -m "feat(blitz): family-graph lazy BFS exploration"
```

---

## Task 8: Driver script

**Files:**
- Create: `build_family_graph.py`

- [ ] **Step 1: Write the driver**

```python
# build_family_graph.py
"""Build the (hold,phase) family graph from a BLITZ boundary and report the loop.

Usage: py -3 build_family_graph.py [boundary] [theta]
Writes graph.json and prints the closed recurrent set.
"""
from __future__ import annotations

import sys
import time

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.blitz.family_graph import (
    EdgeBudget, ExploreCaps, closed_set, explore, fine_node_from_board, graph_to_json,
)


def main(argv: list[str]) -> int:
    boundary = argv[0] if argv else "T,-,OSILZ,1"
    theta = float(argv[1]) if len(argv) > 1 else 1.0

    current, hold, preview, bag_index = _parse_blitz_rust_boundary(boundary)
    board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
    seed = fine_node_from_board(board)

    budget = EdgeBudget(top_k=3, unseen_length=4, max_exact_tails=210,
                        max_states=40_000, branch_limit=12, candidate_limit=64)
    caps = ExploreCaps(max_fine_nodes=40, max_rounds=6)

    t0 = time.perf_counter()
    edges = explore(seed, budget=budget, caps=caps)
    with open("graph.json", "w", encoding="utf-8") as fh:
        fh.write(graph_to_json(edges))

    print(f"\nboundary={boundary} theta={theta} explored_coarse_nodes={len(edges)} "
          f"sec={time.perf_counter()-t0:.0f}")
    print("nodes and best-edge coverage:")
    for node in sorted(edges, key=lambda n: (str(n[0]), n[1])):
        best = max(edges[node], key=lambda e: e.coverage)
        landings = ", ".join(f"{b}:{c}" for b, c in best.landing)
        print(f"  {node}: best_cov={best.coverage:.3f} exact={best.exact} -> {landings}")

    loop = closed_set(edges, theta=theta)
    print(f"\nclosed recurrent set @ theta={theta}: {sorted(loop, key=lambda n: (str(n[0]), n[1]))}")
    if loop:
        print(f"LOOP EXISTS: {len(loop)} nodes sustain infinite PC play at coverage >= {theta}")
    else:
        print("NO closed loop at this theta; try a lower theta or widen the horizon (height 8).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
```

- [ ] **Step 2: Smoke-run the driver with tiny caps**

Run: `py -3 -c "import build_family_graph as b; b.main(['T,-,OSILZ,1','0.9'])"` after temporarily lowering caps, OR run directly and interrupt once it prints the seed node. Expected: writes `graph.json`, prints node coverages and a closed-set verdict without error.

- [ ] **Step 3: Commit**

```bash
git add build_family_graph.py
git commit -m "feat(blitz): family-graph driver script"
```

---

## Self-Review (completed by author)

**Spec coverage:** data model (Task 1) ✓, projection/phase (Tasks 2–3) ✓, edge computation with exact/sampled tails + landing sets (Task 6) ✓, lazy exploration with caps (Task 7) ✓, closed-set fixpoint (Task 4) ✓, serialization + outputs (Tasks 5, 8) ✓, testing (each task) ✓. Out-of-scope items (belief hardening, ∀preview strictness, height 8) are intentionally deferred per spec.

**Type consistency:** `CoarseNode = (hold, phase)` used uniformly; `Edge.opener` is the 4-tuple `Opener.key` from `coverage.py`; `Edge.landing` is `tuple[(CoarseNode, count)]` in model, serialization, and fixpoint; `compute_edges`/`explore` both return `dict[CoarseNode, list[Edge]]`; `EdgeBudget`/`ExploreCaps` fields referenced consistently.

**Known limitations (intentional, not placeholders):** edges are an exact upper bound on belief-guarantee (mapping, not proof); 6-line edges over long tails are sampled (`exact=False`); height-8 and belief hardening are follow-up plans.
