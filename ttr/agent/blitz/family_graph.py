"""(hold, bag-phase) family graph for BLITZ PC looping.

Builds the belief PC-transition graph reachable from a seed boundary and finds
its closed recurrent set. See docs/superpowers/specs/2026-06-11-blitz-family-graph-design.md.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass

from ttr.board import Board

from ..cost import DEFAULT_HANDLING, clone_board, replay_inputs
from .coverage import enumerate_openers, screen_opener, SCREEN_BUDGET
from .rust_core import solve_rust_pc_chain_escalating, _bottom_region_mask
from .visibility import (
    possible_unseen_sequence_count,
    sampled_possible_unseen_sequences,
    visible_blitz_state,
)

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


def advance_phase(phase: int, height: int) -> int:
    """Bag phase after a PC clearing ``height`` lines.

    A PC clearing L lines consumes 2.5*L pieces (4L cells / 4 per piece over a
    10-wide board), so the phase advances by (2.5*L) mod 7. L must be even.
    """
    if height % 2 != 0:
        raise ValueError(f"PC height (lines) must be even, got {height}")
    pieces = (height * 5) // 2  # 2.5 * height
    return (phase + pieces) % 7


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


@dataclass(frozen=True)
class EdgeBudget:
    top_k: int = 3
    # Tails must be long enough to leave pieces AFTER the PC: a PC that consumes
    # every available piece strands its final held piece (no current to swap it
    # out), so the concrete replay fails even though the abstract solver plan is
    # valid. Length 12 leaves a full landing preview after a 4-line PC. The tail
    # space is astronomically large at this length, so we always sample it.
    unseen_length: int = 12
    tail_samples: int = 80
    max_states: int = 40_000
    branch_limit: int = 12
    candidate_limit: int = 64
    base_max_lines: int = 4
    base_max_locks: int = 10
    escalate_max_lines: int = 6
    escalate_max_locks: int = 15
    screen_sample: int = 12


def _board_from_fine(node: FineNode) -> Board:
    queue = [node.current, *node.preview]
    board = Board(queue)
    board.hold = node.hold
    board.pieces_dealt = node.phase
    return board


def _one_pc_landing_board(board: Board, opener, tail: str, budget: EdgeBudget):
    """Commit the opener on (board+tail), complete one PC with height escalation,
    and return the post-PC Board, or None if no PC completes."""
    full = clone_board(board)
    full._queue = list(board._queue) + list(tail)
    post = replay_inputs(full, opener.inputs, handling=DEFAULT_HANDLING)
    root_mask = _bottom_region_mask(post, budget.base_max_lines)
    if root_mask is None:
        return None
    result = solve_rust_pc_chain_escalating(
        post, max_pcs=1, max_total_locks=(budget.escalate_max_locks + 5),
        preview_pieces=16, base_max_lines=budget.base_max_lines,
        base_max_locks=budget.base_max_locks, escalate_max_lines=budget.escalate_max_lines,
        escalate_max_locks=budget.escalate_max_locks, candidate_limit=budget.candidate_limit,
        branch_limit=budget.branch_limit, max_states=budget.max_states, signatures="any",
        root_initial_mask=root_mask,
    )
    if result.all_clears < 1:
        return None
    return result.final_board


def _one_pc_landing(board: Board, opener, tail: str, budget: EdgeBudget) -> CoarseNode | None:
    landed = _one_pc_landing_board(board, opener, tail, budget)
    return None if landed is None else coarse_of_board(landed)


def _compute_edges_with_boards(
    node: FineNode, *, budget: EdgeBudget = EdgeBudget()
) -> tuple[list[Edge], dict[CoarseNode, FineNode]]:
    """Like compute_edges, but also returns one representative landing FineNode per
    distinct landing coarse node (captured during the same solves, no re-solve)."""
    board = _board_from_fine(node)
    state = visible_blitz_state(board, preview_pieces=5)
    total = possible_unseen_sequence_count(state, budget.unseen_length)
    if total <= 0:
        return [], {}
    exact = total <= budget.tail_samples
    sampled = sampled_possible_unseen_sequences(state, budget.unseen_length, budget.tail_samples)
    tails = ["".join(t) for t in sampled]
    if not tails:
        return [], {}

    openers = enumerate_openers(board, region_lines=budget.base_max_lines)
    sample = tails[: min(len(tails), budget.screen_sample)]
    screened = sorted(
        openers,
        key=lambda op: -screen_opener(
            board, op, sample, region_lines=budget.base_max_lines, budget=SCREEN_BUDGET
        ),
    )
    chosen = screened[: budget.top_k]

    edges: list[Edge] = []
    reps: dict[CoarseNode, FineNode] = {}
    for opener in chosen:
        landing: Counter[CoarseNode] = Counter()
        fails: list[str] = []
        for tail in tails:
            landed = _one_pc_landing_board(board, opener, tail, budget)
            if landed is None:
                fails.append(tail)
                continue
            target = coarse_of_board(landed)
            if target is None:
                fails.append(tail)
                continue
            landing[target] += 1
            if target not in reps:
                rep = fine_node_from_board(landed)
                if rep is not None:
                    reps[target] = rep
        tested = len(tails)
        covered = sum(landing.values())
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
    return edges, reps


def compute_edges(node: FineNode, *, budget: EdgeBudget = EdgeBudget()) -> list[Edge]:
    """Top-k committed-first-move edges out of a fine node, with belief coverage
    and landing sets measured over the node's consistent hidden tails."""
    edges, _reps = _compute_edges_with_boards(node, budget=budget)
    return edges


@dataclass(frozen=True)
class ExploreCaps:
    max_fine_nodes: int = 40
    max_rounds: int = 6  # stop after this many BFS rounds even if frontier remains


def explore(
    seed: FineNode, *, budget: EdgeBudget = EdgeBudget(), caps: ExploreCaps = ExploreCaps()
) -> dict[CoarseNode, list[Edge]]:
    """Lazy BFS from ``seed`` over concrete boundaries, returning the coarse
    (hold,phase) edge map. Each newly reached coarse node is expanded once, using
    a representative post-PC boundary captured during edge computation. Terminates
    on either cap (max distinct fine nodes expanded, or max BFS rounds)."""
    edges: dict[CoarseNode, list[Edge]] = {}
    seen_coarse: set[CoarseNode] = set()
    frontier: list[FineNode] = [seed]
    explored = 0
    rounds = 0
    while frontier and explored < caps.max_fine_nodes and rounds < caps.max_rounds:
        rounds += 1
        next_frontier: list[FineNode] = []
        for fine in frontier:
            if fine.coarse in seen_coarse:
                continue
            if explored >= caps.max_fine_nodes:
                break
            node_edges, reps = _compute_edges_with_boards(fine, budget=budget)
            explored += 1
            seen_coarse.add(fine.coarse)
            if node_edges:
                edges[fine.coarse] = node_edges
            for target, rep_fine in reps.items():
                if target not in seen_coarse:
                    next_frontier.append(rep_fine)
        frontier = next_frontier
    return edges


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
