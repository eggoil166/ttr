"""(hold, bag-phase) family graph for BLITZ PC looping.

Builds the belief PC-transition graph reachable from a seed boundary and finds
its closed recurrent set. See docs/superpowers/specs/2026-06-11-blitz-family-graph-design.md.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from ttr.board import Board

from .visibility import visible_blitz_state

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
