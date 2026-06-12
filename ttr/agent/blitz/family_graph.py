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
