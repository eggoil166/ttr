from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from ttr.board import BOARD_COLS, BOARD_ROWS, CELLS, Board, SpinKind
from ttr.replay import Replay

from ..blitz_score import BlitzScoreState, score_lock_metadata
from ..cost import DEFAULT_HANDLING, HandlingProfile
from ..input_planner import LegalLock, cached_legal_locks
from .visibility import visible_blitz_state, visible_player_board


Cells = frozenset[tuple[int, int]]
Pattern = dict[str, Cells]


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


@dataclass(frozen=True)
class PcRouteObservation:
    current: str | None
    hold: str | None
    preview: tuple[str, ...]
    next_queue_bag_index: int


@dataclass(frozen=True)
class PcRoute:
    name: str
    targets: tuple[PcTarget, ...]
    start_observation: PcRouteObservation | None = None
    # The board this route was built for, as ``route_board_mask`` reads it.
    #
    # ``start_observation`` alone cannot identify a board: it comes from
    # ``_route_observation``, which reads the queue and never the grid, so two
    # residues that differ only in their cells -- the two PCO mirrors, most
    # obviously -- share a key and every lookup returns both. Until this field
    # existed the only thing separating them was replaying each candidate to an
    # empty board at commit time, which is both O(candidates) boards per lookup
    # and, being a proxy, wrong for any route that is not supposed to empty the
    # board by itself.
    #
    # Optional, and None means "matches any board", which is exactly how every
    # route behaved before the field existed. A library that has not been
    # backfilled therefore selects exactly as it used to.
    start_mask: int | None = None
    # How many preview slots the route actually depends on, or None for "all
    # five", which is what every route meant before the field existed.
    #
    # ``transition_key`` keys on the whole five-deep preview because that is
    # what the board shows. A route that consumes fewer pieces than that is
    # then keyed to one arbitrary completion of the slots it never reads, and
    # covering the rest means emitting a copy per completion: a three-placement
    # bridge at bag phase 5 reads two preview slots and would need 210 copies,
    # turning 1470 distinct bridges into 308,700 entries.
    #
    # Declaring the depth indexes the route under the prefix instead. The claim
    # is the generator's to make and to prove -- a route that reads more slots
    # than it declares will replay wrongly on a board that shares its prefix --
    # so generators validate it by replaying against several completions of the
    # unread slots before emitting.
    preview_depth: int | None = None


@dataclass(frozen=True)
class PcRoutePhase:
    """PC-cycle family identified by consumption, scoring, and bag phase."""

    lock_count: int
    lines_cleared: int
    start_bag_index: int
    t_spin_line_clears: tuple[int, ...]

    @property
    def structural_key(self) -> tuple[int, int, int]:
        return (self.lock_count, self.lines_cleared, self.start_bag_index)


@dataclass(frozen=True)
class PcTransitionKey:
    current_hold: tuple[str | None, str | None]
    preview: tuple[str, ...]
    next_queue_bag_index: int


@dataclass(frozen=True)
class PcBoundaryFamilyKey:
    current_hold: tuple[str | None, str | None]
    next_queue_bag_index: int


@dataclass(frozen=True)
class PcBoundaryPhaseClassification:
    exact_routes: int
    family_routes: int
    phase_routes: int
    phase_counts: tuple[tuple[PcRoutePhase, int], ...]

    @property
    def reenters_loop(self) -> bool:
        return self.exact_routes > 0 or self.family_routes > 0 or self.phase_routes > 0


@dataclass(frozen=True)
class PcFamilyPrefixCandidate:
    lock: LegalLock
    locks: tuple[LegalLock, ...]
    matched_prefix_locks: int
    supporting_routes: tuple[PcRoute, ...]
    phase_counts: tuple[tuple[PcRoutePhase, int], ...]

    @property
    def support_count(self) -> int:
        return len(self.supporting_routes)


class PcTransitionLibrary:
    """Route candidates indexed by information visible at an empty boundary."""

    def __init__(self, routes: tuple[PcRoute, ...]) -> None:
        indexed: dict[PcTransitionKey, list[PcRoute]] = {}
        prefix_indexed: dict[tuple, list[PcRoute]] = {}
        prefix_depths: set[int] = set()
        family_indexed: dict[PcBoundaryFamilyKey, list[PcRoute]] = {}
        phase_indexed: dict[int, list[PcRoute]] = {}
        unkeyed: list[PcRoute] = []
        for route in routes:
            if route.start_observation is None:
                unkeyed.append(route)
                continue
            if route.preview_depth is not None:
                prefix_depths.add(route.preview_depth)
                # Indexed under the prefix INSTEAD of the exact key, not as
                # well as: its own full preview is one arbitrary completion of
                # the slots it never reads, so an exact entry would match one
                # board in 210 and mean nothing.
                prefix_indexed.setdefault(
                    _preview_prefix_key(
                        route.start_observation, route.preview_depth
                    ),
                    [],
                ).append(route)
            else:
                indexed.setdefault(
                    transition_key(route.start_observation),
                    [],
                ).append(route)
            family_indexed.setdefault(
                boundary_family_key(route.start_observation),
                [],
            ).append(route)
            phase_indexed.setdefault(
                route.start_observation.next_queue_bag_index,
                [],
            ).append(route)
        self.routes = routes
        self._prefix_indexed = {
            key: tuple(candidate_routes)
            for key, candidate_routes in prefix_indexed.items()
        }
        # The depths actually present, so a lookup costs one dict probe per
        # depth in use rather than one per possible depth. Collected from what
        # the routes declared, not from the length of the key tuples: an
        # observation with a short preview would otherwise register a depth no
        # route asked for.
        self._prefix_depths = tuple(sorted(prefix_depths))
        self._indexed = {
            key: tuple(candidate_routes)
            for key, candidate_routes in indexed.items()
        }
        self._family_indexed = {
            key: tuple(candidate_routes)
            for key, candidate_routes in family_indexed.items()
        }
        self._phase_indexed = {
            key: tuple(candidate_routes)
            for key, candidate_routes in phase_indexed.items()
        }
        self._unkeyed = tuple(unkeyed)

    def routes_for_observation(
        self,
        observation: PcRouteObservation,
    ) -> tuple[PcRoute, ...]:
        """Exact-key matches first, then prefix matches, then the unkeyed.

        The order is the commit order -- ``_commit_library_route`` takes the
        first candidate that runs -- so a route that named the whole preview
        outranks one that named a prefix of it, and both outrank a route that
        named no board at all. That keeps a library with no prefix routes
        selecting byte for byte as it did before this index existed.
        """
        matches = self._indexed.get(transition_key(observation), ())
        if self._prefix_indexed:
            current_hold = _normalized_current_hold(observation)
            for depth in self._prefix_depths:
                matches += self._prefix_indexed.get(
                    (
                        current_hold,
                        observation.preview[:depth],
                        observation.next_queue_bag_index,
                    ),
                    (),
                )
        return matches + self._unkeyed

    def routes_for_board(self, board: Board) -> tuple[PcRoute, ...]:
        """Candidates for ``board``: keyed by the queue, then filtered by cells.

        The queue key alone is ambiguous by construction --
        ``_route_observation`` never reads the grid -- so this narrows the
        result to routes whose ``start_mask`` is the board's own. A route with
        no mask is kept, because None means "any board" and that is how every
        route behaved before the field existed; a library that has not been
        backfilled therefore selects here exactly as ``routes_for_observation``
        does.

        This is what lets a caller stop replaying every candidate to an empty
        board to find out which one it is for. It is also strictly stronger
        than that replay: replaying identifies "a route that happens to clear
        this board", while the mask identifies "the route built for this
        board", and only the second is meaningful for a route that is not
        supposed to clear anything on its own.
        """
        candidates = self.routes_for_observation(_route_observation(board))
        mask = route_board_mask(board)
        return tuple(
            route for route in candidates
            if route.start_mask is None or route.start_mask == mask
        )

    def family_routes_for_observation(
        self,
        observation: PcRouteObservation,
    ) -> tuple[PcRoute, ...]:
        """Return related examples only; these are not valid route matches."""
        return self._family_indexed.get(boundary_family_key(observation), ())

    def phase_routes_for_observation(
        self,
        observation: PcRouteObservation,
    ) -> tuple[PcRoute, ...]:
        """Return same-bag-phase examples only; these are diagnostic data."""
        return self._phase_indexed.get(observation.next_queue_bag_index, ())

    def classify_boundary_observation(
        self,
        observation: PcRouteObservation,
    ) -> PcBoundaryPhaseClassification:
        exact = self.routes_for_observation(observation)
        family = self.family_routes_for_observation(observation)
        phase = self.phase_routes_for_observation(observation)
        phase_counts = tuple(Counter(pc_route_phase(route) for route in phase).items())
        return PcBoundaryPhaseClassification(
            exact_routes=len(exact),
            family_routes=len(family),
            phase_routes=len(phase),
            phase_counts=phase_counts,
        )


def _spin_kind_to_data(spin_kind: SpinKind | None) -> str | None:
    return None if spin_kind is None else spin_kind.value


def _spin_kind_from_data(value: object) -> SpinKind | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("spin kind must be a string or null")
    return SpinKind(value)


def pc_route_observation_to_data(
    observation: PcRouteObservation | None,
) -> dict[str, Any] | None:
    if observation is None:
        return None
    return {
        "current": observation.current,
        "hold": observation.hold,
        "preview": "".join(observation.preview),
        "next_queue_bag_index": observation.next_queue_bag_index,
    }


def pc_route_observation_from_data(data: object) -> PcRouteObservation | None:
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ValueError("route observation must be an object or null")
    preview = data.get("preview", "")
    if not isinstance(preview, str):
        raise ValueError("route observation preview must be a string")
    return PcRouteObservation(
        current=data.get("current") if data.get("current") is not None else None,
        hold=data.get("hold") if data.get("hold") is not None else None,
        preview=tuple(preview),
        next_queue_bag_index=int(data["next_queue_bag_index"]),
    )


def pc_target_to_data(target: PcTarget) -> dict[str, Any]:
    """``target`` as JSON, with its optional fields omitted when they are None.

    ``expected_hard_drop_cells``, ``expected_soft_drop_cells`` and
    ``expected_score_delta`` are None on every route any generator in this
    repository has ever produced -- 148,776 of 148,776 targets on the committed
    libraries -- and writing them out cost about a third of a 56 MB artefact to
    say nothing three times per target.

    Omission is load-compatible in both directions, and not by luck:
    ``pc_target_from_data`` reads all four optional fields through ``data.get``
    and defaults them to None, so a slimmed file loads in a reader that
    predates this change and a fat file still loads here. Only fields that ARE
    None are dropped, so a target that ever carries one still round-trips.
    """
    data: dict[str, Any] = {
        "piece": target.piece,
        "rot": target.rot,
        "row": target.row,
        "col": target.col,
        "cleared": target.cleared,
        "used_hold": target.used_hold,
    }
    optional = (
        ("expected_spin_kind", _spin_kind_to_data(target.expected_spin_kind)),
        ("expected_hard_drop_cells", target.expected_hard_drop_cells),
        ("expected_soft_drop_cells", target.expected_soft_drop_cells),
        ("expected_score_delta", target.expected_score_delta),
    )
    data.update({key: value for key, value in optional if value is not None})
    return data


def pc_target_from_data(data: object) -> PcTarget:
    if not isinstance(data, dict):
        raise ValueError("route target must be an object")
    return PcTarget(
        piece=str(data["piece"]),
        rot=int(data["rot"]),
        row=int(data["row"]),
        col=int(data["col"]),
        cleared=int(data["cleared"]),
        expected_spin_kind=_spin_kind_from_data(data.get("expected_spin_kind")),
        expected_hard_drop_cells=(
            None
            if data.get("expected_hard_drop_cells") is None
            else int(data["expected_hard_drop_cells"])
        ),
        expected_soft_drop_cells=(
            None
            if data.get("expected_soft_drop_cells") is None
            else int(data["expected_soft_drop_cells"])
        ),
        expected_score_delta=(
            None
            if data.get("expected_score_delta") is None
            else int(data["expected_score_delta"])
        ),
        used_hold=bool(data.get("used_hold", False)),
    )


def pc_route_to_data(route: PcRoute) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": route.name,
        "start_observation": pc_route_observation_to_data(route.start_observation),
        "targets": [pc_target_to_data(target) for target in route.targets],
    }
    # Omitted when absent, like the optional target fields: a route with no
    # mask means "any board", and writing that as an explicit null would cost
    # bytes to say what the default already says.
    if route.start_mask is not None:
        data["start_mask"] = route.start_mask
    if route.preview_depth is not None:
        data["preview_depth"] = route.preview_depth
    return data


def pc_route_from_data(data: object) -> PcRoute:
    if not isinstance(data, dict):
        raise ValueError("route must be an object")
    targets = data.get("targets")
    if not isinstance(targets, list):
        raise ValueError("route targets must be a list")
    return PcRoute(
        name=str(data["name"]),
        targets=tuple(pc_target_from_data(target) for target in targets),
        start_observation=pc_route_observation_from_data(data.get("start_observation")),
        start_mask=(
            None if data.get("start_mask") is None else int(data["start_mask"])
        ),
        preview_depth=(
            None
            if data.get("preview_depth") is None
            else int(data["preview_depth"])
        ),
    )


def pc_routes_to_data(routes: tuple[PcRoute, ...]) -> dict[str, Any]:
    return {
        "schema": "ttr.blitz.pc_routes.v1",
        "routes": [pc_route_to_data(route) for route in routes],
    }


def pc_routes_from_data(data: object) -> tuple[PcRoute, ...]:
    if not isinstance(data, dict):
        raise ValueError("route data must be an object")
    if data.get("schema") != "ttr.blitz.pc_routes.v1":
        raise ValueError("unsupported PC route data schema")
    routes = data.get("routes")
    if not isinstance(routes, list):
        raise ValueError("route data routes must be a list")
    return tuple(pc_route_from_data(route) for route in routes)


def save_pc_routes_json(routes: tuple[PcRoute, ...], path: str | Path) -> None:
    """Write ``routes`` as compact JSON.

    No ``indent``, and no whitespace in the separators. These files are read by
    machines and by nothing else: the committed libraries run to tens of
    thousands of routes, so an indented one is no more reviewable in a diff
    than a compact one, and the indentation was costing roughly half the bytes.

    ``sort_keys`` stays. Determinism is what lets two regenerations be compared
    byte for byte, which is how "the completion library did not change" was
    established on this branch rather than argued.
    """
    Path(path).write_text(
        json.dumps(
            pc_routes_to_data(routes), sort_keys=True, separators=(",", ":")
        ) + "\n",
        encoding="utf-8",
        # Without this, write_text translates every newline to CRLF on Windows
        # and a committed route library ends up with different bytes depending
        # on which machine generated it.
        newline="\n",
    )


def load_pc_routes_json(path: str | Path) -> tuple[PcRoute, ...]:
    return pc_routes_from_data(json.loads(Path(path).read_text(encoding="utf-8")))


def _normalized_current_hold(
    observation: PcRouteObservation,
) -> tuple[str | None, str | None]:
    if observation.current is None or observation.hold is None:
        return (observation.current, observation.hold)
    return tuple(sorted((observation.current, observation.hold)))


def _preview_prefix_key(
    observation: PcRouteObservation, depth: int
) -> tuple:
    """The key a route that reads only ``depth`` preview slots is indexed under."""
    return (
        _normalized_current_hold(observation),
        observation.preview[:depth],
        observation.next_queue_bag_index,
    )


def transition_key(observation: PcRouteObservation) -> PcTransitionKey:
    return PcTransitionKey(
        current_hold=_normalized_current_hold(observation),
        preview=observation.preview,
        next_queue_bag_index=observation.next_queue_bag_index,
    )


def boundary_family_key(observation: PcRouteObservation) -> PcBoundaryFamilyKey:
    return PcBoundaryFamilyKey(
        current_hold=_normalized_current_hold(observation),
        next_queue_bag_index=observation.next_queue_bag_index,
    )


def pc_route_phase(route: PcRoute) -> PcRoutePhase:
    bag_index = (
        -1
        if route.start_observation is None
        else route.start_observation.next_queue_bag_index
    )
    return PcRoutePhase(
        lock_count=len(route.targets),
        lines_cleared=sum(target.cleared for target in route.targets),
        start_bag_index=bag_index,
        t_spin_line_clears=tuple(
            target.cleared
            for target in route.targets
            if (
                target.piece == "T"
                and target.expected_spin_kind not in (None, SpinKind.NONE)
                and target.cleared > 0
            )
        ),
    )


_MIRRORED_PIECE = {
    "I": "I",
    "O": "O",
    "T": "T",
    "S": "Z",
    "Z": "S",
    "J": "L",
    "L": "J",
}


def pc_route_prefix_signature(
    route: PcRoute,
    *,
    lock_count: int = 2,
) -> tuple[tuple[str, tuple[tuple[int, int], ...]], ...]:
    """Return a mirrored-normalized geometry signature for early setup locks."""
    raw: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    mirrored: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    for target in route.targets[:max(0, lock_count)]:
        cells = tuple(
            sorted(
                (target.row + dr, target.col + dc)
                for dr, dc in CELLS[target.piece][target.rot]
            )
        )
        raw.append((target.piece, cells))
        mirrored.append(
            (
                _MIRRORED_PIECE[target.piece],
                tuple(sorted((row, 9 - col) for row, col in cells)),
            )
        )
    return min(tuple(raw), tuple(mirrored))


def pc_route_line_clear_signature(route: PcRoute) -> tuple[int, ...]:
    return tuple(target.cleared for target in route.targets if target.cleared)


def pc_route_piece_signature(route: PcRoute, *, lock_count: int = 8) -> str:
    return "".join(target.piece for target in route.targets[:max(0, lock_count)])


def _target_cells(target: PcTarget) -> tuple[tuple[int, int], ...]:
    return tuple(
        sorted(
            (target.row + dr, target.col + dc)
            for dr, dc in CELLS[target.piece][target.rot]
        )
    )


def _bottom_rows_mask(
    occupied: set[tuple[int, int]],
    *,
    start_row: int = 36,
) -> int:
    mask = 0
    for row, col in occupied:
        if start_row <= row < BOARD_ROWS and 0 <= col < BOARD_COLS:
            mask |= 1 << ((row - start_row) * BOARD_COLS + col)
    return mask


def _mirror_bottom_rows_mask(
    mask: int,
    *,
    rows: int = 4,
) -> int:
    mirrored = 0
    for row in range(rows):
        for col in range(BOARD_COLS):
            bit = row * BOARD_COLS + col
            if mask & (1 << bit):
                mirrored |= 1 << (row * BOARD_COLS + (BOARD_COLS - 1 - col))
    return mirrored


def _route_surface_masks(
    route: PcRoute,
    *,
    lock_count: int | None = None,
) -> tuple[
    tuple[int, ...],
    tuple[tuple[int, int, int], ...],
]:
    limit = len(route.targets) if lock_count is None else max(0, lock_count)
    occupied: set[tuple[int, int]] = set()
    after_lock_masks: list[int] = []
    clear_masks: list[tuple[int, int, int]] = []
    for target in route.targets[:limit]:
        occupied.update(
            (row, col)
            for row, col in _target_cells(target)
            if 0 <= row < BOARD_ROWS and 0 <= col < BOARD_COLS
        )
        before_clear = _bottom_rows_mask(occupied)
        full_rows = tuple(
            row
            for row in range(BOARD_ROWS)
            if all((row, col) in occupied for col in range(BOARD_COLS))
        )
        if full_rows:
            occupied = {
                (
                    row + sum(1 for cleared_row in full_rows if cleared_row > row),
                    col,
                )
                for row, col in occupied
                if row not in full_rows
            }
        after_clear = _bottom_rows_mask(occupied)
        after_lock_masks.append(after_clear)
        if target.cleared:
            clear_masks.append((target.cleared, before_clear, after_clear))
    return tuple(after_lock_masks), tuple(clear_masks)


def pc_route_surface_signature(
    route: PcRoute,
    *,
    lock_count: int = 4,
) -> tuple[int, ...]:
    """Return mirrored-normalized bottom-four occupancy after early locks."""
    raw, _clear_masks = _route_surface_masks(route, lock_count=lock_count)
    mirrored = tuple(_mirror_bottom_rows_mask(mask) for mask in raw)
    return min(raw, mirrored)


def pc_route_clear_surface_signature(
    route: PcRoute,
) -> tuple[tuple[int, int, int], ...]:
    """Return mirrored-normalized bottom-four masks around line-clear events."""
    _raw, clear_masks = _route_surface_masks(route)
    mirrored = tuple(
        (
            lines,
            _mirror_bottom_rows_mask(before_mask),
            _mirror_bottom_rows_mask(after_mask),
        )
        for lines, before_mask, after_mask in clear_masks
    )
    return min(clear_masks, mirrored)


def format_surface_signature(signature: tuple[int, ...]) -> str:
    return "+".join(f"{mask:010x}" for mask in signature) or "-"


def rank_family_prefix_locks(
    board: Board,
    library: PcTransitionLibrary,
    *,
    prefix_locks: int = 2,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> tuple[PcFamilyPrefixCandidate, ...]:
    """Rank legal visible first moves by demonstrated same-family route prefixes.

    These candidates are freestyle priors, not route commitments: the exact
    route preview may be different, so the caller must re-evaluate after each
    placement instead of following a recorded suffix blindly.
    """
    if prefix_locks <= 0:
        return ()
    visible = visible_player_board(board)
    observation = _route_observation(visible)
    routes = library.family_routes_for_observation(observation)
    if not routes:
        return ()

    grouped: dict[
        tuple[str, int, int, int, tuple[str, ...]],
        tuple[LegalLock, tuple[LegalLock, ...], int, list[PcRoute]],
    ] = {}
    for route in routes:
        simulated = visible
        first: LegalLock | None = None
        route_locks: list[LegalLock] = []
        matched = 0
        for target in route.targets[:prefix_locks]:
            lock = _target_lock(
                simulated,
                target,
                allow_hold=allow_hold,
                handling=handling,
            )
            if lock is None:
                break
            if first is None:
                first = lock
            route_locks.append(lock)
            simulated = lock.board
            matched += 1
        if first is None:
            continue
        key = (*first.final_state, first.input_sequence)
        existing = grouped.get(key)
        if existing is None:
            grouped[key] = (first, tuple(route_locks), matched, [route])
        else:
            lock, previous_locks, previous_matched, supporting_routes = existing
            supporting_routes.append(route)
            if matched > previous_matched:
                previous_locks = tuple(route_locks)
            grouped[key] = (
                lock,
                previous_locks,
                max(previous_matched, matched),
                supporting_routes,
            )

    results: list[PcFamilyPrefixCandidate] = []
    for lock, locks, matched, supporting_routes in grouped.values():
        phase_counts = tuple(Counter(pc_route_phase(route) for route in supporting_routes).items())
        results.append(
            PcFamilyPrefixCandidate(
                lock=lock,
                locks=locks,
                matched_prefix_locks=matched,
                supporting_routes=tuple(supporting_routes),
                phase_counts=phase_counts,
            )
        )
    results.sort(
        key=lambda candidate: (
            -candidate.matched_prefix_locks,
            -candidate.support_count,
            candidate.lock.kappa,
            candidate.lock.frames,
            candidate.lock.input_sequence,
        )
    )
    return tuple(results)


STANDARD_PCO_HOLD_I: Pattern = {
    "Z": frozenset(((36, 0), (36, 1), (37, 1), (37, 2))),
    "T": frozenset(((37, 0), (38, 0), (38, 1), (39, 0))),
    "S": frozenset(((38, 2), (38, 3), (39, 1), (39, 2))),
    "J": frozenset(((36, 7), (36, 8), (36, 9), (37, 9))),
    "O": frozenset(((37, 7), (37, 8), (38, 7), (38, 8))),
    "L": frozenset(((38, 9), (39, 7), (39, 8), (39, 9))),
}


def _mirror(cells: Cells) -> Cells:
    return frozenset((row, 9 - col) for row, col in cells)


MIRRORED_PCO_HOLD_I: Pattern = {
    "Z": _mirror(STANDARD_PCO_HOLD_I["S"]),
    "T": _mirror(STANDARD_PCO_HOLD_I["T"]),
    "S": _mirror(STANDARD_PCO_HOLD_I["Z"]),
    "J": _mirror(STANDARD_PCO_HOLD_I["L"]),
    "O": _mirror(STANDARD_PCO_HOLD_I["O"]),
    "L": _mirror(STANDARD_PCO_HOLD_I["J"]),
}


PC_REGION_LINES = 4


def route_board_mask(board: Board, region_lines: int = PC_REGION_LINES) -> int | None:
    """Occupied cells of the bottom ``region_lines`` rows, or None.

    None when anything sits above the region, which for a PC route means the
    board is a stack rather than a residue and no route was ever built for it.

    Bit ``local_row * BOARD_COLS + col``, counting local rows down from the top
    of the region -- the same layout ``rust_core._bottom_region_mask`` uses and
    the same numbers ``pco_route_coverage.json`` records, so an offline residue
    mask and an online one are directly comparable. Restated here rather than
    imported because ``patterns`` is on the play path and must not depend on
    the Rust bridge to look at its own board.
    """
    if region_lines <= 0 or region_lines > BOARD_ROWS:
        return None
    start_row = BOARD_ROWS - region_lines
    for row in range(start_row):
        if any(board.grid[row]):
            return None
    mask = 0
    for row in range(start_row, BOARD_ROWS):
        local_row = row - start_row
        for col in range(BOARD_COLS):
            if board.grid[row][col]:
                mask |= 1 << (local_row * BOARD_COLS + col)
    return mask


def _route_observation(board: Board) -> PcRouteObservation:
    visible = visible_blitz_state(board)
    return PcRouteObservation(
        current=visible.current,
        hold=visible.hold,
        preview=visible.preview,
        next_queue_bag_index=visible.next_queue_bag_index,
    )


def _compatible_start_observation(
    expected: PcRouteObservation,
    observed: PcRouteObservation,
) -> bool:
    if (
        expected.preview != observed.preview
        or expected.next_queue_bag_index != observed.next_queue_bag_index
    ):
        return False
    if (expected.current, expected.hold) == (observed.current, observed.hold):
        return True
    return (
        expected.hold is not None
        and observed.hold is not None
        and expected.current == observed.hold
        and expected.hold == observed.current
    )


def board_matches_pattern(board: Board, pattern: Pattern) -> bool:
    for row, values in enumerate(board.grid):
        for col, piece in enumerate(values):
            if piece and (piece not in pattern or (row, col) not in pattern[piece]):
                return False
    return True


def completed_pattern_piece_count(board: Board, pattern: Pattern) -> int:
    return sum(
        1
        for piece, cells in pattern.items()
        if all(board.grid[row][col] == piece for row, col in cells)
    )


def choose_standard_pco_lock(
    board: Board,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> LegalLock | None:
    """Continue the six-piece hold-I PCO setup when a legal target is available."""
    candidates: list[tuple[int, int, int, tuple[str, ...], LegalLock]] = []
    for variant_index, pattern in enumerate((STANDARD_PCO_HOLD_I, MIRRORED_PCO_HOLD_I)):
        if not board_matches_pattern(board, pattern):
            continue
        completed = completed_pattern_piece_count(board, pattern)
        if completed >= len(pattern):
            continue
        for lock in cached_legal_locks(board, allow_hold=allow_hold, handling=handling):
            metadata = lock.board.lock_metadata[-1]
            if lock.piece == "I" or metadata.lines_cleared != 0:
                continue
            if not board_matches_pattern(lock.board, pattern):
                continue
            if completed_pattern_piece_count(lock.board, pattern) != completed + 1:
                continue
            candidates.append(
                (variant_index, lock.kappa, lock.frames, lock.input_sequence, lock)
            )
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[:-1])
    return candidates[0][-1]


def _locks_since_all_clear(board: Board) -> tuple[tuple[str, int, int, int, int], ...]:
    last_clear = 0
    for index, metadata in enumerate(board.lock_metadata):
        if metadata.all_clear:
            last_clear = index + 1
    return tuple(board.lock_history[last_clear:])


def _matches_target(lock: LegalLock, target: PcTarget) -> bool:
    placement_matches = (
        lock.piece,
        lock.final_rot,
        lock.final_row,
        lock.final_col,
        lock.lines_cleared,
    ) == (target.piece, target.rot, target.row, target.col, target.cleared)
    if not placement_matches or target.expected_spin_kind is None:
        return placement_matches
    return lock.board.lock_metadata[-1].spin_kind is target.expected_spin_kind


def _target_locks(
    board: Board,
    target: PcTarget,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
) -> list[LegalLock]:
    matches = [
        lock
        for lock in cached_legal_locks(
            board,
            allow_hold=allow_hold,
            handling=handling,
            include_soft_drop=True,
        )
        if _matches_target(lock, target)
    ]
    return sorted(matches, key=lambda lock: (lock.kappa, lock.frames, lock.input_sequence))


def _target_lock(
    board: Board,
    target: PcTarget,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
) -> LegalLock | None:
    matches = _target_locks(
        board,
        target,
        allow_hold=allow_hold,
        handling=handling,
    )
    return matches[0] if matches else None


def _route_start_choice(
    board: Board,
    routes: tuple[PcRoute, ...],
    visible_commit_locks: int,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
) -> tuple[LegalLock, PcRoute] | None:
    observation = _route_observation(board)
    for route in routes:
        if (
            route.start_observation is not None
            and not _compatible_start_observation(route.start_observation, observation)
        ):
            continue
        simulated = board
        first: LegalLock | None = None
        required = min(visible_commit_locks, len(route.targets))
        for target in route.targets[:required]:
            lock = _target_lock(
                simulated,
                target,
                allow_hold=allow_hold,
                handling=handling,
            )
            if lock is None:
                break
            if first is None:
                first = lock
            simulated = lock.board
        else:
            if first is not None:
                return first, route
    return None


def _route_start_lock(
    board: Board,
    routes: tuple[PcRoute, ...],
    visible_commit_locks: int,
    *,
    allow_hold: bool,
    handling: HandlingProfile,
) -> LegalLock | None:
    choice = _route_start_choice(
        board,
        routes,
        visible_commit_locks,
        allow_hold=allow_hold,
        handling=handling,
    )
    return choice[0] if choice is not None else None


def select_pc_route(
    board: Board,
    *,
    routes: tuple[PcRoute, ...],
    visible_commit_locks: int = 4,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> PcRoute | None:
    """Select a PC template from its reproducible player-visible prefix."""
    choice = _route_start_choice(
        board,
        routes,
        visible_commit_locks,
        allow_hold=allow_hold,
        handling=handling,
    )
    return choice[1] if choice is not None else None


def choose_pc_route_lock(
    board: Board,
    *,
    routes: tuple[PcRoute, ...],
    active_route: PcRoute | None = None,
    visible_commit_locks: int = 4,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> LegalLock | None:
    """Follow a recorded PC route only when its visible prefix is reproducible."""
    candidate_routes = (active_route,) if active_route is not None else routes
    completed = _locks_since_all_clear(board)
    for route in candidate_routes:
        prefix = tuple(
            (target.piece, target.rot, target.row, target.col, target.cleared)
            for target in route.targets[:len(completed)]
        )
        if completed != prefix or len(completed) >= len(route.targets):
            continue
        if completed:
            if len(completed) == len(route.targets) - 1:
                matches = _target_locks(
                    board,
                    route.targets[len(completed)],
                    allow_hold=allow_hold,
                    handling=handling,
                )
                for lock in matches:
                    if _route_start_lock(
                        lock.board,
                        routes,
                        max(1, visible_commit_locks - 1),
                        allow_hold=allow_hold,
                        handling=handling,
                    ) is not None:
                        return lock
                return matches[0] if matches else None
            return _target_lock(
                board,
                route.targets[len(completed)],
                allow_hold=allow_hold,
                handling=handling,
            )
    return _route_start_lock(
        board,
        candidate_routes,
        visible_commit_locks,
        allow_hold=allow_hold,
        handling=handling,
    ) if not completed else None


def pc_routes_from_replay(
    replay: Replay,
    *,
    name_prefix: str = "recorded-pc",
) -> tuple[PcRoute, ...]:
    """Extract PC routes annotated with their player-visible starting observation."""
    from ttr.simulator import ReplaySimulator

    simulator = ReplaySimulator(replay)
    routes: list[PcRoute] = []
    targets: list[PcTarget] = []
    start_observation = _route_observation(simulator.board)
    pieces_placed = 0
    score_state = BlitzScoreState()
    while simulator.step() is not None:
        board = simulator.board
        if board.pieces_placed == pieces_placed:
            continue
        pieces_placed = board.pieces_placed
        metadata = board.lock_metadata[-1]
        score_state, lock_score = score_lock_metadata(score_state, metadata)
        targets.append(
            PcTarget(
                metadata.piece,
                metadata.rot,
                metadata.row,
                metadata.col,
                metadata.lines_cleared,
                expected_spin_kind=metadata.spin_kind,
                expected_hard_drop_cells=metadata.hard_drop_cells,
                expected_soft_drop_cells=metadata.soft_drop_cells,
                expected_score_delta=lock_score.total,
            )
        )
        if not metadata.all_clear:
            continue
        routes.append(
            PcRoute(
                f"{name_prefix}-{len(routes) + 1}",
                tuple(targets),
                start_observation=start_observation,
            )
        )
        targets = []
        start_observation = _route_observation(board)
    return tuple(routes)
