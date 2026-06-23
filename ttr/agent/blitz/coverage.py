"""Exact PC-coverage labeling for committed BLITZ openers.

Offline policy-development tool. For a visible boundary it enumerates every
legal no-clear first move (an "opener", *including* hold moves), and for each
opener measures the exact fraction of bag-consistent hidden tails on which a
4-line perfect clear remains reachable after committing that opener.

"Exact" means: the post-opener queue is fully concrete, so the Rust `solve`
performs an exhaustive PC search. A positive (PC found) is always sound. A
negative is only trustworthy when the search did not exhaust its state budget;
the two-pass `measure_opener_coverage` rechecks negatives at a high budget so
final verdicts are exact (``exhausted_calls == 0``).

This replaces the belief partition-rank as the coverage estimator: the belief
search's depth/node limits *undercount* robustness badly (observed 104/210 vs an
exact 207/210 for the same opener on T,-,OSILZ,1).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import sys
import time
from typing import Iterable

from ttr.board import Board

from ..cost import DEFAULT_HANDLING, HandlingProfile, clone_board, replay_inputs
from ..input_planner import cached_legal_locks, LegalLock
from .rust_core import solve_rust_pc_boundary, _bottom_region_mask
from .visibility import possible_unseen_prefix_counts, visible_blitz_state


@dataclass(frozen=True)
class SearchBudget:
    candidate_limit: int
    max_states: int


SCREEN_BUDGET = SearchBudget(candidate_limit=20, max_states=12_000)
RECHECK_BUDGET = SearchBudget(candidate_limit=80, max_states=120_000)
PRUNE_BUDGET = SearchBudget(candidate_limit=12, max_states=4_000)


@dataclass(frozen=True)
class Opener:
    """A canonical committed first move, identified by its legal lock."""

    lock: LegalLock

    @property
    def piece(self) -> str:
        return self.lock.piece

    @property
    def used_hold(self) -> bool:
        return self.lock.used_hold

    @property
    def inputs(self) -> tuple[str, ...]:
        return self.lock.input_sequence

    @property
    def key(self) -> tuple[str, int, int, bool]:
        return (self.lock.piece, self.lock.final_rot, self.lock.final_col, self.lock.used_hold)

    def label(self) -> str:
        h = "hold->" if self.used_hold else ""
        return f"{h}{self.piece} rot{self.lock.final_rot} col{self.lock.final_col}"


@dataclass
class OpenerCoverage:
    opener: Opener
    tested: int
    covered: int
    fail_tails: tuple[str, ...]
    exhausted_calls: int

    @property
    def rate(self) -> float:
        return self.covered / self.tested if self.tested else 0.0

    @property
    def exact(self) -> bool:
        return self.exhausted_calls == 0


def enumerate_openers(
    board: Board,
    *,
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    region_lines: int = 4,
) -> tuple[Opener, ...]:
    """Every legal no-clear first move that stays inside the bottom region.

    Unlike the policy helper, hold moves are included even when hold is empty,
    so an opener like ``hold->O`` is considered. Openers that land on the same
    cells (e.g. the four rotations of an O) are deduplicated by resulting board
    footprint, keeping the variant with the cheapest input sequence.
    """
    start_row = 40 - region_lines
    locks = [
        lock
        for lock in cached_legal_locks(
            board, allow_hold=allow_hold, handling=handling, include_soft_drop=False
        )
        if lock.board.lock_metadata[-1].lines_cleared == 0
        and _occupies_only_region(lock.board, start_row)
    ]
    # Cheapest inputs first so the canonical opener per footprint is the cheapest.
    locks.sort(key=lambda lk: (lk.kappa, lk.frames, lk.input_sequence))
    openers: list[Opener] = []
    seen: set[tuple[bool, int]] = set()
    for lock in locks:
        footprint = _bottom_region_mask(lock.board, region_lines)
        if footprint is None:
            continue
        key = (lock.used_hold, footprint)
        if key in seen:
            continue
        seen.add(key)
        openers.append(Opener(lock))
    return tuple(openers)


def boundary_tails(board: Board, *, unseen_length: int, preview_pieces: int = 5) -> tuple[str, ...]:
    state = visible_blitz_state(board, preview_pieces=preview_pieces)
    parts = possible_unseen_prefix_counts(state, length=unseen_length, prefix_length=unseen_length)
    return tuple("".join(prefix) for prefix, _count in parts)


def _occupies_only_region(board: Board, start_row: int) -> bool:
    return not any(any(board.grid[row]) for row in range(start_row))


def opener_post_state(
    board: Board,
    opener: Opener,
    tail: str,
    *,
    region_lines: int = 4,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> tuple[str, str | None, str, int, int] | None:
    """Apply ``opener`` to the concrete (visible+tail) board.

    Returns ``(current, hold, preview, bag_index, mask)`` for the Rust solve, or
    None if the opener clears a line / leaves the region (it should not).
    """
    full = clone_board(board)
    full._queue = list(board._queue) + list(tail)
    after = replay_inputs(full, opener.inputs, handling=handling)
    mask = _bottom_region_mask(after, region_lines)
    if mask is None or after.current is None:
        return None
    return (
        after.current.piece,
        after.hold,
        "".join(after._queue),
        after.pieces_dealt % 7,
        mask,
    )


def opener_pc_exact(
    post_state: tuple[str, str | None, str, int, int],
    *,
    max_locks: int,
    region_lines: int,
    budget: SearchBudget,
) -> tuple[bool, bool]:
    """Return ``(pc_found, exhausted)`` for a concrete post-opener state."""
    current, hold, preview, bag_index, mask = post_state
    result = solve_rust_pc_boundary(
        current=current,
        hold="-" if hold is None else hold,
        preview=preview,
        bag_index=bag_index,
        initial_mask=mask,
        max_locks=max_locks,
        max_lines=region_lines,
        tail_limit=1,
        candidate_limit=budget.candidate_limit,
        max_states=budget.max_states,
        signatures="any",
    )
    found = len(result.plans) > 0
    exhausted = any(plan.exhausted for plan in result.plans)
    return found, exhausted


def measure_opener_coverage(
    board: Board,
    opener: Opener,
    tails: Iterable[str],
    *,
    region_lines: int = 4,
    max_locks: int = 9,
    screen: SearchBudget = SCREEN_BUDGET,
    recheck: SearchBudget = RECHECK_BUDGET,
    handling: HandlingProfile = DEFAULT_HANDLING,
    progress: bool = False,
) -> OpenerCoverage:
    """Exact two-pass coverage of one opener over the given concrete tails."""
    tails = tuple(tails)
    covered = 0
    fails: list[str] = []
    pending: list[tuple[str, tuple]] = []
    for tail in tails:
        st = opener_post_state(board, opener, tail, region_lines=region_lines, handling=handling)
        if st is None:
            fails.append(tail)
            continue
        found, _ = opener_pc_exact(st, max_locks=max_locks, region_lines=region_lines, budget=screen)
        if found:
            covered += 1
        else:
            pending.append((tail, st))
    exhausted_calls = 0
    for tail, st in pending:
        found, exhausted = opener_pc_exact(
            st, max_locks=max_locks, region_lines=region_lines, budget=recheck
        )
        exhausted_calls += int(exhausted)
        if found:
            covered += 1
        else:
            fails.append(tail)
    return OpenerCoverage(
        opener=opener,
        tested=len(tails),
        covered=covered,
        fail_tails=tuple(sorted(fails)),
        exhausted_calls=exhausted_calls,
    )


def screen_opener(
    board: Board,
    opener: Opener,
    tails: Iterable[str],
    *,
    region_lines: int = 4,
    max_locks: int = 9,
    budget: SearchBudget = SCREEN_BUDGET,
    handling: HandlingProfile = DEFAULT_HANDLING,
) -> int:
    """Lower-bound coverage: count tails with a PC found at a single budget."""
    found_count = 0
    for tail in tails:
        st = opener_post_state(board, opener, tail, region_lines=region_lines, handling=handling)
        if st is None:
            continue
        found, _ = opener_pc_exact(st, max_locks=max_locks, region_lines=region_lines, budget=budget)
        found_count += int(found)
    return found_count


@dataclass
class CoverageRanking:
    boundary_label: str
    tails: tuple[str, ...]
    coverages: tuple[OpenerCoverage, ...]
    seconds: float


def rank_openers(
    board: Board,
    *,
    boundary_label: str = "",
    unseen_length: int,
    region_lines: int = 4,
    max_locks: int = 9,
    prune_sample: int = 40,
    prune_keep: int = 10,
    full_keep: int = 5,
    always_include: tuple[tuple[str, int, int, bool], ...] = (),
    allow_hold: bool = True,
    handling: HandlingProfile = DEFAULT_HANDLING,
    log: bool = True,
) -> CoverageRanking:
    """Find the best committed opener for a boundary.

    Pipeline: (1) screen every opener on a tail sample and keep the strongest
    ``prune_keep``; (2) screen those over all tails and keep ``full_keep``;
    (3) exact two-pass measure the survivors (plus ``always_include`` keys).
    """
    started = time.perf_counter()
    tails = boundary_tails(board, unseen_length=unseen_length)
    openers = enumerate_openers(
        board, allow_hold=allow_hold, handling=handling, region_lines=region_lines
    )
    forced = {key for key in always_include}

    def emit(msg: str) -> None:
        if log:
            print(msg, file=sys.stderr, flush=True)

    emit(f"[rank] {boundary_label} openers={len(openers)} tails={len(tails)}")

    sample = tails[:prune_sample] if prune_sample and prune_sample < len(tails) else tails
    sampled: list[tuple[Opener, int]] = []
    for i, opener in enumerate(openers, 1):
        lb = screen_opener(
            board, opener, sample, region_lines=region_lines, max_locks=max_locks,
            budget=PRUNE_BUDGET,
        )
        sampled.append((opener, lb))
        emit(f"[prune {i}/{len(openers)}] {opener.label()} sample={lb}/{len(sample)} "
             f"sec={time.perf_counter()-started:.0f}")
    sampled.sort(key=lambda item: -item[1])
    survivors = [op for op, _ in sampled[:prune_keep]]
    for op in openers:
        if op.key in forced and op not in survivors:
            survivors.append(op)

    full_scored: list[tuple[Opener, int]] = []
    for i, opener in enumerate(survivors, 1):
        lb = screen_opener(board, opener, tails, region_lines=region_lines, max_locks=max_locks)
        full_scored.append((opener, lb))
        emit(f"[screen {i}/{len(survivors)}] {opener.label()} full={lb}/{len(tails)} "
             f"sec={time.perf_counter()-started:.0f}")
    full_scored.sort(key=lambda item: -item[1])
    finalists = [op for op, _ in full_scored[:full_keep]]
    for op in survivors:
        if op.key in forced and op not in finalists:
            finalists.append(op)

    coverages: list[OpenerCoverage] = []
    for i, opener in enumerate(finalists, 1):
        cov = measure_opener_coverage(
            board, opener, tails, region_lines=region_lines, max_locks=max_locks
        )
        coverages.append(cov)
        emit(f"[exact {i}/{len(finalists)}] {opener.label()} {cov.covered}/{cov.tested} "
             f"({cov.rate:.1%}) exhausted={cov.exhausted_calls} "
             f"sec={time.perf_counter()-started:.0f}")
    coverages.sort(key=lambda c: (-c.covered, c.opener.lock.kappa, c.opener.lock.frames))
    return CoverageRanking(
        boundary_label=boundary_label,
        tails=tails,
        coverages=tuple(coverages),
        seconds=time.perf_counter() - started,
    )
