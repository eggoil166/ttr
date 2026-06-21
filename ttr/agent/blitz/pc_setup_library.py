from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .visibility import visible_blitz_state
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
