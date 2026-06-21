from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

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
