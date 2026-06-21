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
