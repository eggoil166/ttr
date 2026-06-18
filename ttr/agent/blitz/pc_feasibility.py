from __future__ import annotations


class FeasibilityMode:
    """How strict the PC-able gate's parity/feasibility test is."""

    OFF = "off"
    PARITY = "parity"
    PARITY_PIECECOUNT = "parity_piececount"


def _piececount_feasible(occupied: int, max_height: int, available_pieces: int) -> bool:
    # Need an integer L >= max_height with occupied + 4*P = 10*L and
    # P = (10L - occupied)/4 in [0, available_pieces].
    upper = (occupied + 4 * available_pieces) // 10
    for lines in range(max(max_height, 0), upper + 1):
        remaining = 10 * lines - occupied
        if remaining < 0 or remaining % 4 != 0:
            continue
        if 0 <= remaining // 4 <= available_pieces:
            return True
    return False


def pc_funnel_levels(
    occupied: int, max_height: int, available_pieces: int
) -> tuple[bool, bool]:
    """Return (parity_ok, piececount_ok) — cumulative necessary-condition levels."""
    parity_ok = occupied % 2 == 0
    piececount_ok = parity_ok and _piececount_feasible(
        occupied, max_height, available_pieces
    )
    return parity_ok, piececount_ok


def pc_feasible(
    occupied: int, max_height: int, available_pieces: int, mode: str
) -> bool:
    """Necessary-condition gate: never rejects a genuinely PC-able residue."""
    if mode == FeasibilityMode.OFF:
        return True
    parity_ok, piececount_ok = pc_funnel_levels(occupied, max_height, available_pieces)
    if mode == FeasibilityMode.PARITY:
        return parity_ok
    if mode == FeasibilityMode.PARITY_PIECECOUNT:
        return piececount_ok
    raise ValueError(f"unknown feasibility mode: {mode!r}")
