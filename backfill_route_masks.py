"""Give every committed route the board key it was always built for.

``PcRoute.start_mask`` identifies the board a route is for, which the start
observation cannot: ``_route_observation`` reads the queue and never the grid,
so the two PCO mirrors share every field of their key and differ only in cells.
The field is new; the routes are not, and nothing about them changes here.

**Derived, not regenerated.** No solver runs. A route's targets are absolute
landings, so the cells they fill and the rows they clear are an arithmetic
question about the starting board, and this replays that arithmetic in mask
space: four ten-bit rows, a clear removing a full row and pushing an empty one
in at the top -- which is exactly what the board does, because the rows above
the region are empty and stay that way.

That makes the assignment a *derivation with a check inside it*: a route is
accepted only when exactly one candidate residue survives its own recorded
clear counts. Reachability is not re-derived -- the committed routes were
replay-validated when they were generated, and the library tests re-validate
them -- but a spread sample goes through the real ``route_reaches_empty``
anyway, to prove the mask-space arithmetic agrees with the board.

    py -3 backfill_route_masks.py [--check] [--sample N]
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path
from typing import Sequence

from ttr.agent.blitz.opener_routes import (
    OPENER_COMPLETION_ROUTE_PATH,
    OPENER_SETUP_ROUTE_PATH,
)
from ttr.agent.blitz.patterns import (
    PC_REGION_LINES,
    PcRoute,
    PcTarget,
    load_pc_routes_json,
    route_board_mask,
    save_pc_routes_json,
)
from ttr.agent.blitz.route_exec import route_reaches_empty
from ttr.agent.input_planner import clear_legal_locks_cache
from ttr.board import BOARD_COLS, BOARD_ROWS, CELLS, Board
from ttr.cli import _board_from_blitz_rust_boundary

_PIECES = "IJLOSTZ"
_BAG2_FILLER = "IJLOSTZ"
_FULL_ROW = (1 << BOARD_COLS) - 1
_REGION_TOP = BOARD_ROWS - PC_REGION_LINES


class MaskReplayError(Exception):
    """The route's cell arithmetic does not fit the candidate residue."""


def simulate(mask: int, targets: Sequence[PcTarget]) -> int:
    """Replay ``targets`` on ``mask`` in region coordinates; return the result.

    Raises when a target overlaps, leaves the region, or clears a different
    number of rows than it recorded. The recorded count is the strongest of the
    three checks, and the reason this discriminates residues rather than merely
    admitting them: a wrong residue almost always completes a different row on
    a different piece.
    """
    rows = [
        (mask >> (index * BOARD_COLS)) & _FULL_ROW
        for index in range(PC_REGION_LINES)
    ]
    for target in targets:
        offsets = CELLS[target.piece].get(target.rot)
        if offsets is None:
            raise MaskReplayError(f"no rotation {target.rot} for {target.piece}")
        for drow, dcol in offsets:
            row = target.row + drow - _REGION_TOP
            col = target.col + dcol
            if not 0 <= row < PC_REGION_LINES or not 0 <= col < BOARD_COLS:
                raise MaskReplayError("target leaves the region")
            if rows[row] >> col & 1:
                raise MaskReplayError("target overlaps an occupied cell")
            rows[row] |= 1 << col
        full = {index for index, value in enumerate(rows) if value == _FULL_ROW}
        if len(full) != target.cleared:
            raise MaskReplayError(
                f"target clears {len(full)} rows, recorded {target.cleared}"
            )
        if full:
            rows = [0] * len(full) + [
                value for index, value in enumerate(rows) if index not in full
            ]
    return sum(value << (index * BOARD_COLS) for index, value in enumerate(rows))


def setup_start_board(route: PcRoute) -> Board:
    """The board a setup route starts from, rebuilt from its own key.

    The bag-1 ordering comes from the observation, not the name: ``current``
    plus a five-deep preview is six of the seven letters and the seventh is the
    one the bag is missing. Reading the name would work today and break the
    first time a generator named a route differently.
    """
    observation = route.start_observation
    if observation is None:
        raise ValueError(f"unkeyed setup route {route.name!r}")
    seen = [observation.current, *observation.preview]
    missing = [piece for piece in _PIECES if piece not in seen]
    if observation.current is None or len(seen) != 6 or len(missing) != 1:
        raise ValueError(f"setup route {route.name!r} is not keyed at a fresh bag")
    return Board(list(seen) + missing + list(_BAG2_FILLER))


def completion_start_board(route: PcRoute, mask: int) -> Board:
    """The residue a completion route would start from, for a candidate mask."""
    observation = route.start_observation
    if observation is None:
        raise ValueError(f"unkeyed completion route {route.name!r}")
    return _board_from_blitz_rust_boundary(
        observation.current,
        observation.hold,
        "".join(observation.preview),
        observation.next_queue_bag_index,
        initial_mask=mask,
        mask_lines=PC_REGION_LINES,
    )


def setup_residues(setups: Sequence[PcRoute]) -> tuple[int, ...]:
    """Every residue the setup library leaves, from the routes themselves.

    Taken from the routes rather than from ``pco_route_coverage.json`` so the
    candidate set cannot drift from the library it is matched against.
    """
    return tuple(sorted({simulate(0, route.targets) for route in setups}))


def assign(routes: Sequence[PcRoute], masks: Sequence[int]) -> list[int]:
    """The residue each completion route clears; raises unless exactly one does."""
    out = []
    for route in routes:
        matched = []
        for mask in masks:
            try:
                if simulate(mask, route.targets) == 0:
                    matched.append(mask)
            except MaskReplayError:
                continue
        if len(matched) != 1:
            raise ValueError(
                f"completion route {route.name!r} clears {len(matched)} of "
                f"{len(masks)} candidate residues; expected exactly one"
            )
        out.append(matched[0])
    return out


def _spread(items: Sequence, count: int) -> list:
    if count >= len(items):
        return list(items)
    step = len(items) / count
    return [items[int(index * step)] for index in range(count)]


def check_against_the_board(
    setups: Sequence[PcRoute],
    completions: Sequence[PcRoute],
    assigned: Sequence[int],
    sample: int,
) -> None:
    """Put a spread sample through the real replay, and the wrong mask too.

    The wrong-mask half is the one that matters: without it this would only
    show that the assigned residue works, not that the other one does not, and
    "works for both" is precisely the case the arithmetic is supposed to rule
    out.
    """
    started = time.time()
    for route in _spread(list(setups), sample):
        if route_board_mask(setup_start_board(route)) != 0:
            raise ValueError(f"setup route {route.name!r} does not start empty")
    masks = sorted(set(assigned))
    pairs = _spread(list(zip(completions, assigned)), sample)
    wrong_rejected = 0
    for route, mask in pairs:
        if not route_reaches_empty(completion_start_board(route, mask), route):
            raise ValueError(
                f"completion route {route.name!r} does not clear the residue "
                f"the arithmetic assigned it ({mask})"
            )
        for other in masks:
            if other == mask:
                continue
            if route_reaches_empty(completion_start_board(route, other), route):
                raise ValueError(
                    f"completion route {route.name!r} clears residue {other} too; "
                    f"the mask does not identify the board"
                )
            wrong_rejected += 1
        clear_legal_locks_cache()
    print(
        f"  board check: {min(sample, len(setups))} setup + {len(pairs)} completion "
        f"routes replayed, {wrong_rejected} wrong-residue replays refused, all "
        f"agreed ({time.time() - started:.0f}s)",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="report, write nothing")
    parser.add_argument("--sample", type=int, default=60)
    parser.add_argument("--setup-path", default=str(OPENER_SETUP_ROUTE_PATH))
    parser.add_argument("--completion-path", default=str(OPENER_COMPLETION_ROUTE_PATH))
    args = parser.parse_args(argv)

    setups = load_pc_routes_json(args.setup_path)
    completions = load_pc_routes_json(args.completion_path)
    print(f"{len(setups)} setup routes, {len(completions)} completion routes")

    masks = setup_residues(setups)
    print(f"residues the setup library leaves: {list(masks)}")

    assigned = assign(completions, masks)
    print(f"completion routes per residue: {dict(Counter(assigned))}")

    check_against_the_board(setups, completions, assigned, args.sample)

    new_setups = tuple(
        PcRoute(route.name, route.targets, route.start_observation, 0)
        for route in setups
    )
    new_completions = tuple(
        PcRoute(route.name, route.targets, route.start_observation, mask)
        for route, mask in zip(completions, assigned)
    )
    added = sum(1 for a, b in zip(setups, new_setups) if a.start_mask != b.start_mask)
    added += sum(
        1 for a, b in zip(completions, new_completions) if a.start_mask != b.start_mask
    )
    print(f"masks added or changed: {added}")

    # Nothing but the mask may move. Checked field by field, not trusted.
    for before, after in list(zip(setups, new_setups)) + list(
        zip(completions, new_completions)
    ):
        if (before.name, before.targets, before.start_observation) != (
            after.name, after.targets, after.start_observation
        ):
            raise ValueError(f"backfill altered route {before.name!r}")

    if args.check:
        print("--check: nothing written")
        return 0
    save_pc_routes_json(new_setups, Path(args.setup_path))
    save_pc_routes_json(new_completions, Path(args.completion_path))
    print(f"wrote {args.setup_path} and {args.completion_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
