from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from itertools import permutations

from ttr.board import Board

from ..cost import clone_board


VISIBLE_PREVIEW_PIECES = 5
BAG_SIZE = 7


@dataclass(frozen=True)
class VisibleBlitzState:
    """Information a player can legitimately use for a BLITZ decision."""

    current: str | None
    hold: str | None
    preview: tuple[str, ...]
    next_queue_bag_index: int
    pieces_dealt: int

    @property
    def visible_sequence(self) -> tuple[str, ...]:
        if self.current is None:
            return self.preview
        return (self.current, *self.preview)


def next_queue_bag_index(board: Board) -> int:
    """Return the bag slot of the next piece that would be dealt."""
    return board.pieces_dealt % BAG_SIZE


def visible_blitz_state(
    board: Board,
    *,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
) -> VisibleBlitzState:
    return VisibleBlitzState(
        current=board.current.piece if board.current is not None else None,
        hold=board.hold,
        preview=tuple(board._queue[:preview_pieces]),
        next_queue_bag_index=next_queue_bag_index(board),
        pieces_dealt=board.pieces_dealt,
    )


def visible_player_board(
    board: Board,
    *,
    preview_pieces: int = VISIBLE_PREVIEW_PIECES,
) -> Board:
    clone = clone_board(board)
    clone._queue = clone._queue[:preview_pieces]
    return clone


def _known_by_relative_bag(
    known_sequence: tuple[str, ...],
    start_bag_index: int,
) -> dict[int, dict[int, str]]:
    by_bag: dict[int, dict[int, str]] = {}
    for offset, piece in enumerate(known_sequence):
        absolute = start_bag_index + offset
        bag = absolute // BAG_SIZE
        slot = absolute % BAG_SIZE
        slots = by_bag.setdefault(bag, {})
        previous = slots.get(slot)
        if previous is not None and previous != piece:
            raise ValueError("inconsistent known sequence for bag slots")
        if piece in slots.values() and previous != piece:
            raise ValueError("known sequence repeats a tetromino within one bag")
        slots[slot] = piece
    return by_bag


def max_deals_until_guaranteed(
    target: str,
    known_sequence: tuple[str, ...],
    first_known_bag_index: int,
) -> int:
    """Worst-case offset until `target`, given a known contiguous queue slice.

    Offset 0 means the first piece in `known_sequence` is already `target`.
    For a live board, pass `state.preview` and `state.next_queue_bag_index`;
    current and hold are available separately and are not part of the queue
    after a hold swap.
    """
    if len(target) != 1:
        raise ValueError("target must be a single tetromino letter")
    if not 0 <= first_known_bag_index < BAG_SIZE:
        raise ValueError("first_known_bag_index must be in [0, 6]")

    known_by_bag = _known_by_relative_bag(known_sequence, first_known_bag_index)

    def allowed_target_slots(relative_bag: int) -> list[int]:
        known_slots = known_by_bag.get(relative_bag, {})
        target_slots = [slot for slot, piece in known_slots.items() if piece == target]
        if target_slots:
            return target_slots
        return [slot for slot in range(BAG_SIZE) if slot not in known_slots]

    current_slots = allowed_target_slots(0)
    next_slots = allowed_target_slots(1)
    if not current_slots or not next_slots:
        raise ValueError("known sequence is inconsistent with 7-bag constraints")

    possible_offsets: list[int] = []
    for current_slot in current_slots:
        if current_slot >= first_known_bag_index:
            possible_offsets.append(current_slot - first_known_bag_index)
            continue
        for next_slot in next_slots:
            possible_offsets.append(BAG_SIZE - first_known_bag_index + next_slot)
    return max(possible_offsets)


def possible_unseen_sequences(
    state: VisibleBlitzState,
    length: int,
) -> tuple[tuple[str, ...], ...]:
    """Enumerate unseen future queues consistent with visible 7-bag information.

    Returned sequences begin immediately after `state.preview`; current and hold
    are not in the queue stream and therefore do not consume future bag slots.
    """
    if length < 0:
        raise ValueError("length must be non-negative")
    if length == 0:
        return ((),)

    bags = _bags_for_known_queue_suffix(state, state.preview)
    tail_start = state.next_queue_bag_index + len(state.preview)

    def build(absolute_slot: int, remaining: int) -> tuple[tuple[str, ...], ...]:
        if remaining == 0:
            return ((),)
        relative_bag = absolute_slot // BAG_SIZE
        slot = absolute_slot % BAG_SIZE
        known_slots = bags.get(relative_bag, {})
        used = set(known_slots.values())
        available = tuple(sorted(_ALL_PIECES - used))
        unknown_slots = [
            candidate_slot
            for candidate_slot in range(slot, BAG_SIZE)
            if candidate_slot not in known_slots
        ]
        slots_left = BAG_SIZE - slot
        take = min(remaining, slots_left)
        results: list[tuple[str, ...]] = []
        for arrangement in permutations(available, len(unknown_slots)):
            assignment = dict(zip(unknown_slots, arrangement))
            bag_tail = tuple(
                known_slots[candidate_slot]
                if candidate_slot in known_slots
                else assignment[candidate_slot]
                for candidate_slot in range(slot, BAG_SIZE)
            )
            prefix = bag_tail[:take]
            if remaining <= slots_left:
                results.append(prefix)
            else:
                for suffix in build(absolute_slot + slots_left, remaining - slots_left):
                    results.append(prefix + suffix)
        return tuple(results)

    return tuple(sorted(set(build(tail_start, length))))


def sampled_possible_unseen_sequences(
    state: VisibleBlitzState,
    length: int,
    limit: int | None,
) -> tuple[tuple[str, ...], ...]:
    """Return an evenly spaced sample of legal unseen tails.

    This avoids materializing the full tail space for long horizons while keeping
    the sample deterministic for reproducible CLI runs.
    """
    if length < 0:
        raise ValueError("length must be non-negative")
    if length == 0:
        return ((),)
    if limit is not None and limit <= 0:
        return ()

    total = possible_unseen_sequence_count(state, length)
    if limit is None or total <= limit:
        return possible_unseen_sequences(state, length)

    bags = _bags_for_known_queue_suffix(state, state.preview)
    tail_start = state.next_queue_bag_index + len(state.preview)
    return tuple(
        _unrank_unseen_from_bags(bags, tail_start, length, (index * total) // limit)
        for index in range(limit)
    )


def possible_unseen_sequence_count(
    state: VisibleBlitzState,
    length: int,
) -> int:
    """Count unseen future queues without materializing every sequence."""
    if length < 0:
        raise ValueError("length must be non-negative")
    if length == 0:
        return 1

    bags = _bags_for_known_queue_suffix(state, state.preview)
    tail_start = state.next_queue_bag_index + len(state.preview)

    def arrangements(available_count: int, choose_count: int) -> int:
        if choose_count < 0 or choose_count > available_count:
            return 0
        return factorial(available_count) // factorial(available_count - choose_count)

    def count(absolute_slot: int, remaining: int) -> int:
        if remaining == 0:
            return 1
        relative_bag = absolute_slot // BAG_SIZE
        slot = absolute_slot % BAG_SIZE
        known_slots = bags.get(relative_bag, {})
        used = set(known_slots.values())
        available_count = len(_ALL_PIECES - used)
        slots_left = BAG_SIZE - slot
        take = min(remaining, slots_left)
        prefix_unknown = sum(
            1
            for candidate_slot in range(slot, slot + take)
            if candidate_slot not in known_slots
        )
        if remaining <= slots_left:
            return arrangements(available_count, prefix_unknown)
        segment_unknown = sum(
            1
            for candidate_slot in range(slot, BAG_SIZE)
            if candidate_slot not in known_slots
        )
        return (
            arrangements(available_count, segment_unknown)
            * count(absolute_slot + slots_left, remaining - slots_left)
        )

    return count(tail_start, length)


def possible_unseen_prefix_counts(
    state: VisibleBlitzState,
    *,
    length: int,
    prefix_length: int,
) -> tuple[tuple[tuple[str, ...], int], ...]:
    """Return `(prefix, suffix_count)` partitions for unseen queue tails."""
    if prefix_length < 0:
        raise ValueError("prefix_length must be non-negative")
    if prefix_length > length:
        raise ValueError("prefix_length cannot exceed length")
    if length == 0:
        return (((), 1),)
    prefixes = possible_unseen_sequences(state, prefix_length)
    results = []
    for prefix in prefixes:
        bags = _bags_for_known_queue_suffix(state, state.preview + prefix)
        tail_start = state.next_queue_bag_index + len(state.preview) + len(prefix)
        results.append((
            prefix,
            _count_unseen_from_bags(bags, tail_start, length - prefix_length),
        ))
    return tuple(results)


def possible_unseen_sequences_with_prefix(
    state: VisibleBlitzState,
    *,
    length: int,
    prefix: tuple[str, ...],
) -> tuple[tuple[str, ...], ...]:
    """Enumerate unseen tails of `length` that start with `prefix`."""
    if len(prefix) > length:
        raise ValueError("prefix cannot be longer than length")
    if not prefix:
        return possible_unseen_sequences(state, length)
    try:
        bags = _bags_for_known_queue_suffix(state, state.preview + prefix)
    except ValueError:
        return ()
    tail_start = state.next_queue_bag_index + len(state.preview) + len(prefix)
    suffixes = _build_unseen_from_bags(bags, tail_start, length - len(prefix))
    return tuple(prefix + suffix for suffix in suffixes)


_ALL_PIECES = frozenset("IJLOSTZ")


def _bags_for_known_queue_suffix(
    state: VisibleBlitzState,
    known_queue_suffix: tuple[str, ...],
) -> dict[int, dict[int, str]]:
    bags = _known_by_relative_bag(
        known_queue_suffix,
        state.next_queue_bag_index,
    )
    if state.hold is None and state.current is not None and state.next_queue_bag_index > 0:
        bags.setdefault(0, {})[state.next_queue_bag_index - 1] = state.current
    return bags


def _arrangements(available_count: int, choose_count: int) -> int:
    if choose_count < 0 or choose_count > available_count:
        return 0
    return factorial(available_count) // factorial(available_count - choose_count)


def _count_unseen_from_bags(
    bags: dict[int, dict[int, str]],
    absolute_slot: int,
    remaining: int,
) -> int:
    if remaining == 0:
        return 1
    relative_bag = absolute_slot // BAG_SIZE
    slot = absolute_slot % BAG_SIZE
    known_slots = bags.get(relative_bag, {})
    used = set(known_slots.values())
    available_count = len(_ALL_PIECES - used)
    slots_left = BAG_SIZE - slot
    take = min(remaining, slots_left)
    prefix_unknown = sum(
        1
        for candidate_slot in range(slot, slot + take)
        if candidate_slot not in known_slots
    )
    if remaining <= slots_left:
        return _arrangements(available_count, prefix_unknown)
    segment_unknown = sum(
        1
        for candidate_slot in range(slot, BAG_SIZE)
        if candidate_slot not in known_slots
    )
    return (
        _arrangements(available_count, segment_unknown)
        * _count_unseen_from_bags(bags, absolute_slot + slots_left, remaining - slots_left)
    )


def _build_unseen_from_bags(
    bags: dict[int, dict[int, str]],
    absolute_slot: int,
    remaining: int,
) -> tuple[tuple[str, ...], ...]:
    if remaining == 0:
        return ((),)
    relative_bag = absolute_slot // BAG_SIZE
    slot = absolute_slot % BAG_SIZE
    known_slots = bags.get(relative_bag, {})
    used = set(known_slots.values())
    available = tuple(sorted(_ALL_PIECES - used))
    unknown_slots = [
        candidate_slot
        for candidate_slot in range(slot, BAG_SIZE)
        if candidate_slot not in known_slots
    ]
    slots_left = BAG_SIZE - slot
    take = min(remaining, slots_left)
    results: list[tuple[str, ...]] = []
    for arrangement in permutations(available, len(unknown_slots)):
        assignment = dict(zip(unknown_slots, arrangement))
        bag_tail = tuple(
            known_slots[candidate_slot]
            if candidate_slot in known_slots
            else assignment[candidate_slot]
            for candidate_slot in range(slot, BAG_SIZE)
        )
        prefix = bag_tail[:take]
        if remaining <= slots_left:
            results.append(prefix)
        else:
            for suffix in _build_unseen_from_bags(
                bags,
                absolute_slot + slots_left,
                remaining - slots_left,
            ):
                results.append(prefix + suffix)
    return tuple(sorted(set(results)))


def _unrank_unseen_from_bags(
    bags: dict[int, dict[int, str]],
    absolute_slot: int,
    remaining: int,
    index: int,
) -> tuple[str, ...]:
    if remaining == 0:
        if index != 0:
            raise IndexError("unseen sequence index out of range")
        return ()

    count = _count_unseen_from_bags(bags, absolute_slot, remaining)
    if index < 0 or index >= count:
        raise IndexError("unseen sequence index out of range")

    relative_bag = absolute_slot // BAG_SIZE
    slot = absolute_slot % BAG_SIZE
    known_slots = bags.get(relative_bag, {})
    used = set(known_slots.values())
    available = tuple(sorted(_ALL_PIECES - used))
    slots_left = BAG_SIZE - slot
    take = min(remaining, slots_left)

    if remaining <= slots_left:
        unknown_take_slots = [
            candidate_slot
            for candidate_slot in range(slot, slot + take)
            if candidate_slot not in known_slots
        ]
        for arrangement_index, arrangement in enumerate(
            permutations(available, len(unknown_take_slots))
        ):
            if arrangement_index != index:
                continue
            assignment = dict(zip(unknown_take_slots, arrangement))
            return tuple(
                known_slots[candidate_slot]
                if candidate_slot in known_slots
                else assignment[candidate_slot]
                for candidate_slot in range(slot, slot + take)
            )

    unknown_slots = [
        candidate_slot
        for candidate_slot in range(slot, BAG_SIZE)
        if candidate_slot not in known_slots
    ]
    suffix_count = _count_unseen_from_bags(
        bags,
        absolute_slot + slots_left,
        remaining - slots_left,
    )
    arrangement_index = index // suffix_count
    suffix_index = index % suffix_count
    for current_index, arrangement in enumerate(
        permutations(available, len(unknown_slots))
    ):
        if current_index != arrangement_index:
            continue
        assignment = dict(zip(unknown_slots, arrangement))
        prefix = tuple(
            known_slots[candidate_slot]
            if candidate_slot in known_slots
            else assignment[candidate_slot]
            for candidate_slot in range(slot, BAG_SIZE)
        )
        return prefix + _unrank_unseen_from_bags(
            bags,
            absolute_slot + slots_left,
            remaining - slots_left,
            suffix_index,
        )

    raise IndexError("unseen sequence index out of range")
