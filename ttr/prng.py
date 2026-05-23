"""tetr.io PRNG (MINSTD / Lehmer RNG) + 7-bag randomizer.

tetr.io uses a Lehmer RNG (a=16807, m=2147483647) seeded with the replay's
`seed` field, then Fisher-Yates shuffles a 7-element bag for each new bag.
Initial bag ordering is ZLOSIJT per community documentation:
  https://github.com/Poyo-SSB/tetrio-bot-docs/blob/master/Piece_RNG.md
"""
from __future__ import annotations

# Initial bag ordering before each Fisher-Yates shuffle.
PIECE_TYPES = list('ZLOSIJT')


class SeededRNG:
    """MINSTD Lehmer RNG (a=16807, m=2147483647), stateful."""

    def __init__(self, seed: int) -> None:
        self._t = seed % 2147483647
        if self._t <= 0:
            self._t += 2147483646

    def next(self) -> int:
        self._t = (16807 * self._t) % 2147483647
        return self._t

    def next_float(self) -> float:
        return (self.next() - 1) / 2147483646

    def next_int(self, n: int) -> int:
        return int(self.next_float() * n)


def shuffle_bag(rng: SeededRNG) -> list[str]:
    """Fisher-Yates shuffle of the 7 standard tetrominoes."""
    bag = list(PIECE_TYPES)
    for i in range(len(bag) - 1, 0, -1):
        j = rng.next_int(i + 1)
        bag[i], bag[j] = bag[j], bag[i]
    return bag


def generate_sequence(seed: int, n_pieces: int = 300, *, no_szo: bool = False) -> list[str]:
    rng = SeededRNG(seed)
    pieces: list[str] = []
    while len(pieces) < n_pieces + 6:
        pieces.extend(shuffle_bag(rng))
    if no_szo:
        first_bag_len = min(7, len(pieces))
        for _ in range(first_bag_len):
            if pieces[0] not in "SZO":
                break
            pieces.insert(first_bag_len - 1, pieces.pop(0))
    return pieces[:n_pieces]
