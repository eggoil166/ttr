"""How much garbage a clear sends, under TETR.IO league versus rules.

Nothing in this package computed attack before this module, and the closest
thing to it is a different quantity that would mislead if borrowed.
`blitz_score.py` scores solo BLITZ — 800 points for a quad, multiplied by a
level that climbs with total lines, plus 50-per-level for each combo step. That
table ranks a quad against a triple roughly as attack does, and then diverges
where it matters: BLITZ pays 100 for a single, so a bot maximising it is happy
to clear singles forever, which is exactly the failure the attack variant
exists to fix. Attack pays a single **nothing**.

So the numbers here are the versus ones, transcribed from the `ttrvs` engine
this bot plays against (`src/vs/attack.rs` and `src/vs/counters.rs`, both
citing `research/02-vs-mechanics.md` section 3), and pinned by tests. The
defaults in `AttackOptions` are what `VsOptions::parse({})` yields, which is
what the `tbp_match` harness runs: multiplier combo table, no B2B chaining, B2B
charging on, the garbage special bonus on, and round-down.

Two conventions are easy to get backwards and are worth stating:

* **The counters are internal, and start at -1.** TETR.IO serialises them as
  `internal + 1`, so TBP's `combo: 3` means an internal 2, and the first
  difficult clear reports a streak of 1 while contributing no bonus at all.
* **Attack is read from the counters *after* the lock updated them**, not
  before. `attack_of_lock` does both in the right order so a caller cannot get
  it wrong.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import floor, log

from ttr.board import SpinKind

# The protocol's three spin classes, which are also TBP's `spin` field values.
SPIN_NONE = "none"
SPIN_MINI = "mini"
SPIN_FULL = "full"

_SPIN_OF_KIND = {
    SpinKind.NONE: SPIN_NONE,
    SpinKind.MINI: SPIN_MINI,
    SpinKind.FULL: SPIN_FULL,
}


def spin_of_kind(kind: SpinKind) -> str:
    """Our engine's spin classification as the protocol's name for it."""
    return _SPIN_OF_KIND[kind]


def is_spin(spin: str) -> bool:
    return spin in (SPIN_MINI, SPIN_FULL)


@dataclass(frozen=True)
class AttackOptions:
    """The subset of `VsOptions` the attack pipeline reads.

    Defaults are the league values the harness runs with. `b2b_charge_at` of
    ``None`` turns surges off, matching `b2bcharging: false`.
    """

    garbage_multiplier: float = 1.0
    garbage_special_bonus: bool = True
    combo_table: str = "multiplier"
    b2b_chaining: bool = False
    b2b_charge_at: int | None = 4
    b2b_charge_base: int = 3
    all_clears: bool = True
    all_clear_garbage: int = 5
    all_clear_b2b: int = 1

    def replace(self, **changes) -> "AttackOptions":
        return replace(self, **changes)


LEAGUE = AttackOptions()

# Additive combo tables, for the modes that use one. Indexed by combo - 1.
_COMBO_TABLES: dict[str, tuple[float, ...]] = {
    "none": (0.0,),
    "classic guideline": (0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0, 5.0),
    "modern guideline": (0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 4.0),
}

# Base attack by line count. Index 0 is a spin that cleared nothing.
_BASE_NONE = (0.0, 0.0, 1.0, 2.0, 4.0, 5.0)
_BASE_MINI = (0.0, 0.0, 1.0, 2.0, 10.0, 12.0)
_BASE_FULL = (0.0, 2.0, 4.0, 6.0, 10.0, 12.0)


def base_attack(lines: int, spin: str = SPIN_NONE) -> float:
    """Attack before any bonus, for `lines` cleared with `spin`.

    Note there is no mini/full split at four lines or more: any spin quad is 10.
    """
    table = _BASE_FULL if spin == SPIN_FULL else _BASE_MINI if spin == SPIN_MINI else _BASE_NONE
    if lines <= 5:
        return table[lines]
    # A wider-than-standard board can clear more than five rows at once.
    extra = float(lines - 5)
    return table[5] + (extra if spin == SPIN_NONE else 2.0 * extra)


def b2b_bonus(b2b: int, opts: AttackOptions = LEAGUE) -> float:
    """The back-to-back bonus. League charges instead of chaining: a flat +1."""
    if not opts.b2b_chaining:
        return 1.0
    scaled = log(1.0 + b2b * 0.8)
    tail = 0.0 if b2b == 1 else (1.0 + scaled % 1.0) / 3.0
    return floor(1.0 + scaled) + tail


def garbage_calc(
    lines: int,
    spin: str,
    piece: str,
    b2b: int,
    combo: int,
    opts: AttackOptions = LEAGUE,
) -> float:
    """The full attack pipeline for one clear, before rounding.

    `b2b` and `combo` are the internal counters *after* this clear updated them.
    """
    garbage = base_attack(lines, spin)

    b2b = max(b2b, 0)
    combo = max(combo, 0)

    if lines > 0 and b2b > 0:
        garbage += b2b_bonus(b2b, opts)

    if combo > 0:
        if opts.combo_table == "multiplier":
            garbage *= 1.0 + 0.25 * combo
            if combo > 1:
                # The logarithmic floor is what makes a long combo of clears
                # that are individually worth nothing still send something.
                garbage = max(garbage, log(1.0 + combo * 1.25))
        else:
            values = _COMBO_TABLES.get(opts.combo_table, _COMBO_TABLES["none"])
            garbage += values[min(max(combo - 1, 0), len(values) - 1)]

    return garbage


def surge_value(
    broke_b2b: int | None,
    multiplier: float = 1.0,
    opts: AttackOptions = LEAGUE,
) -> int:
    """The surge released when a charged back-to-back streak breaks.

    `broke_b2b` is the pre-break internal counter, or ``None`` when the streak
    survived. At league values (`at` 4, `base` 3) the surge equals the counter.
    """
    if broke_b2b is None or opts.b2b_charge_at is None:
        return 0
    if broke_b2b + 1 <= opts.b2b_charge_at:
        return 0
    raw = (broke_b2b - opts.b2b_charge_at + opts.b2b_charge_base + 1) * multiplier
    return max(int(floor(raw)), 0)


def surge_power(b2b: int, opts: AttackOptions = LEAGUE) -> int:
    """The surge a running streak of `b2b` would release if it broke now."""
    if opts.b2b_charge_at is None:
        return 0
    return max(b2b - opts.b2b_charge_at + opts.b2b_charge_base + 1, 0)


@dataclass(frozen=True)
class Counters:
    """Internal combo and back-to-back, both -1 when nothing is running."""

    combo: int = -1
    b2b: int = -1

    @classmethod
    def from_tbp(cls, combo: int, back_to_back: bool) -> "Counters":
        """The counters a TBP `start` describes.

        TBP serialises the combo as `internal + 1` and flattens the streak to a
        boolean, so a running streak is only known to be *some* length; taking
        it as the shortest one keeps the flat B2B bonus right and merely
        under-promises the surge.
        """
        return cls(combo=int(combo) - 1, b2b=0 if back_to_back else -1)

    def apply_lock(
        self,
        lines: int,
        spin: str,
        perfect_clear: bool = False,
        opts: AttackOptions = LEAGUE,
    ) -> tuple["Counters", int | None]:
        """Advance the counters over one lock.

        Returns the new counters and, when this lock broke a streak, the
        pre-break internal B2B a surge would be computed from.
        """
        # The pre-clear value survives as a break only if nothing below clears it.
        broke_b2b: int | None = self.b2b
        combo = self.combo
        b2b = self.b2b

        if lines > 0:
            combo += 1
            difficult = is_spin(spin) or lines >= 4
            pc_bumps_b2b = perfect_clear and opts.all_clears and opts.all_clear_b2b != 0
            if difficult and not pc_bumps_b2b:
                b2b += 1
                broke_b2b = None
            if pc_bumps_b2b:
                b2b += opts.all_clear_b2b
                broke_b2b = None
            if broke_b2b is not None:
                # A clear that was not difficult ends the streak.
                b2b = -1
        else:
            combo = -1
            # A lock that clears nothing resets the combo but leaves B2B alone.
            broke_b2b = None

        return Counters(combo=combo, b2b=b2b), broke_b2b


def attack_of_lock(
    counters: Counters,
    *,
    lines: int,
    spin: str = SPIN_NONE,
    piece: str = "I",
    garbage_cleared: int = 0,
    perfect_clear: bool = False,
    multiplier: float = 1.0,
    opts: AttackOptions = LEAGUE,
) -> tuple[Counters, int]:
    """The counters after one lock, and the garbage it sends.

    Packets are rounded and summed the way the engine assembles them: the
    special bonus is added inside the rounding but is itself unmultiplied, a
    surge is three separate packets, and a perfect clear appends its own.
    """
    after, broke_b2b = counters.apply_lock(lines, spin, perfect_clear, opts)

    # A flat +1 for clearing garbage with a spin or a quad, which is the only
    # place in the pipeline where digging is paid for directly.
    special = (
        1.0
        if opts.garbage_special_bonus
        and garbage_cleared > 0
        and (is_spin(spin) or lines >= 4)
        else 0.0
    )

    garbage = garbage_calc(lines, spin, piece, after.b2b, after.combo, opts)

    total = 0
    if garbage > 0.0 or special > 0.0:
        total += max(int(floor(garbage * multiplier + special)), 0)
    total += surge_value(broke_b2b, multiplier, opts)
    if perfect_clear and opts.all_clears:
        total += max(int(floor(opts.all_clear_garbage * multiplier)), 0)
    return after, total
