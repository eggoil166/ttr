"""The 40L agent as a Tetris Bot Protocol server.

Speaks newline-delimited JSON on stdin/stdout so the agent can take a seat in
any TBP frontend — in particular the versus harness in `ttrvs`, opposite Cold
Clear.

    py -3 tbp_forty_l.py [--variant efficiency|attack] [--depth 2] [--width 80]

Two things here are worth reading before trusting a result from it.

**The objective is not the 40L one.** `beam_search_40l_any` ranks placements
with `total_lines * 10_000 - remaining * 2_000` against a fixed 40-line goal.
In versus there is no line goal, so those terms saturate and stop
discriminating, and the search degenerates. The `efficiency` variant below keeps
what that search was actually good at — fewest pieces, keypresses and frames per
line — and drops the goal terms. It is deliberately *not* attack-aware: it will
clear singles all day and send almost nothing. That is the honest baseline the
comparison wants, not an oversight.

**Coordinates are converted, never assumed.** TBP locates a piece by its SRS
true-rotation centre, which the spec defines per piece *and* per orientation;
our shape table anchors elsewhere for the O and the I. The offset is derived
from `CELLS` by the spec's own rule so the two cannot drift apart, and a
suggestion is only ever emitted for a lock this engine enumerated.

The `attack` variant is the other arm of that comparison, and differs from
`efficiency` in three ways rather than one:

* It ranks by **garbage sent**, from `ttr.agent.attack` — the league table, so
  a single is worth nothing, a quad four, and a spin double four. Line clears
  stop being a proxy for progress and start being priced.
* It carries the **combo and back-to-back counters** through the search, which
  `efficiency` has no use for and never reads. TBP hands them over on `start`
  and they are the difference between a quad worth 4 and one worth 5.
* It has a **downstack term**. `eval_sprint_any_clear` has no concept of a
  garbage hole column, so it will happily cap the one column that could clear
  the row underneath; `garbage_cover_depth` prices that debt, and is the named
  reason the efficiency bot drowns rather than digs.

Board quality otherwise comes from `ttr.agent.blitz.value_eval`, a
Cold-Clear-seeded evaluator that already existed here, rather than a second one
written for this file.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

from ttr.agent.attack import LEAGUE, Counters, attack_of_lock, spin_of_kind, surge_power
from ttr.agent.blitz.value_eval import ValueWeights, state_value
from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.heuristic import (
    GARBAGE_GLYPH,
    col_height,
    eval_sprint_any_clear,
    garbage_cover_depth,
    garbage_row_count,
)
from ttr.agent.input_planner import cached_legal_locks
from ttr.board import BOARD_COLS, BOARD_ROWS, CELLS, Board, PieceState

ORIENTATIONS = ("north", "east", "south", "west")
VARIANTS = ("efficiency", "attack")


def center_offset(piece: str, rot: int) -> tuple[int, int]:
    """Where TBP's centre sits relative to our anchor, as ``(dr, dc)``.

    From the spec: the L, J, T, S and Z centres are the stationary points of SRS
    basic rotation — our anchor already. The O's centre is the bottom-left mino
    in north, top-left in east, top-right in south, bottom-right in west; the
    I's is the middle-left, middle-top, middle-right and middle-bottom mino
    respectively. ``dr`` grows downward, since row 0 is the top of the field.
    """
    cells = CELLS[piece][rot % 4]
    if piece == "O":
        want_top = (rot % 4) in (1, 2)
        want_left = (rot % 4) in (0, 1)
        rows = [dr for dr, _ in cells]
        edge = min(rows) if want_top else max(rows)
        candidates = [cell for cell in cells if cell[0] == edge]
        return min(candidates, key=lambda cell: cell[1] if want_left else -cell[1])
    if piece == "I":
        by_row = (rot % 4) in (1, 3)
        index = 1 if (rot % 4) in (0, 1) else 2
        return sorted(cells, key=lambda cell: cell[0] if by_row else cell[1])[index]
    return (0, 0)


def to_location(piece: str, rot: int, row: int, col: int) -> dict:
    dr, dc = center_offset(piece, rot)
    return {
        "type": piece,
        "orientation": ORIENTATIONS[rot % 4],
        "x": col + dc,
        "y": BOARD_ROWS - 1 - (row + dr),
    }


def from_location(location: dict) -> tuple[str, int, int, int]:
    """TBP location to ``(piece, rot, row, col)`` in our coordinates."""
    piece = str(location["type"])
    rot = ORIENTATIONS.index(str(location["orientation"]))
    dr, dc = center_offset(piece, rot)
    row = (BOARD_ROWS - 1 - int(location["y"])) - dr
    return piece, rot, row, int(location["x"]) - dc


def board_from_start(payload: dict) -> Board:
    """Rebuild our board from a TBP ``start``.

    ``Board.__init__`` spawns the first queue entry, and TBP's queue leads with
    the current piece, so the two line up without an extra advance.

    Cell glyphs are carried across as they arrive rather than normalised to a
    single "filled" marker: the versus engine writes ``G`` into garbage, and
    that is the only way the downstack term can tell a garbage row from a row
    the bot built itself.
    """
    queue = [str(piece) for piece in payload.get("queue", [])]
    board = Board(list(queue))
    rows = payload.get("board") or []
    for y, row in enumerate(rows[:BOARD_ROWS]):
        target = BOARD_ROWS - 1 - y
        for col, cell in enumerate(row[:BOARD_COLS]):
            board.grid[target][col] = "" if cell is None else str(cell)
    hold = payload.get("hold")
    board.hold = None if hold is None else str(hold)
    board.hold_used = False
    # The queue was spawned against an empty grid, so a tall position can leave
    # the current piece sitting inside the stack we just wrote underneath it.
    clutch_lift(board, require_clear=False)
    return board


def overlaps_stack(board: Board, piece: PieceState) -> bool:
    """Whether a piece's cells collide with the locked grid, exemptions aside.

    `Board._valid` honours `_overlap_exempt`, which a failed spawn fills in with
    exactly the cells it collided with — so asking it whether a topped-out spawn
    is valid gets the answer yes. This asks the question the engine asks.
    """
    for row, col in piece.cells():
        if col < 0 or col >= BOARD_COLS or row >= BOARD_ROWS:
            return True
        if row >= 0 and board.grid[row][col]:
            return True
    return False


def clutch_lift(board: Board, *, require_clear: bool = True) -> bool:
    """Lift a spawn that overlaps the stack, the way the versus engine does.

    TETR.IO's `clutch` rule — on by default in the options the harness runs, and
    the one this agent's own `Board` does not implement — rescues a piece that
    spawns inside the stack by pushing it up a row at a time until it fits, but
    only for the piece immediately after a line clear. Without it our model
    declares a topout and enumerates from a position the engine is not in.

    The reason this is here is the **resync**. `board_from_start` constructs the
    board by spawning the queue against an empty grid and then writing the real
    grid underneath it, so on any tall position the current piece ends up buried
    in a stack that was not there when it spawned — while the engine, which
    handed us that position, is plainly still playing from it. Lifting is the
    only reconstruction consistent with both.

    `require_clear` mirrors the engine's gate, and is relaxed on a resync where
    we have no record of what the previous lock did. Note the gated path is
    close to unreachable in practice: a clear drops the stack by at least a row,
    which was enough to free the spawn in every one of 4,000 generated tall
    positions and five self-played games. It is implemented for fidelity with
    the engine's rule, not because it is load-bearing.
    """
    piece = board.current
    if piece is None or not overlaps_stack(board, piece):
        return False
    if require_clear and not (
        board.lock_metadata and board.lock_metadata[-1].lines_cleared > 0
    ):
        return False
    row = piece.row
    while row > -BOARD_ROWS:
        row -= 1
        candidate = PieceState(piece.piece, piece.rot, row, piece.col)
        if not overlaps_stack(board, candidate):
            board.current = candidate
            board._overlap_exempt = set()
            return True
    return False


def matching_locks(board: Board, location: dict, *, include_soft_drop: bool) -> list:
    """Every enumerated lock that lands where a TBP location says."""
    piece, rot, row, col = from_location(location)
    return [
        lock
        for lock in cached_legal_locks(
            board,
            allow_hold=True,
            handling=DEFAULT_HANDLING,
            include_soft_drop=include_soft_drop,
        )
        if lock.piece == piece
        and lock.final_rot == rot
        and lock.final_row == row
        and lock.final_col == col
    ]


def resolve(board: Board, location: dict):
    """The enumerated lock matching a TBP location, or None.

    Matching against what the engine enumerated — rather than constructing a
    lock from the numbers — is what turns a convention mismatch into a visible
    refusal instead of a piece placed one cell off for the rest of the game.

    Two things make this harder than looking up a coordinate.

    **The search runs on hard-drop placements only.** That is a safe subset to
    *suggest* from and not a safe subset to *reconcile* against: the frontend
    enumerates soft drops, and it reports the lock that actually happened rather
    than the one that was asked for, so a piece whose lock delay expired part
    way through its sequence can settle in a tuck no hard drop reaches. The
    expensive enumeration is worth running on the one message per piece that
    needs it, once the cheap one has come up empty.

    **TBP carries no hold flag**, so whether the move held is inferred from the
    piece letter. Every enumeration is searched for a lock agreeing with that
    inference *before* any is allowed to disagree with it — the order matters,
    because taking a hard-drop lock with the wrong `used_hold` over a soft-drop
    lock with the right one puts the wrong piece in our hold slot, and from
    there we simulate a different piece every turn while the grid still looks
    plausible. A stack that drifts a few rows taller than the engine's, with the
    placed-cell count still agreeing, is what that looks like from outside.
    """
    used_hold = board.current is not None and board.current.piece != str(
        location["type"]
    )
    enumerations = {
        soft: matching_locks(board, location, include_soft_drop=soft)
        for soft in (False, True)
    }
    for soft in (False, True):
        for lock in enumerations[soft]:
            if lock.used_hold == used_hold:
                if soft:
                    # Worth one line each time: it is the difference between
                    # "our model drifted" and "the frontend played a tuck we
                    # cannot suggest", and the two have different fixes.
                    print(
                        f"reproduced {location} only via the soft-drop enumeration",
                        file=sys.stderr,
                        flush=True,
                    )
                return lock
    for soft in (False, True):
        if enumerations[soft]:
            # Reachable, but only by disagreeing about the hold. That is correct
            # exactly when the current and held pieces are the same letter, and
            # a silent guess otherwise, so say which one this was.
            print(
                f"resolving {location} needed used_hold={not used_hold}, not the "
                f"inferred {used_hold} (current={board.current and board.current.piece}, "
                f"hold={board.hold})",
                file=sys.stderr,
                flush=True,
            )
            return enumerations[soft][0]
    return None


def report_unreproducible(board: Board, location: dict) -> None:
    """Say on stderr that our model can no longer follow the game.

    Both enumerations are reported, because they distinguish the causes: a
    placement the soft-drop search does find is a tuck we simply cannot suggest,
    while one neither finds means the piece we are searching from is not where
    the engine's is. The board goes out too — this refusal is what ends the
    match, so the harness's own dump is the same moment, and the two side by
    side say *what* drifted rather than merely that something did.
    """
    piece, rot, row, col = from_location(location)
    reachable = {
        soft: sorted(
            (lock.final_row, lock.final_col)
            for lock in cached_legal_locks(
                board,
                allow_hold=True,
                handling=DEFAULT_HANDLING,
                include_soft_drop=soft,
            )
            if lock.piece == piece and lock.final_rot == rot
        )
        for soft in (False, True)
    }
    print(
        f"cannot reproduce played {piece} rot{rot} row{row} col{col} "
        f"(from {location}); hard-drop reachable {reachable[False][:12]}; "
        f"soft-drop reachable {reachable[True][:12]}; "
        f"our heights {[col_height(board.grid, c) for c in range(BOARD_COLS)]}; "
        f"our hold={board.hold}; "
        f"our current={board.current and (board.current.piece, board.current.row)}; "
        f"our queue={list(board._queue)[:6]}",
        file=sys.stderr,
    )
    top = min(
        (r for r in range(BOARD_ROWS) if any(board.grid[r])), default=BOARD_ROWS - 20
    )
    for grid_row in range(max(0, top - 2), BOARD_ROWS):
        cells = "".join(board.grid[grid_row][c] or "." for c in range(BOARD_COLS))
        print(f"  ours {grid_row}: {cells}", file=sys.stderr)
    sys.stderr.flush()


def advance(board: Board, move: dict):
    """The board and lock after the frontend's move, or None if we cannot follow.

    Resigning silently here would look like a weak bot rather than a broken one,
    so a refusal is always reported.

    The lift on the way out is ungated, unlike the engine's own rule, and the
    argument for that is worth stating. The engine clutches only after a line
    clear and otherwise tops out — but a `play` message is itself evidence that
    its spawn succeeded, and our record of whether the previous lock cleared is
    exactly the thing that may already be wrong. Lifting is therefore free in
    the case where the engine really did top out (the match ends, and a
    suggestion for a dead board costs nothing) and correct in the case where it
    clutched. Leaving the piece buried is wrong in the second case and stays
    wrong for the rest of the game: it is boxed in, so it enumerates only the
    few placements that rest on the tallest columns, and every one the engine
    plays lower down reads as unreachable.
    """
    lock = resolve(board, move["location"])
    if lock is None:
        report_unreproducible(board, move["location"])
        return None
    advanced = lock.board
    clutch_lift(advanced, require_clear=False)
    return advanced, lock


def stack_cells(grid: list[list[str]]) -> int:
    """Filled cells that are not garbage.

    Garbage rises and falls outside the protocol, but minos only arrive by a
    lock the bot was told about — so this count is the same in our model and the
    frontend's unless one of them has genuinely lost track.
    """
    return sum(1 for row in grid for cell in row if cell and cell != "G")


def _occupancy(grid: list[list[str]]) -> list[tuple[bool, ...]]:
    return [tuple(bool(cell) for cell in row) for row in grid]


def garbage_shift(ours: Board, theirs: Board) -> int | None:
    """How many rows of garbage explain the difference, or None if nothing does.

    Garbage is inserted at the bottom, so a board that only gained garbage is
    our board slid up by some ``k`` with ``k`` fresh rows underneath. Finding a
    ``k`` that reproduces every row above the new garbage is a much stronger
    agreement check than counting cells: a queue that has drifted places
    different pieces, which changes the shape while leaving the count exactly
    right, so the count alone reports no problem at all.
    """
    mine, yours = _occupancy(ours.grid), _occupancy(theirs.grid)
    for shift in range(BOARD_ROWS):
        # Two conditions besides the rows lining up, without which a large shift
        # is nearly vacuous: it compares fewer and fewer rows, so on a mostly
        # empty board some offset always "matches". Rows pushed off the top are
        # lost, so a real shift only happens when ours were empty up there; and
        # every row that appeared underneath has to actually be garbage.
        if any(any(mine[row]) for row in range(shift)):
            continue
        if not all(
            GARBAGE_GLYPH in theirs.grid[BOARD_ROWS - 1 - offset]
            for offset in range(shift)
        ):
            continue
        if all(yours[row] == mine[row + shift] for row in range(BOARD_ROWS - shift)):
            return shift
    return None


def report_divergence(ours: Board, theirs: Board) -> None:
    """Say on stderr when a resync contradicts the board we were carrying.

    A `start` mid-game means garbage arrived, which changes the board in ways
    the protocol cannot express — but only by pushing our rows up. If no such
    shift reproduces the position, our model had already drifted, and every
    suggestion since was about a board that does not exist. That is worth one
    loud line: it is otherwise indistinguishable from the bot playing badly.
    """
    if garbage_shift(ours, theirs) is not None:
        return
    print(
        f"desync at resync: no garbage shift reproduces the frontend's board. "
        f"our placed cells {stack_cells(ours.grid)} theirs {stack_cells(theirs.grid)}; "
        f"our heights {[col_height(ours.grid, c) for c in range(BOARD_COLS)]}; "
        f"theirs {[col_height(theirs.grid, c) for c in range(BOARD_COLS)]}; "
        f"our hold={ours.hold} theirs={theirs.hold}",
        file=sys.stderr,
        flush=True,
    )


def choose_efficiency(board: Board, depth: int, width: int):
    """Fewest pieces, keypresses and frames per line, with no line goal.

    This is `beam_search_40l_any` with its 40-line terms removed. Those terms
    dominate its ranking and saturate once there is no goal to race to, which
    would leave the search choosing almost arbitrarily.

    This is a *measured* baseline — 49 pieces to Cold Clear 2's 30, one line of
    attack to its seven — so the comparison depends on it not moving. Change it
    and the A/B measures two things at once.
    """
    beam = [(board, 0, 0, 0, None)]
    for _ in range(depth):
        candidates = []
        for state, pieces, kappa, frames, first in beam:
            for lock in cached_legal_locks(
                state, allow_hold=True, handling=DEFAULT_HANDLING
            ):
                first_lock = first or lock
                next_pieces = pieces + 1
                next_kappa = kappa + lock.kappa
                next_frames = frames + lock.frames
                score = (
                    lock.lines_cleared * 1_500
                    - next_pieces * 80
                    - next_kappa * 6
                    - next_frames * 0.8
                    + eval_sprint_any_clear(lock.new_grid)
                )
                candidates.append(
                    (score, lock.board, next_pieces, next_kappa, next_frames, first_lock)
                )
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = [(b, p, k, f, first) for _, b, p, k, f, first in candidates[:width]]
    return beam[0][4] if beam and beam[0][4] is not None else None


# What one point of sent garbage is worth against the board-quality scale of
# `ValueWeights`, whose penalties run in the low hundreds per bad cell. At 260 a
# quad (4) outweighs the extra height and bumpiness that stacking nine rows deep
# for it costs, while a single (0) buys nothing at all — which is the whole
# difference from the efficiency objective.
ATTACK_SENT = 260.0
# Per cell resting over a garbage row's hole column. Priced above a cavity
# (-173) because this debt has to be paid before *any* of the garbage below it
# can leave, and unpaid it is what tops the board out.
DIG_DEBT = 110.0
# Per garbage row still on the board. Height already penalises these; this is
# the extra pressure that makes clearing them beat clearing clean rows.
GARBAGE_ROW = 60.0
# Per point of surge charge a live back-to-back streak is holding.
SURGE_CHARGE = 45.0
# Efficiency terms, kept as a tiebreak rather than a driver: they are an order
# of magnitude below the attack term, so they only separate placements the
# attack objective is indifferent between.
PIECE_COST = 8.0
KAPPA_COST = 1.5
FRAME_COST = 0.25

ATTACK_WEIGHTS = ValueWeights()


@dataclass(frozen=True)
class AttackState:
    """Everything outside the grid that the attack objective reads.

    Only the counters, for now. It is a type rather than a bare `Counters` so
    that the `suggest` path has one thing to thread through and the server can
    grow — incoming garbage, the ramping multiplier — without re-plumbing.
    """

    counters: Counters = Counters()

    def after(
        self,
        *,
        lines: int,
        spin: str,
        piece: str,
        perfect_clear: bool = False,
    ) -> "AttackState":
        counters, _ = self.counters.apply_lock(lines, spin, perfect_clear, LEAGUE)
        return AttackState(counters=counters)


def state_from_start(payload: dict) -> AttackState:
    """The counters a TBP ``start`` describes.

    `efficiency` ignores these fields entirely; the attack objective cannot,
    since the same quad is worth 4 or 5 depending on them.
    """
    return AttackState(
        counters=Counters.from_tbp(
            int(payload.get("combo", 0)),
            bool(payload.get("back_to_back", False)),
        )
    )


def _lock_attack(lock, counters: Counters, garbage_before: int) -> tuple[Counters, int]:
    """The counters after a lock and the garbage it sends.

    Garbage rows cleared are read as the difference in garbage rows across the
    lock: they only ever leave by being cleared, so the subtraction is exact and
    costs one pass over the new grid rather than a second simulation.

    Read off `lock.board.grid` and not `lock.new_grid`. The latter is the
    planner's `Grid`, which `grid_from_board_grid` has already collapsed to
    booleans -- so every garbage glyph is gone and this would score every board
    as having no garbage on it, silently.
    """
    metadata = lock.board.lock_metadata[-1]
    garbage_after = garbage_row_count(lock.board.grid)
    return attack_of_lock(
        counters,
        lines=lock.lines_cleared,
        spin=spin_of_kind(metadata.spin_kind),
        piece=lock.piece,
        garbage_cleared=max(garbage_before - garbage_after, 0),
        perfect_clear=metadata.all_clear,
        opts=LEAGUE,
    )


def choose_attack(board: Board, depth: int, width: int, state: AttackState):
    """Play for damage: attack sent first, digging second, speed as a tiebreak.

    The beam carries the combo and back-to-back counters alongside the board, so
    a line the search would otherwise call free — a double that breaks a streak
    — is priced at what it actually costs.
    """
    beam = [(board, state.counters, 0, 0, 0, 0, None)]
    for _ in range(depth):
        candidates = []
        for node in beam:
            position, counters, sent, pieces, kappa, frames, first = node
            garbage_before = garbage_row_count(position.grid)
            for lock in cached_legal_locks(
                position, allow_hold=True, handling=DEFAULT_HANDLING
            ):
                next_counters, gained = _lock_attack(lock, counters, garbage_before)
                next_sent = sent + gained
                next_pieces = pieces + 1
                next_kappa = kappa + lock.kappa
                next_frames = frames + lock.frames
                # Board quality reads the planner's boolean grid; the garbage
                # terms need the glyphs, which only `lock.board.grid` still has.
                glyphs = lock.board.grid
                score = (
                    ATTACK_SENT * next_sent
                    + state_value(
                        lock.new_grid,
                        weights=ATTACK_WEIGHTS,
                        b2b_active=next_counters.b2b >= 0,
                    )
                    - DIG_DEBT * garbage_cover_depth(glyphs)
                    - GARBAGE_ROW * garbage_row_count(glyphs)
                    + SURGE_CHARGE * surge_power(next_counters.b2b, LEAGUE)
                    - PIECE_COST * next_pieces
                    - KAPPA_COST * next_kappa
                    - FRAME_COST * next_frames
                )
                candidates.append(
                    (
                        score,
                        lock.board,
                        next_counters,
                        next_sent,
                        next_pieces,
                        next_kappa,
                        next_frames,
                        first or lock,
                    )
                )
        if not candidates:
            break
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = [item[1:] for item in candidates[:width]]
    return beam[0][6] if beam and beam[0][6] is not None else None


def emit(message: dict) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="efficiency", choices=list(VARIANTS))
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--width", type=int, default=80)
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()

    emit(
        {
            "type": "info",
            "name": f"ttr-40l-{args.variant}",
            "version": "0.2.0",
            "author": "eggoil166",
            "features": [],
        }
    )

    board: Board | None = None
    state = AttackState()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = message.get("type")

        if kind == "rules":
            emit({"type": "ready"})
        elif kind == "start":
            fresh = board_from_start(message)
            if board is not None:
                report_divergence(board, fresh)
            board = fresh
            state = state_from_start(message)
        elif kind == "stop":
            board = None
            state = AttackState()
        elif kind == "new_piece":
            if board is not None:
                board._queue.append(str(message["piece"]))
        elif kind == "play":
            if board is not None:
                move = message["move"]
                advanced = advance(board, move)
                if advanced is None:
                    board = None
                else:
                    board, lock = advanced
                    # The spin comes from the frontend's ruling, not ours: spins
                    # are a rules question, and the seat we are playing is scored
                    # by its answer rather than by a second opinion.
                    state = state.after(
                        lines=lock.lines_cleared,
                        spin=str(move.get("spin", "none")),
                        piece=lock.piece,
                        perfect_clear=lock.board.lock_metadata[-1].all_clear,
                    )
        elif kind == "suggest":
            if board is None:
                emit({"type": "suggestion", "moves": []})
                continue
            if args.variant == "attack":
                lock = choose_attack(board, args.depth, args.width, state)
            else:
                lock = choose_efficiency(board, args.depth, args.width)
            if lock is None:
                emit({"type": "suggestion", "moves": []})
                continue
            emit(
                {
                    "type": "suggestion",
                    "moves": [
                        {
                            "location": to_location(
                                lock.piece, lock.final_rot, lock.final_row, lock.final_col
                            ),
                            "spin": spin_of_kind(lock.board.lock_metadata[-1].spin_kind),
                        }
                    ],
                }
            )
        elif kind == "quit":
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
