"""The 40L agent as a Tetris Bot Protocol server.

Speaks newline-delimited JSON on stdin/stdout so the agent can take a seat in
any TBP frontend — in particular the versus harness in `ttrvs`, opposite Cold
Clear.

    py -3 tbp_forty_l.py [--variant efficiency] [--depth 2] [--width 80]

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
"""

from __future__ import annotations

import argparse
import json
import sys

from ttr.agent.cost import DEFAULT_HANDLING
from ttr.agent.heuristic import eval_sprint_any_clear
from ttr.agent.input_planner import cached_legal_locks
from ttr.board import BOARD_COLS, BOARD_ROWS, CELLS, Board

ORIENTATIONS = ("north", "east", "south", "west")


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
    return board


def resolve(board: Board, location: dict):
    """The enumerated lock matching a TBP location, or None.

    Matching against what the engine enumerated — rather than constructing a
    lock from the numbers — is what turns a convention mismatch into a visible
    refusal instead of a piece placed one cell off for the rest of the game.
    """
    piece, rot, row, col = from_location(location)
    used_hold = board.current is not None and board.current.piece != piece
    candidates = [
        lock
        for lock in cached_legal_locks(board, allow_hold=True, handling=DEFAULT_HANDLING)
        if lock.piece == piece
        and lock.final_rot == rot
        and lock.final_row == row
        and lock.final_col == col
    ]
    if not candidates:
        return None
    for lock in candidates:
        if lock.used_hold == used_hold:
            return lock
    return candidates[0]


def choose_efficiency(board: Board, depth: int, width: int):
    """Fewest pieces, keypresses and frames per line, with no line goal.

    This is `beam_search_40l_any` with its 40-line terms removed. Those terms
    dominate its ranking and saturate once there is no goal to race to, which
    would leave the search choosing almost arbitrarily.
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


def emit(message: dict) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="efficiency", choices=["efficiency"])
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--width", type=int, default=80)
    args = parser.parse_args()

    emit(
        {
            "type": "info",
            "name": f"ttr-40l-{args.variant}",
            "version": "0.1.0",
            "author": "eggoil166",
            "features": [],
        }
    )

    board: Board | None = None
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
            board = board_from_start(message)
        elif kind == "stop":
            board = None
        elif kind == "new_piece":
            if board is not None:
                board._queue.append(str(message["piece"]))
        elif kind == "play":
            if board is not None:
                location = message["move"]["location"]
                lock = resolve(board, location)
                if lock is None:
                    # The frontend played something we cannot reproduce, so our
                    # model is now wrong. Say so on stderr — resigning silently
                    # looks like a weak bot rather than a broken one.
                    piece, rot, row, col = from_location(location)
                    reachable = sorted(
                        (l.final_row, l.final_col)
                        for l in cached_legal_locks(
                            board, allow_hold=True, handling=DEFAULT_HANDLING
                        )
                        if l.piece == piece and l.final_rot == rot
                    )
                    print(
                        f"cannot reproduce played {piece} rot{rot} row{row} col{col} "
                        f"(from {location}); reachable for that piece/rot: {reachable[:12]}",
                        file=sys.stderr,
                        flush=True,
                    )
                    board = None
                else:
                    board = lock.board
        elif kind == "suggest":
            if board is None:
                emit({"type": "suggestion", "moves": []})
                continue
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
                            "spin": "none",
                        }
                    ],
                }
            )
        elif kind == "quit":
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
