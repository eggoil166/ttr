from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

from .replay import Replay, load_ttr, summary
from .simulator import FrameState, ReplaySimulator, simulate


def get_key() -> str:
    if os.name == "nt":
        import msvcrt

        key = msvcrt.getwch()
        if key in ("\x00", "\xe0"):
            key += msvcrt.getwch()
        return key

    import termios
    import tty

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def clear_screen() -> None:
    print("\033[2J\033[H", end="")


def format_events(state: FrameState) -> str:
    if not state.events:
        return "-"
    return ", ".join(f"{event.subframe:g} {event.type} {event.key}" for event in state.events)


def format_frame(replay: Replay, state: FrameState, rows: int) -> str:
    board = state.board
    held = " ".join(sorted(getattr(board, "_viewer_held", ()))) or "-"
    current = "-"
    if board.current is not None:
        current = (
            f"{board.current.piece} r={board.current.rot} "
            f"row={board.current.row} col={board.current.col}"
        )
    return "\n".join((
        summary(replay),
        "",
        f"Frame {state.frame}/{replay.total_frames}",
        f"Pieces {board.pieces_placed}/{replay.pieces_placed}  "
        f"Lines {board.lines_cleared}/{replay.lines_cleared}",
        f"Current {current}  Hold {board.hold or '-'}  Held keys {held}",
        f"Events: {format_events(state)}",
        "",
        board.render(rows=rows),
        "",
        "Press any key for next frame. Press q to quit.",
    ))


def interactive_replay(path: str, rows: int) -> int:
    replay = load_ttr(path)
    simulator = ReplaySimulator(replay)
    state = simulator.step()
    if state is None:
        print("Replay has no frames.")
        return 1

    while state is not None:
        setattr(state.board, "_viewer_held", simulator.held)
        clear_screen()
        print(format_frame(replay, state, rows))
        key = get_key()
        if key.lower() == "q":
            return 0
        state = simulator.step()

    clear_screen()
    board = simulator.board
    print(summary(replay))
    print()
    print(f"Finished: {board.pieces_placed} pieces, {board.lines_cleared} lines")
    print(board.render(rows=rows))
    return 0


def verify(path: str) -> int:
    replay = load_ttr(path)
    board = simulate(replay)
    simulated_clears = Counter(cleared for *_, cleared in board.lock_history)
    print(summary(replay))
    print()
    print(f"Simulated: {board.pieces_placed} pieces, {board.lines_cleared} lines")
    print(f"Expected:  {replay.pieces_placed} pieces, {replay.lines_cleared} lines")
    if replay.clear_stats:
        print(
            "Expected clears: "
            f"single={replay.clear_stats.get('singles', 0)} "
            f"double={replay.clear_stats.get('doubles', 0)} "
            f"triple={replay.clear_stats.get('triples', 0)} "
            f"quad={replay.clear_stats.get('quads', 0)} "
            f"allclear={replay.clear_stats.get('allclear', 0)}"
        )
        print(
            "Simulated clears: "
            f"single={simulated_clears[1]} "
            f"double={simulated_clears[2]} "
            f"triple={simulated_clears[3]} "
            f"quad={simulated_clears[4]}"
        )
    return 0 if (
        board.pieces_placed == replay.pieces_placed
        and board.lines_cleared == replay.lines_cleared
    ) else 1


def placements(path: str) -> int:
    replay = load_ttr(path)
    board = simulate(replay)
    for index, (piece, rot, row, col, cleared) in enumerate(board.lock_history, start=1):
        print(f"{index:03d} {piece} r={rot} row={row} col={col} clear={cleared}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TETR.IO .ttr replay inspector")
    parser.add_argument("file", help="Path to a .ttr replay file")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="simulate the full replay and compare against recorded totals",
    )
    parser.add_argument(
        "--placements",
        action="store_true",
        help="print reconstructed placements instead of opening the frame viewer",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="open the keypress-per-frame text viewer",
    )
    parser.add_argument(
        "--tui",
        action="store_true",
        help="open the Textual replay viewer with optimal-placement hints",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=40,
        help="board rows to render in the terminal viewer; default shows the full buffer",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.verify:
        return verify(args.file)
    if args.placements:
        return placements(args.file)
    if args.tui:
        from .tui import run_tui

        return run_tui(args.file, max(1, min(args.rows, 40)))
    if args.play:
        return interactive_replay(args.file, max(1, min(args.rows, 40)))
    return verify(args.file)


if __name__ == "__main__":
    raise SystemExit(main())
