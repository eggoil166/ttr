from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

from .prng import generate_sequence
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


def play_seed(args: argparse.Namespace) -> int:
    from .agent.cost import HandlingProfile
    from .agent.sprint import SprintSession

    handling = HandlingProfile(
        arr=args.arr,
        das=args.das,
        dcd=args.dcd,
        sdf=args.sdf,
        keypress_frames=args.keypress_frames,
    )
    queue = generate_sequence(args.seed, args.queue_len)
    session = SprintSession(
        queue,
        well_col=args.well_col,
        mode=args.agent_mode,
        beam_depth=args.beam_depth,
        beam_width=args.beam_width,
        allow_hold=not args.no_hold,
        handling=handling,
    )
    result = session.run(max_pieces=args.max_pieces, astar_budget=args.astar_budget)
    hold = "off" if args.no_hold else "on"
    print(
        f"Seed {args.seed}  mode={args.agent_mode}  hold={hold}  "
        f"depth={args.beam_depth}  width={args.beam_width}  "
        f"ARR={handling.arr:g} DAS={handling.das:g} DCD={handling.dcd} SDF={handling.sdf}"
    )
    print(
        f"Completed {int(result.completed)}  lines={result.lines_cleared}  "
        f"pieces={result.pieces_placed}  kappa={result.total_kappa}  "
        f"frames={result.total_frames}"
    )
    print("idx,piece,rot,row,col,clear,total_lines,hold,kappa,frames,inputs")
    for index, record in enumerate(result.records, start=1):
        inputs = " ".join(record.inputs)
        print(
            f"{index:03d},{record.piece},{record.final_rot},{record.final_row},"
            f"{record.final_col},{record.lines_cleared},{record.total_lines},"
            f"{int(record.used_hold)},{record.kappa},{record.frames},{inputs}"
        )
    return 0 if result.records else 1


def interactive_seed_play(args: argparse.Namespace) -> int:
    from .agent.cost import HandlingProfile
    from .tui import run_seed_tui

    handling = HandlingProfile(
        arr=args.arr,
        das=args.das,
        dcd=args.dcd,
        sdf=args.sdf,
        keypress_frames=args.keypress_frames,
    )
    return run_seed_tui(
        args.seed,
        rows=max(1, min(args.rows, 40)),
        queue_len=args.queue_len,
        max_pieces=args.max_pieces,
        well_col=args.well_col,
        agent_mode=args.agent_mode,
        beam_depth=args.beam_depth,
        beam_width=args.beam_width,
        astar_budget=args.astar_budget,
        allow_hold=not args.no_hold,
        handling=handling,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TETR.IO .ttr replay inspector")
    parser.add_argument("file", nargs="?", help="Path to a .ttr replay file")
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
        help="board rows to render in --play and --seed viewer modes; default shows the full buffer",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="generate a TETR.IO queue from this seed and open the agent frame viewer",
    )
    parser.add_argument(
        "--agent-mode",
        choices=("any", "quad"),
        default="any",
        help="seed-play agent policy; default allows any line-clear size",
    )
    parser.add_argument(
        "--beam-depth",
        type=int,
        default=1,
        help="beam-search lookahead depth for seed play",
    )
    parser.add_argument(
        "--beam-width",
        type=int,
        default=40,
        help="beam-search width for seed play",
    )
    parser.add_argument(
        "--astar-budget",
        type=int,
        default=2000,
        help="A* expansion budget when --agent-mode quad is used",
    )
    parser.add_argument(
        "--max-pieces",
        type=int,
        default=260,
        help="maximum pieces to place during seed play",
    )
    parser.add_argument(
        "--queue-len",
        type=int,
        default=360,
        help="number of generated queue pieces available to the agent",
    )
    parser.add_argument(
        "--well-col",
        type=int,
        default=9,
        help="well column for quad-stack seed play",
    )
    parser.add_argument(
        "--no-hold",
        action="store_true",
        help="disable hold during seed play",
    )
    parser.add_argument(
        "--arr",
        type=float,
        default=0,
        help="bot ARR handling for seed play; default 0",
    )
    parser.add_argument(
        "--das",
        type=float,
        default=4.6,
        help="bot DAS handling for seed play; default 4.6",
    )
    parser.add_argument(
        "--dcd",
        type=int,
        default=0,
        help="bot DCD handling for seed play; default 0",
    )
    parser.add_argument(
        "--sdf",
        type=int,
        default=41,
        help="bot SDF handling for seed play; default 41",
    )
    parser.add_argument(
        "--keypress-frames",
        type=int,
        default=1,
        help="frames charged for tap inputs in seed play; default 1",
    )
    parser.add_argument(
        "--seed-placements",
        action="store_true",
        help="with --seed, print placements instead of opening the frame viewer",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.seed is not None:
        if args.seed_placements:
            return play_seed(args)
        return interactive_seed_play(args)
    if args.file is None:
        print("error: provide a replay file or --seed SEED", file=sys.stderr)
        return 2
    if args.verify:
        return verify(args.file)
    if args.placements:
        return placements(args.file)
    if args.tui:
        from .tui import run_tui

        return run_tui(args.file)
    if args.play:
        return interactive_replay(args.file, max(1, min(args.rows, 40)))
    return verify(args.file)


if __name__ == "__main__":
    raise SystemExit(main())
