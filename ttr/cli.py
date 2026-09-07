from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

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


def _blitz_handling_from_args(args: argparse.Namespace):
    from .agent.cost import HandlingProfile

    return HandlingProfile(
        arr=args.arr,
        das=args.das,
        dcd=args.dcd,
        sdf=args.sdf,
        keypress_frames=args.keypress_frames,
    )


def _blitz_config_from_args(args: argparse.Namespace, handling):
    from .agent.blitz import DEFAULT_RUST_PC_SIGNATURES, BlitzBotConfig

    return BlitzBotConfig(
        preview_pieces=args.blitz_preview_pieces,
        pc_nodes=args.blitz_pc_nodes,
        pc_family_prefix_locks=args.blitz_family_prefix_locks,
        macro_pc=args.blitz_macro_pc,
        macro_max_locks=args.blitz_macro_max_locks,
        macro_candidate_limit=args.blitz_macro_candidate_limit,
        macro_max_states=args.blitz_macro_max_states,
        macro_min_probability=args.blitz_macro_min_probability,
        macro_phase_routes=not args.blitz_macro_no_phase_routes,
        macro_tail_limit=(
            None if args.blitz_macro_tail_limit <= 0 else args.blitz_macro_tail_limit
        ),
        macro_loop_weight=args.blitz_macro_loop_weight,
        macro_loop_tail_limit=(
            None
            if args.blitz_macro_loop_tail_limit <= 0
            else args.blitz_macro_loop_tail_limit
        ),
        macro_commit_route=args.blitz_macro_commit_route,
        rust_pc=args.blitz_rust_pc,
        rust_pc_max_locks=args.blitz_rust_pc_max_locks,
        rust_pc_max_lines=args.blitz_rust_pc_max_lines,
        rust_pc_tail_limit=args.blitz_rust_pc_tail_limit,
        rust_pc_candidate_limit=args.blitz_rust_pc_candidate_limit,
        rust_pc_max_states=args.blitz_rust_pc_max_states,
        rust_pc_min_probability=args.blitz_rust_pc_min_probability,
        rust_pc_allow_exhausted=not args.blitz_rust_pc_no_exhausted,
        rust_pc_signatures=args.blitz_rust_pc_signatures or DEFAULT_RUST_PC_SIGNATURES,
        rust_bridge_pc=args.blitz_rust_bridge_pc,
        rust_bridge_unseen_length=args.blitz_rust_bridge_unseen_length,
        rust_bridge_tail_limit=(
            None
            if args.blitz_rust_bridge_tail_limit <= 0
            else args.blitz_rust_bridge_tail_limit
        ),
        rust_bridge_first_candidate_limit=args.blitz_rust_bridge_first_candidate_limit,
        rust_bridge_max_locks=args.blitz_rust_bridge_max_locks,
        rust_bridge_beam_width=args.blitz_rust_bridge_beam_width,
        rust_bridge_candidate_limit=args.blitz_rust_bridge_candidate_limit,
        rust_bridge_check_limit=args.blitz_rust_bridge_check_limit,
        rust_bridge_check_min_depth=args.blitz_rust_bridge_check_min_depth,
        rust_bridge_pc_max_locks=args.blitz_rust_bridge_pc_max_locks,
        rust_bridge_pc_max_lines=args.blitz_rust_bridge_pc_max_lines,
        rust_bridge_min_probability=args.blitz_rust_bridge_min_probability,
        symbolic_pc=args.blitz_symbolic_pc,
        symbolic_shape_pc=args.blitz_symbolic_shape_pc,
        symbolic_max_locks=args.blitz_symbolic_max_locks,
        symbolic_candidate_limit=args.blitz_symbolic_candidate_limit,
        symbolic_max_states=args.blitz_symbolic_max_states,
        symbolic_min_probability=args.blitz_symbolic_min_probability,
        symbolic_soft_drop=args.blitz_symbolic_soft_drop,
        adaptive_pc=args.blitz_adaptive_pc,
        adaptive_tree=args.blitz_adaptive_tree,
        adaptive_unseen_length=args.blitz_adaptive_unseen_length,
        adaptive_max_locks=args.blitz_adaptive_max_locks,
        adaptive_tree_depth=args.blitz_adaptive_tree_depth,
        adaptive_candidate_limit=args.blitz_adaptive_candidate_limit,
        adaptive_continuation_limit=(
            None
            if args.blitz_adaptive_continuation_limit <= 0
            else args.blitz_adaptive_continuation_limit
        ),
        adaptive_min_probability=args.blitz_adaptive_min_probability,
        adaptive_tree_min_probability=args.blitz_adaptive_tree_min_probability,
        adaptive_tree_intermediate=args.blitz_adaptive_tree_intermediate,
        geometric_pc=not args.blitz_no_geometric_pc,
        geometric_max_locks=args.blitz_geometric_max_locks,
        geometric_candidate_limit=args.blitz_geometric_candidate_limit,
        geometric_tail_limit=(
            None
            if args.blitz_geometric_tail_limit <= 0
            else args.blitz_geometric_tail_limit
        ),
        geometric_min_probability=args.blitz_geometric_min_probability,
        geometric_max_states=args.blitz_geometric_max_states,
        fallback_depth=args.beam_depth,
        fallback_width=args.beam_width,
        fast_fallback=not args.blitz_slow_fallback,
        allow_hold=not args.no_hold,
        handling=handling,
    )


def _load_blitz_routes_from_args(args: argparse.Namespace, handling):
    from .agent.blitz import (
        audit_replay_pc_opportunities,
        load_pc_routes_json,
        pc_routes_from_replay,
    )

    pc_routes = ()
    recorded_route_count = 0
    oracle_routes = []
    oracle_route_reports = []
    route_replay = None
    if args.blitz_route_replay:
        route_replay = load_ttr(args.blitz_route_replay)
        pc_routes = pc_routes_from_replay(route_replay, name_prefix="loaded-pc")
        recorded_route_count = len(pc_routes)
    if args.blitz_route_dir:
        route_dir = Path(args.blitz_route_dir)
        route_dir_routes = []
        for route_path in sorted(route_dir.glob("*.ttr")):
            route_replay_for_path = load_ttr(str(route_path))
            route_dir_routes.extend(
                pc_routes_from_replay(
                    route_replay_for_path,
                    name_prefix=route_path.stem,
                )
            )
        pc_routes = tuple(route_dir_routes) + pc_routes
        recorded_route_count = len(pc_routes)
    if args.blitz_route_json:
        pc_routes = load_pc_routes_json(args.blitz_route_json) + pc_routes
        recorded_route_count = len(pc_routes)
    if args.blitz_oracle_transition_lock:
        if route_replay is None:
            raise ValueError("--blitz-oracle-transition-lock requires --blitz-route-replay.")
        for after_lock in args.blitz_oracle_transition_lock:
            opportunities = audit_replay_pc_opportunities(
                route_replay,
                max_locks=args.blitz_audit_max_locks,
                max_nodes=args.blitz_audit_nodes,
                start_lock=after_lock,
                end_lock=after_lock,
                max_results=1,
                allow_hold=not args.no_hold,
                handling=handling,
                include_soft_drop=args.blitz_audit_soft_drop,
            )
            if not opportunities:
                oracle_route_reports.append(
                    f"Oracle transition after lock {after_lock}: none found."
                )
                continue
            opportunity = opportunities[0]
            oracle_routes.append(opportunity.route)
            oracle_route_reports.append(
                f"Oracle transition after lock {after_lock}: "
                f"PC at {opportunity.oracle_pc_lock} "
                f"(reference {opportunity.reference_pc_lock}, "
                f"locks_saved={opportunity.locks_saved})."
            )
        pc_routes = tuple(oracle_routes) + pc_routes
    return pc_routes, recorded_route_count, oracle_routes, oracle_route_reports, route_replay


def _parse_blitz_benchmark_seeds(value: str | None) -> tuple[int, ...]:
    if not value:
        return ()
    seeds: list[int] = []
    for raw_token in value.replace(";", ",").split(","):
        token = raw_token.strip()
        if not token:
            continue
        if ".." in token:
            start, end = token.split("..", 1)
            seeds.extend(range(int(start), int(end) + 1))
        else:
            seeds.append(int(token))
    return tuple(seeds)


def _recovery_config_from_args(args: argparse.Namespace):
    """The RecoveryConfig a --blitz-recovery-benchmark run uses.

    With no flags this must be ``RecoveryConfig()`` exactly. That is not a
    stylistic preference: every recorded recovery baseline -- the 845,188 /
    785,786 pair on seeds 255808013 / 686087737, and the fingerprint
    ``probe_default_regression.py`` compares against ``ec9645d`` -- was measured
    on the bare default, and a CLI whose "no flags" run quietly differed from it
    would make all of them unreproducible from the command line.

    That is also why ``--arr/--das/--dcd/--sdf/--keypress-frames`` are NOT
    threaded in here. Those flags default to das=4.6 while RecoveryConfig
    defaults to ``DEFAULT_HANDLING`` at das=10, so forwarding them would move
    every recovery number this command prints, by default, while looking like a
    configuration nobody touched. The recovery agent runs at its own handling
    profile until it is given a flag of its own.
    """
    from .agent.blitz.opener_routes import (
        load_leftover_route_libraries,
        load_opener_route_libraries,
    )
    from .agent.blitz.recovery import RecoveryConfig

    opener_library = completion_library = None
    stage_a_library = stage_b_library = None
    if (
        args.blitz_opener_routes
        or args.blitz_opener_route_json
        or args.blitz_completion_route_json
    ):
        opener_library, completion_library = load_opener_route_libraries(
            args.blitz_opener_route_json,
            args.blitz_completion_route_json,
        )
        # The chain rides with the opener rather than behind a switch of its
        # own. Its stage-A routes are keyed at bag phase 5 -- the board the
        # opener's perfect clear makes -- so it is unreachable without one, and
        # loading it alone would spend four pieces a landing building a shape
        # nothing finishes. Measured over forty seeds it is worth +0.425 perfect
        # clears and +31% score, for +1.4s and +142 MB at startup.
        if not args.blitz_no_chain:
            stage_a_library, stage_b_library = load_leftover_route_libraries()
    return RecoveryConfig(
        allow_hold=not args.no_hold,
        opener_route_library=opener_library,
        completion_route_library=completion_library,
        chain_stage_a_library=stage_a_library,
        chain_stage_b_library=stage_b_library,
    )


def benchmark_recovery_seeds(args: argparse.Namespace) -> int:
    """Run the recovery-setup agent over seeds, optionally with the PCO opener.

    The recovery agent had no command-line entry point at all before this, so
    the committed opener route libraries could be switched on only by editing a
    script. ``--blitz-opener-routes`` is that switch, and it is off unless it is
    asked for.
    """
    from .agent.blitz import random_blitz_seeds
    from .agent.blitz.benchmark import format_recovery_report, run_recovery_benchmark

    config = _recovery_config_from_args(args)
    routes_on = config.opener_route_library is not None
    if routes_on and not config.allow_hold:
        # Both stages hold the I on piece 1. Under --no-hold the setup routes
        # that use hold die at their first target, and the hold-free ones run
        # six pieces onto a residue no completion is keyed to, so the opener is
        # not merely inert -- it is worse than off. Say so, rather than let the
        # run report a flat zero that reads like a coverage result.
        print(
            "warning: --blitz-opener-routes with --no-hold. Both committed "
            "libraries hold the I on piece 1; with hold disabled no route can "
            "complete and stage 1 spends pieces for nothing.",
            file=sys.stderr,
        )

    seeds = _parse_blitz_benchmark_seeds(args.blitz_recovery_seeds)
    if not seeds:
        seeds = random_blitz_seeds(
            args.blitz_recovery_benchmark,
            rng_seed=args.blitz_benchmark_rng_seed,
        )
    if not seeds:
        print(
            "error: --blitz-recovery-benchmark needs a positive count, "
            "or pass --blitz-recovery-seeds",
            file=sys.stderr,
        )
        return 2

    def progress(index: int, total: int, evaluation) -> None:
        if not args.blitz_recovery_progress:
            return
        print(
            f"[{index}/{total}] seed={evaluation.seed} "
            f"score={evaluation.score} pc={evaluation.pc_count} "
            f"streak={evaluation.longest_pc_streak} "
            f"pieces={evaluation.pieces_placed} "
            f"wall={evaluation.wall_seconds:.0f}s"
        )
        sys.stdout.flush()

    summary = run_recovery_benchmark(
        seeds,
        config=config,
        queue_len=args.queue_len,
        no_szo=args.blitz_no_szo,
        max_pieces=args.blitz_recovery_max_pieces,
        progress=progress,
    )
    hold = "off" if args.no_hold else "on"
    print(
        f"Recovery benchmark seeds={summary.seed_count}  hold={hold}  "
        f"no-szo={int(args.blitz_no_szo)}  "
        f"rng-seed={args.blitz_benchmark_rng_seed}  "
        f"max-pieces={args.blitz_recovery_max_pieces}  "
        f"opener-routes={int(routes_on)}"
    )
    print(format_recovery_report(summary))
    # Summed across seeds, so recovery.py's counter caveats apply verbatim:
    # route_miss_unresolvable / _defective / _gated are yes/no signals rather
    # than populations, and route_miss_setup is charged at every empty board
    # rather than once per opener -- it is 1 on seeds whose opener SUCCEEDED.
    funnel: dict[str, int] = {}
    for evaluation in summary.evaluations:
        for key, value in evaluation.pc_funnel:
            funnel[key] = funnel.get(key, 0) + value
    if funnel:
        print(f"PC funnel (summed) {dict(sorted(funnel.items()))}")
    if funnel.get("route_miss_defective"):
        # The gate, not a caveat. A defective route -- unkeyed, or with no
        # targets -- is dropped before either miss bucket is charged, so a
        # malformed library reads as a coverage gap rather than as an error,
        # and every rate computed from this run would be a false zero. Loud,
        # and a non-zero exit, because the line above is easy to skim past.
        print(
            f"error: route_miss_defective={funnel['route_miss_defective']}: the "
            "route library is malformed. No coverage rate from this run is "
            "meaningful. (The count is defective entries x lookups that saw "
            "them, so read it yes/no, not as a population.)",
            file=sys.stderr,
        )
        return 1
    return 0 if summary.seed_count else 1


def rank_blitz_rust_pc_boundary(args: argparse.Namespace) -> int:
    from .agent.blitz import DEFAULT_RUST_PC_SIGNATURES, rank_rust_pc_boundary

    try:
        current, hold, preview, bag_index = _parse_blitz_rust_boundary(
            args.blitz_rust_pc_rank
        )
        result = rank_rust_pc_boundary(
            current=current,
            hold=hold,
            preview=preview,
            bag_index=bag_index,
            initial_mask=int(args.blitz_rust_pc_mask, 0),
            max_locks=args.blitz_rust_pc_max_locks,
            max_lines=args.blitz_rust_pc_max_lines,
            tail_limit=args.blitz_rust_pc_tail_limit,
            candidate_limit=args.blitz_rust_pc_candidate_limit,
            max_states=args.blitz_rust_pc_max_states,
            signatures=args.blitz_rust_pc_signatures or DEFAULT_RUST_PC_SIGNATURES,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Rust PC rank failed: {exc}")
        return 2

    hold_text = result.hold or "-"
    print(
        f"Rust PC rank current={result.current} hold={hold_text} "
        f"preview={result.preview} bag-index={result.bag_index} "
        f"candidates={len(result.candidates)}"
    )
    print("idx,piece,rot,row,col,hold,goal_locks,goal_lines,signature,success,tested,p,states,exhausted")
    for index, candidate in enumerate(result.candidates, start=1):
        print(
            f"{index},{candidate.piece},{candidate.rot},{candidate.row},"
            f"{candidate.col},{int(candidate.used_hold)},{candidate.goal_locks},"
            f"{candidate.goal_lines},{candidate.signature},{candidate.successes},"
            f"{candidate.tested},{candidate.probability:.6f},"
            f"{candidate.states},{int(candidate.exhausted)}"
        )
    return 0


def build_blitz_rust_pc_policy(args: argparse.Namespace) -> int:
    from .agent.blitz import (
        DEFAULT_RUST_PC_SIGNATURES,
        build_sampled_rust_pc_policy,
        save_blitz_policy_json,
    )

    handling = _blitz_handling_from_args(args)
    try:
        report = build_sampled_rust_pc_policy(
            observation_limit=args.blitz_rust_policy_observations,
            rng_seed=args.blitz_rust_policy_rng_seed,
            seed_count=args.blitz_rust_policy_seed_count,
            queue_len=args.queue_len,
            no_szo=args.blitz_no_szo,
            hold_mode=args.blitz_rust_policy_hold_mode,
            max_locks=args.blitz_rust_pc_max_locks,
            max_lines=args.blitz_rust_pc_max_lines,
            tail_limit=args.blitz_rust_pc_tail_limit,
            candidate_limit=args.blitz_rust_pc_candidate_limit,
            max_states=args.blitz_rust_pc_max_states,
            signatures=args.blitz_rust_pc_signatures or DEFAULT_RUST_PC_SIGNATURES,
            min_probability=args.blitz_rust_policy_min_probability,
            allow_exhausted=args.blitz_rust_policy_allow_exhausted,
            verify_legal=not args.blitz_rust_policy_no_legal_verify,
            verification_tail_limit=args.blitz_rust_policy_verification_tails,
            verification_nodes=args.blitz_rust_policy_verification_nodes,
            verification_states=args.blitz_rust_policy_verification_states,
            allow_hold=not args.no_hold,
            handling=handling,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Rust PC policy build failed: {exc}")
        return 2
    save_blitz_policy_json(report.policy, args.blitz_rust_policy_out)
    print(
        f"Rust PC policy wrote {args.blitz_rust_policy_out}  "
        f"observations={report.observations}  "
        f"ranked={report.ranked_observations}  "
        f"entries={report.entries}  "
        f"rank-failures={report.rank_failures}  "
        f"filtered={report.filtered_candidates}  "
        f"legal-failures={report.legal_failures}  "
        f"unrealizable={report.unrealizable_candidates}"
    )
    return 0 if report.entries else 1


def _parse_blitz_rust_boundary(value: str) -> tuple[str, str | None, str, int]:
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError(
            "Rust boundary must be CURRENT,HOLD,PREVIEW,BAG_INDEX"
        )
    current, hold, preview, bag_index = parts
    if len(current) != 1 or current not in "IJLOSTZ":
        raise ValueError("current must be one tetromino letter")
    if hold in ("", "-", "none", "None"):
        parsed_hold = None
    elif len(hold) == 1 and hold in "IJLOSTZ":
        parsed_hold = hold
    else:
        raise ValueError("hold must be one tetromino letter or '-'")
    if not preview or any(piece not in "IJLOSTZ" for piece in preview):
        raise ValueError("preview must contain tetromino letters")
    return current, parsed_hold, preview, int(bag_index)


def _board_from_blitz_rust_boundary(
    current: str,
    hold: str | None,
    preview: str,
    bag_index: int,
    *,
    initial_mask: int = 0,
    mask_lines: int = 0,
) -> "Board":
    from .board import BOARD_COLS, BOARD_ROWS, Board

    if bag_index < 0:
        raise ValueError("bag index must be non-negative")
    if initial_mask < 0:
        raise ValueError("initial mask must be non-negative")
    if mask_lines < 0:
        raise ValueError("mask lines must be non-negative")
    if initial_mask and mask_lines == 0:
        mask_lines = (initial_mask.bit_length() + BOARD_COLS - 1) // BOARD_COLS
    if mask_lines > BOARD_ROWS:
        raise ValueError("mask lines exceed board height")
    if mask_lines and initial_mask >= (1 << (mask_lines * BOARD_COLS)):
        raise ValueError("initial mask does not fit in mask lines")

    board = Board([current, *preview])
    board.hold = hold
    board.hold_used = False
    board.pieces_dealt = bag_index
    for local_row in range(mask_lines):
        global_row = BOARD_ROWS - mask_lines + local_row
        for col in range(BOARD_COLS):
            if initial_mask & (1 << (local_row * BOARD_COLS + col)):
                board.grid[global_row][col] = "X"
    return board


def benchmark_blitz_seeds(args: argparse.Namespace) -> int:
    from .agent.blitz import (
        load_blitz_policy_json,
        random_blitz_seeds,
        run_blitz_benchmark,
    )

    handling = _blitz_handling_from_args(args)
    try:
        pc_routes, recorded_route_count, oracle_routes, route_reports, _route_replay = (
            _load_blitz_routes_from_args(args, handling)
        )
    except ValueError as exc:
        print(str(exc))
        return 2
    policy = (
        load_blitz_policy_json(args.blitz_policy_json)
        if args.blitz_policy_json
        else None
    )
    config = _blitz_config_from_args(args, handling)
    seeds = _parse_blitz_benchmark_seeds(args.blitz_benchmark_seeds)
    if not seeds:
        seeds = random_blitz_seeds(
            args.blitz_benchmark,
            rng_seed=args.blitz_benchmark_rng_seed,
        )

    def progress(index: int, total: int, evaluation) -> None:
        if not args.blitz_benchmark_progress:
            return
        print(
            f"[{index}/{total}] seed={evaluation.seed} "
            f"score={evaluation.score} ac={evaluation.all_clears} "
            f"pieces={evaluation.result.pieces_placed} "
            f"step-ms mean={evaluation.mean_step_ms:.1f} "
            f"p95={evaluation.p95_step_ms:.1f} "
            f"max={evaluation.max_step_ms:.1f}"
        )

    summary = run_blitz_benchmark(
        seeds,
        config=config,
        pc_routes=pc_routes,
        policy=policy,
        queue_len=args.queue_len,
        no_szo=args.blitz_no_szo,
        max_pieces=args.blitz_max_pieces,
        frame_limit=args.blitz_frame_limit,
        progress=progress,
    )
    if args.blitz_benchmark_csv:
        _write_blitz_benchmark_csv(summary.evaluations, args.blitz_benchmark_csv)

    hold = "off" if args.no_hold else "on"
    source_text = " ".join(
        f"{source}={count}"
        for source, count in summary.source_counts
    ) or "-"
    print(
        f"BLITZ benchmark seeds={summary.seed_count}  hold={hold}  "
        f"no-szo={int(args.blitz_no_szo)}  rng-seed={args.blitz_benchmark_rng_seed}  "
        f"preview={args.blitz_preview_pieces}  "
        f"geometry-pc={int(not args.blitz_no_geometric_pc)}  "
        f"rust-pc={int(args.blitz_rust_pc)}  "
        f"loaded-pc-routes={recorded_route_count}  "
        f"oracle-pc-routes={len(oracle_routes)}  "
        f"policy={int(policy is not None)}"
    )
    print(
        f"Score avg={summary.average_score:.1f}  "
        f"median={summary.median_score:.1f}  "
        f"min={summary.min_score}  max={summary.max_score}  "
        f">=target-avg={summary.count_scores_at_least(args.blitz_benchmark_target_average)}/"
        f"{summary.seed_count}  "
        f">=target-max={summary.count_scores_at_least(args.blitz_benchmark_target_max)}/"
        f"{summary.seed_count}"
    )
    print(
        f"All-clears avg={summary.average_all_clears:.2f}  "
        f"max={summary.max_all_clears}  "
        f"lines avg={summary.average_lines:.1f}  "
        f"pieces avg={summary.average_pieces:.1f}"
    )
    print(
        f"Latency step-ms mean={summary.mean_step_ms:.1f}  "
        f"p50={summary.p50_step_ms:.1f}  "
        f"p95={summary.p95_step_ms:.1f}  "
        f"max={summary.max_step_ms:.1f}  "
        f"wall-sec={summary.total_wall_seconds:.2f}"
    )
    print(f"Sources {source_text}")
    for report in route_reports:
        print(report)
    if args.blitz_benchmark_csv:
        print(f"Wrote per-seed CSV to {args.blitz_benchmark_csv}.")
    return 0 if summary.seed_count else 1


def _write_blitz_benchmark_csv(evaluations, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "seed",
                "score",
                "level",
                "lines",
                "pieces",
                "all_clears",
                "frames",
                "wall_seconds",
                "mean_step_ms",
                "p95_step_ms",
                "max_step_ms",
                "sources",
            )
        )
        for evaluation in evaluations:
            writer.writerow(
                (
                    evaluation.seed,
                    evaluation.result.score,
                    evaluation.result.level,
                    evaluation.result.lines_cleared,
                    evaluation.result.pieces_placed,
                    evaluation.result.all_clears,
                    evaluation.result.total_frames,
                    f"{evaluation.wall_seconds:.6f}",
                    f"{evaluation.mean_step_ms:.6f}",
                    f"{evaluation.p95_step_ms:.6f}",
                    f"{evaluation.max_step_ms:.6f}",
                    " ".join(
                        f"{source}:{count}"
                        for source, count in evaluation.source_counts
                    ),
                )
            )


def play_blitz_seed(args: argparse.Namespace) -> int:
    from .agent.blitz import (
        BlitzSession,
        DEFAULT_RUST_PC_SIGNATURES,
        audit_replay_pc_opportunities,
        first_replay_score_divergence,
        load_blitz_policy_json,
        load_pc_routes_json,
        pc_routes_from_replay,
        uses_inferred_level_extension,
    )

    handling = _blitz_handling_from_args(args)
    policy = (
        load_blitz_policy_json(args.blitz_policy_json)
        if args.blitz_policy_json
        else None
    )
    pc_routes = ()
    recorded_route_count = 0
    oracle_routes = []
    oracle_route_reports = []
    route_replay = None
    if args.blitz_route_replay:
        route_replay = load_ttr(args.blitz_route_replay)
        pc_routes = pc_routes_from_replay(route_replay, name_prefix="loaded-pc")
        recorded_route_count = len(pc_routes)
    if args.blitz_route_dir:
        route_dir = Path(args.blitz_route_dir)
        route_dir_routes = []
        for route_path in sorted(route_dir.glob("*.ttr")):
            route_replay_for_path = load_ttr(str(route_path))
            route_dir_routes.extend(
                pc_routes_from_replay(
                    route_replay_for_path,
                    name_prefix=route_path.stem,
                )
            )
        pc_routes = tuple(route_dir_routes) + pc_routes
        recorded_route_count = len(pc_routes)
    if args.blitz_route_json:
        pc_routes = load_pc_routes_json(args.blitz_route_json) + pc_routes
        recorded_route_count = len(pc_routes)
    if args.blitz_oracle_transition_lock:
        if route_replay is None:
            print("--blitz-oracle-transition-lock requires --blitz-route-replay.")
            return 2
        for after_lock in args.blitz_oracle_transition_lock:
            opportunities = audit_replay_pc_opportunities(
                route_replay,
                max_locks=args.blitz_audit_max_locks,
                max_nodes=args.blitz_audit_nodes,
                start_lock=after_lock,
                end_lock=after_lock,
                max_results=1,
                allow_hold=not args.no_hold,
                handling=handling,
                include_soft_drop=args.blitz_audit_soft_drop,
            )
            if not opportunities:
                oracle_route_reports.append(
                    f"Oracle transition after lock {after_lock}: none found."
                )
                continue
            opportunity = opportunities[0]
            oracle_routes.append(opportunity.route)
            oracle_route_reports.append(
                f"Oracle transition after lock {after_lock}: "
                f"PC at {opportunity.oracle_pc_lock} "
                f"(reference {opportunity.reference_pc_lock}, "
                f"locks_saved={opportunity.locks_saved})."
            )
        pc_routes = tuple(oracle_routes) + pc_routes
    session = BlitzSession(
        generate_sequence(args.blitz_seed, args.queue_len, no_szo=args.blitz_no_szo),
        preview_pieces=args.blitz_preview_pieces,
        pc_nodes=args.blitz_pc_nodes,
        pc_routes=pc_routes,
        policy=policy,
        pc_family_prefix_locks=args.blitz_family_prefix_locks,
        macro_pc=args.blitz_macro_pc,
        macro_max_locks=args.blitz_macro_max_locks,
        macro_candidate_limit=args.blitz_macro_candidate_limit,
        macro_max_states=args.blitz_macro_max_states,
        macro_min_probability=args.blitz_macro_min_probability,
        macro_phase_routes=not args.blitz_macro_no_phase_routes,
        macro_tail_limit=(
            None if args.blitz_macro_tail_limit <= 0 else args.blitz_macro_tail_limit
        ),
        macro_loop_weight=args.blitz_macro_loop_weight,
        macro_loop_tail_limit=(
            None
            if args.blitz_macro_loop_tail_limit <= 0
            else args.blitz_macro_loop_tail_limit
        ),
        macro_commit_route=args.blitz_macro_commit_route,
        rust_pc=args.blitz_rust_pc,
        rust_pc_max_locks=args.blitz_rust_pc_max_locks,
        rust_pc_max_lines=args.blitz_rust_pc_max_lines,
        rust_pc_tail_limit=args.blitz_rust_pc_tail_limit,
        rust_pc_candidate_limit=args.blitz_rust_pc_candidate_limit,
        rust_pc_max_states=args.blitz_rust_pc_max_states,
        rust_pc_min_probability=args.blitz_rust_pc_min_probability,
        rust_pc_allow_exhausted=not args.blitz_rust_pc_no_exhausted,
        rust_pc_signatures=args.blitz_rust_pc_signatures or DEFAULT_RUST_PC_SIGNATURES,
        rust_bridge_pc=args.blitz_rust_bridge_pc,
        rust_bridge_unseen_length=args.blitz_rust_bridge_unseen_length,
        rust_bridge_tail_limit=(
            None
            if args.blitz_rust_bridge_tail_limit <= 0
            else args.blitz_rust_bridge_tail_limit
        ),
        rust_bridge_first_candidate_limit=args.blitz_rust_bridge_first_candidate_limit,
        rust_bridge_max_locks=args.blitz_rust_bridge_max_locks,
        rust_bridge_beam_width=args.blitz_rust_bridge_beam_width,
        rust_bridge_candidate_limit=args.blitz_rust_bridge_candidate_limit,
        rust_bridge_check_limit=args.blitz_rust_bridge_check_limit,
        rust_bridge_check_min_depth=args.blitz_rust_bridge_check_min_depth,
        rust_bridge_pc_max_locks=args.blitz_rust_bridge_pc_max_locks,
        rust_bridge_pc_max_lines=args.blitz_rust_bridge_pc_max_lines,
        rust_bridge_min_probability=args.blitz_rust_bridge_min_probability,
        symbolic_pc=args.blitz_symbolic_pc,
        symbolic_shape_pc=args.blitz_symbolic_shape_pc,
        symbolic_max_locks=args.blitz_symbolic_max_locks,
        symbolic_candidate_limit=args.blitz_symbolic_candidate_limit,
        symbolic_max_states=args.blitz_symbolic_max_states,
        symbolic_min_probability=args.blitz_symbolic_min_probability,
        symbolic_soft_drop=args.blitz_symbolic_soft_drop,
        adaptive_pc=args.blitz_adaptive_pc,
        adaptive_tree=args.blitz_adaptive_tree,
        adaptive_unseen_length=args.blitz_adaptive_unseen_length,
        adaptive_max_locks=args.blitz_adaptive_max_locks,
        adaptive_tree_depth=args.blitz_adaptive_tree_depth,
        adaptive_candidate_limit=args.blitz_adaptive_candidate_limit,
        adaptive_continuation_limit=(
            None
            if args.blitz_adaptive_continuation_limit <= 0
            else args.blitz_adaptive_continuation_limit
        ),
        adaptive_min_probability=args.blitz_adaptive_min_probability,
        adaptive_tree_min_probability=args.blitz_adaptive_tree_min_probability,
        adaptive_tree_intermediate=args.blitz_adaptive_tree_intermediate,
        geometric_pc=not args.blitz_no_geometric_pc,
        geometric_max_locks=args.blitz_geometric_max_locks,
        geometric_candidate_limit=args.blitz_geometric_candidate_limit,
        geometric_tail_limit=(
            None
            if args.blitz_geometric_tail_limit <= 0
            else args.blitz_geometric_tail_limit
        ),
        geometric_min_probability=args.blitz_geometric_min_probability,
        geometric_max_states=args.blitz_geometric_max_states,
        fallback_depth=args.beam_depth,
        fallback_width=args.beam_width,
        fast_fallback=not args.blitz_slow_fallback,
        allow_hold=not args.no_hold,
        handling=handling,
        frame_limit=args.blitz_frame_limit,
    )
    result = session.run(max_pieces=args.blitz_max_pieces)
    hold = "off" if args.no_hold else "on"
    print(
        f"BLITZ seed {args.blitz_seed}  hold={hold}  "
        f"preview={args.blitz_preview_pieces}  "
        f"pc-nodes={args.blitz_pc_nodes}  "
        f"loaded-pc-routes={recorded_route_count}  "
        f"oracle-pc-routes={len(oracle_routes)}  "
        f"policy={int(policy is not None)}  "
        f"geometry-pc={int(not args.blitz_no_geometric_pc)}  "
        f"geometry-tail-limit={args.blitz_geometric_tail_limit}  "
        f"geometry-min-p={args.blitz_geometric_min_probability:g}  "
        f"family-prefix-locks={args.blitz_family_prefix_locks}  "
        f"macro-pc={int(args.blitz_macro_pc)}  "
        f"macro-horizon={args.blitz_macro_max_locks}  "
        f"macro-min-p={args.blitz_macro_min_probability:g}  "
        f"macro-tail-limit={args.blitz_macro_tail_limit}  "
        f"macro-loop-w={args.blitz_macro_loop_weight:g}  "
        f"macro-loop-tail-limit={args.blitz_macro_loop_tail_limit}  "
        f"macro-commit={int(args.blitz_macro_commit_route)}  "
        f"rust-pc={int(args.blitz_rust_pc)}  "
        f"rust-min-p={args.blitz_rust_pc_min_probability:g}  "
        f"rust-bridge={int(args.blitz_rust_bridge_pc)}  "
        f"rust-bridge-tails={args.blitz_rust_bridge_tail_limit}  "
        f"rust-bridge-min-p={args.blitz_rust_bridge_min_probability:g}  "
        f"symbolic-pc={int(args.blitz_symbolic_pc)}  "
        f"shape-pc={int(args.blitz_symbolic_shape_pc)}  "
        f"symbolic-horizon={args.blitz_symbolic_max_locks}  "
        f"symbolic-candidates={args.blitz_symbolic_candidate_limit}  "
        f"symbolic-min-p={args.blitz_symbolic_min_probability:g}  "
        f"symbolic-soft-drop={int(args.blitz_symbolic_soft_drop)}  "
        f"adaptive-pc={int(args.blitz_adaptive_pc)}  "
        f"adaptive-tree={int(args.blitz_adaptive_tree)}  "
        f"adaptive-horizon={args.blitz_adaptive_max_locks}  "
        f"adaptive-depth={args.blitz_adaptive_tree_depth}  "
        f"adaptive-tails={args.blitz_adaptive_continuation_limit}  "
        f"fast-fallback={int(not args.blitz_slow_fallback)}  "
        f"no-szo={int(args.blitz_no_szo)}  "
        f"ARR={handling.arr:g} DAS={handling.das:g} "
        f"DCD={handling.dcd} SDF={handling.sdf}"
    )
    print(
        f"Score {result.score}  level={result.level}  lines={result.lines_cleared}  "
        f"pieces={result.pieces_placed}  allclears={result.all_clears}  "
        f"kappa={result.total_kappa}  frames={result.total_frames}/{args.blitz_frame_limit}"
    )
    for report in oracle_route_reports:
        print(report)
    if pc_routes and result.unsupported_pc_boundaries:
        first_gap = result.unsupported_pc_boundaries[0]
        print(
            "Unsupported PC boundaries: "
            f"{len(result.unsupported_pc_boundaries)} "
            f"first=current:{first_gap.current} hold:{first_gap.hold} "
            f"preview:{''.join(first_gap.preview)} "
            f"bag-index:{first_gap.next_queue_bag_index}"
        )
    if route_replay is not None:
        divergence = first_replay_score_divergence(result, simulate(route_replay))
        if divergence is None:
            print("Loaded replay score comparison: no per-lock modeled score divergence.")
        else:
            print(
                "First loaded-replay score divergence: "
                f"lock={divergence.lock_index} "
                f"expected_delta={divergence.expected_score_delta} "
                f"actual_delta={divergence.actual_score_delta} "
                f"expected_total={divergence.expected_total_score} "
                f"actual_total={divergence.actual_total_score} "
                f"spin={divergence.expected_spin_kind.value}/{divergence.actual_spin_kind.value} "
                f"hard_drop={divergence.expected_hard_drop_cells}/{divergence.actual_hard_drop_cells} "
                f"soft_drop={divergence.expected_soft_drop_cells}/{divergence.actual_soft_drop_cells}"
            )
    if uses_inferred_level_extension(result.lines_cleared):
        print(
            "Model status: level thresholds above the published level-15 table "
            "use an inferred continuation."
        )
    if args.blitz_placements:
        print("idx,piece,rot,row,col,source,clear,pc,proven_pc,delta,total,level,lines,kappa,frames,inputs")
        for index, record in enumerate(result.records, start=1):
            inputs = " ".join(record.inputs)
            print(
                f"{index:03d},{record.piece},{record.final_rot},{record.final_row},"
                f"{record.final_col},{record.source},{record.lines_cleared},"
                f"{int(record.all_clear)},"
                f"{int(record.pc_plan is not None)},{record.score_delta},{record.total_score},"
                f"{record.level},{record.total_lines},{record.kappa},{record.frames},{inputs}"
            )
    return 0 if result.records else 1


def run_blitz_oracle_chain(args: argparse.Namespace) -> int:
    from .agent.blitz import run_oracle_pc_chain_seed, uses_inferred_level_extension

    if args.blitz_seed is None:
        print("--blitz-oracle-chain requires --blitz-seed.")
        return 2
    handling = _blitz_handling_from_args(args)
    result = run_oracle_pc_chain_seed(
        args.blitz_seed,
        queue_len=args.queue_len,
        no_szo=args.blitz_no_szo,
        max_pcs=args.blitz_oracle_chain_max_pcs,
        max_total_locks=args.blitz_max_pieces,
        max_locks_per_pc=args.blitz_oracle_chain_max_locks_per_pc,
        allow_intermediate=args.blitz_oracle_chain_intermediate,
        allow_hold=not args.no_hold,
        handling=handling,
        max_nodes=args.blitz_oracle_chain_nodes,
        include_soft_drop=args.blitz_oracle_chain_soft_drop,
    )
    hold = "off" if args.no_hold else "on"
    print(
        f"BLITZ oracle PC chain seed={args.blitz_seed}  hold={hold}  "
        f"pcs={result.all_clears}  locks={result.locks}/{args.blitz_max_pieces}  "
        f"score={result.score}  level={result.score_state.level}  "
        f"lines={result.score_state.total_lines}  stopped={result.stopped_reason}  "
        f"max-locks-pc={args.blitz_oracle_chain_max_locks_per_pc}  "
        f"nodes={args.blitz_oracle_chain_nodes}  "
        f"intermediate={int(args.blitz_oracle_chain_intermediate)}  "
        f"soft-drop={int(args.blitz_oracle_chain_soft_drop)}  "
        f"no-szo={int(args.blitz_no_szo)}"
    )
    if uses_inferred_level_extension(result.score_state.total_lines):
        print(
            "Model status: level thresholds above the published level-15 table "
            "use an inferred continuation."
        )
    if args.blitz_placements:
        print(
            "idx,pc,piece,rot,row,col,clear,pc_end,delta,total,level,lines,kappa,frames,inputs"
        )
        lock_index = 0
        for step in result.steps:
            for offset, lock in enumerate(step.plan.locks, start=1):
                lock_index += 1
                metadata = lock.board.lock_metadata[-1]
                pc_end = offset == len(step.plan.locks)
                total = step.score_after if pc_end else "-"
                delta = step.score_delta if pc_end else "-"
                inputs = " ".join(lock.input_sequence)
                print(
                    f"{lock_index:03d},{step.pc_index},{lock.piece},{lock.final_rot},"
                    f"{lock.final_row},{lock.final_col},{metadata.lines_cleared},"
                    f"{int(pc_end)},{delta},{total},"
                    f"{step.level_after if pc_end else '-'},"
                    f"{step.lines_after if pc_end else '-'},"
                    f"{lock.kappa},{lock.frames},{inputs}"
                )
    else:
        print("pc,start_lock,locks,line_clears,score_delta,total_score,total_lines")
        for step in result.steps:
            clears = "+".join(str(value) for value in step.line_clears if value) or "0"
            print(
                f"{step.pc_index},{step.start_lock},{step.locks},{clears},"
                f"{step.score_delta},{step.score_after},{step.lines_after}"
            )
    return 0 if result.steps else 1


def run_blitz_rust_chain(args: argparse.Namespace) -> int:
    from .board import Board
    from .agent.blitz import (
        DEFAULT_RUST_PC_SIGNATURES,
        solve_rust_pc_chain,
        uses_inferred_level_extension,
    )

    if args.blitz_seed is None:
        print("--blitz-rust-chain requires --blitz-seed.")
        return 2
    handling = _blitz_handling_from_args(args)
    result = solve_rust_pc_chain(
        Board(generate_sequence(args.blitz_seed, args.queue_len, no_szo=args.blitz_no_szo)),
        max_pcs=args.blitz_rust_chain_max_pcs,
        max_total_locks=args.blitz_max_pieces,
        preview_pieces=args.blitz_preview_pieces,
        max_locks=args.blitz_rust_pc_max_locks,
        max_lines=args.blitz_rust_pc_max_lines,
        tail_limit=args.blitz_rust_pc_tail_limit,
        candidate_limit=args.blitz_rust_pc_candidate_limit,
        branch_limit=args.blitz_rust_chain_branch_limit,
        max_states=args.blitz_rust_pc_max_states,
        signatures=args.blitz_rust_pc_signatures or DEFAULT_RUST_PC_SIGNATURES,
        include_soft_drop=args.blitz_rust_chain_soft_drop,
        allow_hold=not args.no_hold,
        handling=handling,
    )
    hold = "off" if args.no_hold else "on"
    print(
        f"BLITZ Rust PC chain seed={args.blitz_seed}  hold={hold}  "
        f"preview={args.blitz_preview_pieces}  pcs={result.all_clears}  "
        f"locks={result.locks}/{args.blitz_max_pieces}  score={result.score}  "
        f"level={result.score_state.level}  lines={result.score_state.total_lines}  "
        f"stopped={result.stopped_reason}  branch={args.blitz_rust_chain_branch_limit}  "
        f"candidate-limit={args.blitz_rust_pc_candidate_limit}  "
        f"states={args.blitz_rust_pc_max_states}  "
        f"soft-drop={int(args.blitz_rust_chain_soft_drop)}  "
        f"no-szo={int(args.blitz_no_szo)}"
    )
    if uses_inferred_level_extension(result.score_state.total_lines):
        print(
            "Model status: level thresholds above the published level-15 table "
            "use an inferred continuation."
        )
    if args.blitz_placements:
        print(
            "idx,pc,piece,rot,row,col,clear,pc_end,signature,delta,total,level,lines,kappa,frames,inputs"
        )
        lock_index = 0
        for step in result.steps:
            for offset, lock in enumerate(step.locks, start=1):
                lock_index += 1
                metadata = lock.board.lock_metadata[-1]
                pc_end = offset == len(step.locks)
                total = step.score_after if pc_end else "-"
                delta = step.score_delta if pc_end else "-"
                inputs = " ".join(lock.input_sequence)
                print(
                    f"{lock_index:03d},{step.pc_index},{lock.piece},{lock.final_rot},"
                    f"{lock.final_row},{lock.final_col},{metadata.lines_cleared},"
                    f"{int(pc_end)},{step.plan.signature if pc_end else '-'},"
                    f"{delta},{total},{step.level_after if pc_end else '-'},"
                    f"{step.lines_after if pc_end else '-'},"
                    f"{lock.kappa},{lock.frames},{inputs}"
                )
    else:
        print("pc,start_lock,locks,signature,line_clears,score_delta,total_score,total_lines")
        for step in result.steps:
            clears = "+".join(str(value) for value in step.line_clears if value) or "0"
            print(
                f"{step.pc_index},{step.start_lock},{len(step.locks)},"
                f"{step.plan.signature},{clears},{step.score_delta},"
                f"{step.score_after},{step.lines_after}"
            )
    return 0 if result.steps else 1


def run_blitz_rust_bridge(args: argparse.Namespace) -> int:
    from .agent.blitz import (
        DEFAULT_RUST_PC_SIGNATURES,
        solve_rust_pc_bridge,
        solve_rust_pc_chain,
    )

    handling = _blitz_handling_from_args(args)
    prefix = None
    if args.blitz_rust_bridge_boundary:
        if args.blitz_rust_bridge_after_pcs > 0:
            print("--blitz-rust-bridge-boundary cannot be combined with --blitz-rust-bridge-after-pcs.")
            return 2
        try:
            current, hold, preview, bag_index = _parse_blitz_rust_boundary(
                args.blitz_rust_bridge_boundary
            )
            board = _board_from_blitz_rust_boundary(
                current,
                hold,
                preview,
                bag_index,
                initial_mask=int(args.blitz_rust_pc_mask, 0),
                mask_lines=args.blitz_rust_bridge_mask_lines,
            )
        except ValueError as exc:
            print(f"Rust bridge boundary failed: {exc}")
            return 2
        source_text = (
            f"boundary={current},{hold or '-'},{preview},{bag_index}  "
            f"mask={args.blitz_rust_pc_mask}"
        )
    else:
        from .board import Board

        if args.blitz_seed is None:
            print("--blitz-rust-bridge requires --blitz-seed or --blitz-rust-bridge-boundary.")
            return 2
        board = Board(generate_sequence(args.blitz_seed, args.queue_len, no_szo=args.blitz_no_szo))
        source_text = f"seed={args.blitz_seed}"

    if args.blitz_rust_bridge_after_pcs > 0:
        prefix = solve_rust_pc_chain(
            board,
            max_pcs=args.blitz_rust_bridge_after_pcs,
            max_total_locks=args.blitz_max_pieces,
            preview_pieces=args.blitz_preview_pieces,
            max_locks=args.blitz_rust_pc_max_locks,
            max_lines=args.blitz_rust_pc_max_lines,
            tail_limit=args.blitz_rust_pc_tail_limit,
            candidate_limit=args.blitz_rust_pc_candidate_limit,
            branch_limit=args.blitz_rust_chain_branch_limit,
            max_states=args.blitz_rust_pc_max_states,
            signatures=args.blitz_rust_pc_signatures or DEFAULT_RUST_PC_SIGNATURES,
            include_soft_drop=args.blitz_rust_chain_soft_drop,
            allow_hold=not args.no_hold,
            handling=handling,
        )
        board = prefix.final_board
    result = solve_rust_pc_bridge(
        board,
        max_bridge_locks=args.blitz_rust_bridge_max_locks,
        bridge_beam_width=args.blitz_rust_bridge_beam_width,
        bridge_candidate_limit=args.blitz_rust_bridge_candidate_limit,
        bridge_check_limit=args.blitz_rust_bridge_check_limit,
        bridge_check_min_depth=args.blitz_rust_bridge_check_min_depth,
        preview_pieces=args.blitz_preview_pieces,
        pc_max_locks=args.blitz_rust_bridge_pc_max_locks,
        pc_max_lines=args.blitz_rust_bridge_pc_max_lines,
        pc_tail_limit=args.blitz_rust_pc_tail_limit,
        pc_candidate_limit=args.blitz_rust_pc_candidate_limit,
        pc_max_states=args.blitz_rust_pc_max_states,
        signatures=args.blitz_rust_pc_signatures or "any",
        allow_hold=not args.no_hold,
        handling=handling,
        include_soft_drop=args.blitz_rust_bridge_soft_drop or args.blitz_rust_bridge_pc_soft_drop,
    )
    prefix_text = ""
    if prefix is not None:
        prefix_text = (
            f"  prefix_pcs={prefix.all_clears}  prefix_locks={prefix.locks}  "
            f"prefix_stopped={prefix.stopped_reason}"
        )
    if result is None:
        print(
            f"BLITZ Rust bridge {source_text}{prefix_text}  "
            f"found=0  max-bridge={args.blitz_rust_bridge_max_locks}  "
            f"beam={args.blitz_rust_bridge_beam_width}  "
            f"candidate-limit={args.blitz_rust_bridge_candidate_limit}  "
            f"check-limit={args.blitz_rust_bridge_check_limit}  "
            f"check-min-depth={args.blitz_rust_bridge_check_min_depth}"
        )
        return 1
    print(
        f"BLITZ Rust bridge {source_text}{prefix_text}  "
        f"found=1  bridge_locks={len(result.bridge_locks)}  "
        f"pc_locks={len(result.pc_locks)}  region={result.region_lines}  "
        f"signature={result.pc_plan.signature}  score_delta={result.score_state.score}  "
        f"level={result.score_state.level}  lines={result.score_state.total_lines}  "
        f"checked={result.checked}  expanded={result.expanded}  depth={result.depth}"
    )
    if args.blitz_placements:
        print("idx,phase,piece,rot,row,col,clear,pc,signature,kappa,frames,inputs")
        index = 0
        for lock in result.bridge_locks:
            index += 1
            metadata = lock.board.lock_metadata[-1]
            print(
                f"{index:03d},bridge,{lock.piece},{lock.final_rot},{lock.final_row},"
                f"{lock.final_col},{metadata.lines_cleared},0,-,"
                f"{lock.kappa},{lock.frames},{' '.join(lock.input_sequence)}"
            )
        for offset, lock in enumerate(result.pc_locks, start=1):
            index += 1
            metadata = lock.board.lock_metadata[-1]
            pc_end = offset == len(result.pc_locks)
            print(
                f"{index:03d},pc,{lock.piece},{lock.final_rot},{lock.final_row},"
                f"{lock.final_col},{metadata.lines_cleared},{int(pc_end)},"
                f"{result.pc_plan.signature if pc_end else '-'},"
                f"{lock.kappa},{lock.frames},{' '.join(lock.input_sequence)}"
    )
    return 0


def run_blitz_rust_bridge_rank(args: argparse.Namespace) -> int:
    from .agent.blitz import (
        DEFAULT_RUST_PC_SIGNATURES,
        rank_rust_pc_bridge_locks,
        solve_rust_pc_chain,
    )

    handling = _blitz_handling_from_args(args)
    prefix = None
    if args.blitz_rust_bridge_boundary:
        if args.blitz_rust_bridge_after_pcs > 0:
            print("--blitz-rust-bridge-boundary cannot be combined with --blitz-rust-bridge-after-pcs.")
            return 2
        try:
            current, hold, preview, bag_index = _parse_blitz_rust_boundary(
                args.blitz_rust_bridge_boundary
            )
            board = _board_from_blitz_rust_boundary(
                current,
                hold,
                preview,
                bag_index,
                initial_mask=int(args.blitz_rust_pc_mask, 0),
                mask_lines=args.blitz_rust_bridge_mask_lines,
            )
        except ValueError as exc:
            print(f"Rust bridge rank boundary failed: {exc}")
            return 2
        source_text = (
            f"boundary={current},{hold or '-'},{preview},{bag_index}  "
            f"mask={args.blitz_rust_pc_mask}"
        )
    else:
        from .board import Board

        if args.blitz_seed is None:
            print("--blitz-rust-bridge-rank requires --blitz-seed or --blitz-rust-bridge-boundary.")
            return 2
        board = Board(generate_sequence(args.blitz_seed, args.queue_len, no_szo=args.blitz_no_szo))
        source_text = f"seed={args.blitz_seed}"

    if args.blitz_rust_bridge_after_pcs > 0:
        prefix = solve_rust_pc_chain(
            board,
            max_pcs=args.blitz_rust_bridge_after_pcs,
            max_total_locks=args.blitz_max_pieces,
            preview_pieces=args.blitz_preview_pieces,
            max_locks=args.blitz_rust_pc_max_locks,
            max_lines=args.blitz_rust_pc_max_lines,
            tail_limit=args.blitz_rust_pc_tail_limit,
            candidate_limit=args.blitz_rust_pc_candidate_limit,
            branch_limit=args.blitz_rust_chain_branch_limit,
            max_states=args.blitz_rust_pc_max_states,
            signatures=args.blitz_rust_pc_signatures or DEFAULT_RUST_PC_SIGNATURES,
            include_soft_drop=args.blitz_rust_chain_soft_drop,
            allow_hold=not args.no_hold,
            handling=handling,
        )
        board = prefix.final_board

    candidates = rank_rust_pc_bridge_locks(
        board,
        unseen_length=args.blitz_rust_bridge_unseen_length,
        continuation_limit=(
            None
            if args.blitz_rust_bridge_tail_limit <= 0
            else args.blitz_rust_bridge_tail_limit
        ),
        first_candidate_limit=args.blitz_rust_bridge_first_candidate_limit,
        max_bridge_locks=args.blitz_rust_bridge_max_locks,
        bridge_beam_width=args.blitz_rust_bridge_beam_width,
        bridge_candidate_limit=args.blitz_rust_bridge_candidate_limit,
        bridge_check_limit=args.blitz_rust_bridge_check_limit,
        bridge_check_min_depth=args.blitz_rust_bridge_check_min_depth,
        preview_pieces=args.blitz_preview_pieces,
        pc_max_locks=args.blitz_rust_bridge_pc_max_locks,
        pc_max_lines=args.blitz_rust_bridge_pc_max_lines,
        pc_candidate_limit=args.blitz_rust_pc_candidate_limit,
        pc_max_states=args.blitz_rust_pc_max_states,
        signatures=args.blitz_rust_pc_signatures or "any",
        include_soft_drop=args.blitz_rust_bridge_soft_drop or args.blitz_rust_bridge_pc_soft_drop,
        allow_hold=not args.no_hold,
        handling=handling,
    )
    prefix_text = ""
    if prefix is not None:
        prefix_text = (
            f"  prefix_pcs={prefix.all_clears}  prefix_locks={prefix.locks}  "
            f"prefix_stopped={prefix.stopped_reason}"
        )
    print(
        f"BLITZ Rust bridge rank {source_text}{prefix_text}  "
        f"candidates={len(candidates)}  unseen-length={args.blitz_rust_bridge_unseen_length}  "
        f"tail-limit={args.blitz_rust_bridge_tail_limit}  "
        f"first-candidates={args.blitz_rust_bridge_first_candidate_limit}"
    )
    print("idx,piece,rot,row,col,hold,clear,solved,tested,p,avg_bridge,avg_pc,checked,expanded,kappa,frames,inputs")
    for index, candidate in enumerate(candidates, start=1):
        lock = candidate.lock
        print(
            f"{index},{lock.piece},{lock.final_rot},{lock.final_row},{lock.final_col},"
            f"{int(lock.used_hold)},{lock.lines_cleared},{candidate.solved_tails},"
            f"{candidate.tested_tails},{candidate.solved_probability:.6f},"
            f"{candidate.average_bridge_locks:.3f},{candidate.average_pc_locks:.3f},"
            f"{candidate.checked_states},{candidate.expanded_states},"
            f"{lock.kappa},{lock.frames},{' '.join(lock.input_sequence)}"
        )
    return 0 if candidates else 1


def run_blitz_rust_belief_rank(args: argparse.Namespace) -> int:
    from .agent.blitz import (
        DEFAULT_RUST_PC_SIGNATURES,
        rank_rust_belief_pc_locks,
        solve_rust_pc_chain,
    )

    handling = _blitz_handling_from_args(args)
    prefix = None
    if args.blitz_rust_bridge_boundary:
        if args.blitz_rust_bridge_after_pcs > 0:
            print("--blitz-rust-bridge-boundary cannot be combined with --blitz-rust-bridge-after-pcs.")
            return 2
        try:
            current, hold, preview, bag_index = _parse_blitz_rust_boundary(
                args.blitz_rust_bridge_boundary
            )
            board = _board_from_blitz_rust_boundary(
                current,
                hold,
                preview,
                bag_index,
                initial_mask=int(args.blitz_rust_pc_mask, 0),
                mask_lines=args.blitz_rust_bridge_mask_lines,
            )
        except ValueError as exc:
            print(f"Rust belief rank boundary failed: {exc}")
            return 2
        source_text = (
            f"boundary={current},{hold or '-'},{preview},{bag_index}  "
            f"mask={args.blitz_rust_pc_mask}"
        )
    else:
        from .board import Board

        if args.blitz_seed is None:
            print("--blitz-rust-belief-rank requires --blitz-seed or --blitz-rust-bridge-boundary.")
            return 2
        board = Board(generate_sequence(args.blitz_seed, args.queue_len, no_szo=args.blitz_no_szo))
        source_text = f"seed={args.blitz_seed}"

    if args.blitz_rust_bridge_after_pcs > 0:
        prefix = solve_rust_pc_chain(
            board,
            max_pcs=args.blitz_rust_bridge_after_pcs,
            max_total_locks=args.blitz_max_pieces,
            preview_pieces=args.blitz_preview_pieces,
            max_locks=args.blitz_rust_pc_max_locks,
            max_lines=args.blitz_rust_pc_max_lines,
            tail_limit=args.blitz_rust_pc_tail_limit,
            candidate_limit=args.blitz_rust_pc_candidate_limit,
            branch_limit=args.blitz_rust_chain_branch_limit,
            max_states=args.blitz_rust_pc_max_states,
            signatures=args.blitz_rust_pc_signatures or DEFAULT_RUST_PC_SIGNATURES,
            include_soft_drop=args.blitz_rust_chain_soft_drop,
            allow_hold=not args.no_hold,
            handling=handling,
        )
        board = prefix.final_board

    candidates = rank_rust_belief_pc_locks(
        board,
        unseen_length=args.blitz_rust_belief_unseen_length,
        decision_depth=args.blitz_rust_belief_depth,
        continuation_limit=(
            None
            if args.blitz_rust_belief_tail_limit <= 0
            else args.blitz_rust_belief_tail_limit
        ),
        tail_prefix=args.blitz_rust_belief_tail_prefix,
        candidate_limit=args.blitz_rust_belief_candidate_limit,
        branch_limit=args.blitz_rust_belief_branch_limit,
        node_limit=args.blitz_rust_belief_node_limit,
        preview_pieces=args.blitz_preview_pieces,
        max_locks=args.blitz_rust_belief_max_locks,
        max_lines=args.blitz_rust_belief_max_lines,
        max_states=args.blitz_rust_belief_max_states,
        signatures=args.blitz_rust_pc_signatures or "any",
        include_soft_drop=args.blitz_symbolic_soft_drop,
        allow_hold=not args.no_hold,
        handling=handling,
        timeout_seconds=(
            None
            if args.blitz_rust_belief_timeout_seconds <= 0
            else args.blitz_rust_belief_timeout_seconds
        ),
    )
    prefix_text = ""
    if prefix is not None:
        prefix_text = (
            f"  prefix_pcs={prefix.all_clears}  prefix_locks={prefix.locks}  "
            f"prefix_stopped={prefix.stopped_reason}"
        )
    print(
        f"BLITZ Rust belief rank {source_text}{prefix_text}  "
        f"candidates={len(candidates)}  unseen-length={args.blitz_rust_belief_unseen_length}  "
        f"tail-limit={args.blitz_rust_belief_tail_limit}  "
        f"depth={args.blitz_rust_belief_depth}  "
        f"branch={args.blitz_rust_belief_branch_limit}"
    )
    print("idx,piece,rot,row,col,hold,clear,solved,tested,p,groups,nodes,terminal_checks,exhausted,kappa,frames,inputs")
    for index, candidate in enumerate(candidates, start=1):
        lock = candidate.lock
        print(
            f"{index},{lock.piece},{lock.final_rot},{lock.final_row},{lock.final_col},"
            f"{int(lock.used_hold)},{lock.lines_cleared},{candidate.solved_tails},"
            f"{candidate.tested_tails},{candidate.solved_probability:.6f},"
            f"{candidate.groups},{candidate.nodes},{candidate.terminal_checks},"
            f"{int(candidate.exhausted)},"
            f"{lock.kappa},{lock.frames},{' '.join(lock.input_sequence)}"
        )
    return 0 if candidates else 1


def run_blitz_rust_belief_partition_rank(args: argparse.Namespace) -> int:
    from .agent.blitz import (
        DEFAULT_RUST_PC_SIGNATURES,
        possible_unseen_prefix_counts,
        rank_rust_belief_pc_locks,
        solve_rust_pc_chain,
        visible_blitz_state,
    )

    if args.blitz_rust_belief_partition_length < 0:
        print("--blitz-rust-belief-partition-length must be non-negative.")
        return 2
    if args.blitz_rust_belief_partition_length > args.blitz_rust_belief_unseen_length:
        print("--blitz-rust-belief-partition-length cannot exceed --blitz-rust-belief-unseen-length.")
        return 2

    handling = _blitz_handling_from_args(args)
    prefix_result = None
    if args.blitz_rust_bridge_boundary:
        if args.blitz_rust_bridge_after_pcs > 0:
            print("--blitz-rust-bridge-boundary cannot be combined with --blitz-rust-bridge-after-pcs.")
            return 2
        try:
            current, hold, preview, bag_index = _parse_blitz_rust_boundary(
                args.blitz_rust_bridge_boundary
            )
            board = _board_from_blitz_rust_boundary(
                current,
                hold,
                preview,
                bag_index,
                initial_mask=int(args.blitz_rust_pc_mask, 0),
                mask_lines=args.blitz_rust_bridge_mask_lines,
            )
        except ValueError as exc:
            print(f"Rust belief partition boundary failed: {exc}")
            return 2
        source_text = f"boundary={current},{hold or '-'},{preview},{bag_index}"
    else:
        from .board import Board

        if args.blitz_seed is None:
            print("--blitz-rust-belief-partition-rank requires --blitz-seed or --blitz-rust-bridge-boundary.")
            return 2
        board = Board(generate_sequence(args.blitz_seed, args.queue_len, no_szo=args.blitz_no_szo))
        source_text = f"seed={args.blitz_seed}"

    if args.blitz_rust_bridge_after_pcs > 0:
        prefix_result = solve_rust_pc_chain(
            board,
            max_pcs=args.blitz_rust_bridge_after_pcs,
            max_total_locks=args.blitz_max_pieces,
            preview_pieces=args.blitz_preview_pieces,
            max_locks=args.blitz_rust_pc_max_locks,
            max_lines=args.blitz_rust_pc_max_lines,
            tail_limit=args.blitz_rust_pc_tail_limit,
            candidate_limit=args.blitz_rust_pc_candidate_limit,
            branch_limit=args.blitz_rust_chain_branch_limit,
            max_states=args.blitz_rust_pc_max_states,
            signatures=args.blitz_rust_pc_signatures or DEFAULT_RUST_PC_SIGNATURES,
            include_soft_drop=args.blitz_rust_chain_soft_drop,
            allow_hold=not args.no_hold,
            handling=handling,
        )
        board = prefix_result.final_board

    state = visible_blitz_state(board, preview_pieces=args.blitz_preview_pieces)
    partitions = possible_unseen_prefix_counts(
        state,
        length=args.blitz_rust_belief_unseen_length,
        prefix_length=args.blitz_rust_belief_partition_length,
    )
    offset = max(0, args.blitz_rust_belief_partition_offset)
    if offset:
        partitions = partitions[offset:]
    if args.blitz_rust_belief_partition_limit is not None:
        partitions = partitions[: max(0, args.blitz_rust_belief_partition_limit)]

    fieldnames = (
        "index",
        "prefix",
        "suffix_count",
        "candidate_count",
        "top_piece",
        "top_rot",
        "top_row",
        "top_col",
        "top_hold",
        "top_clear",
        "top_solved",
        "top_tested",
        "top_probability",
        "top_groups",
        "top_nodes",
        "top_terminal_checks",
        "top_exhausted",
        "top_kappa",
        "top_frames",
        "top_inputs",
        "wall_seconds",
        "error",
    )
    output_path = args.blitz_rust_belief_partition_csv
    output_handle = (
        open(output_path, "w", newline="", encoding="utf-8")
        if output_path
        else sys.stdout
    )
    writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
    writer.writeheader()
    output_handle.flush()

    completed = 0
    aggregate_tested_tails = 0
    aggregate: dict[tuple[str, int, int, int, int], dict[str, object]] = {}
    started = time.perf_counter()
    for local_index, (tail_prefix, suffix_count) in enumerate(partitions, start=1 + offset):
        row: dict[str, object] = {
            "index": local_index,
            "prefix": "".join(tail_prefix),
            "suffix_count": suffix_count,
            "error": "",
        }
        row_started = time.perf_counter()
        try:
            candidates = rank_rust_belief_pc_locks(
                board,
                unseen_length=args.blitz_rust_belief_unseen_length,
                decision_depth=args.blitz_rust_belief_depth,
                continuation_limit=(
                    None
                    if args.blitz_rust_belief_tail_limit <= 0
                    else args.blitz_rust_belief_tail_limit
                ),
                tail_prefix="".join(tail_prefix),
                candidate_limit=args.blitz_rust_belief_candidate_limit,
                branch_limit=args.blitz_rust_belief_branch_limit,
                node_limit=args.blitz_rust_belief_node_limit,
                preview_pieces=args.blitz_preview_pieces,
                max_locks=args.blitz_rust_belief_max_locks,
                max_lines=args.blitz_rust_belief_max_lines,
                max_states=args.blitz_rust_belief_max_states,
                signatures=args.blitz_rust_pc_signatures or "any",
                include_soft_drop=args.blitz_symbolic_soft_drop,
                allow_hold=not args.no_hold,
                handling=handling,
                timeout_seconds=(
                    None
                    if args.blitz_rust_belief_timeout_seconds <= 0
                    else args.blitz_rust_belief_timeout_seconds
                ),
            )
            row["candidate_count"] = len(candidates)
            partition_tested = candidates[0].tested_tails if candidates else 0
            aggregate_tested_tails += partition_tested
            for candidate in candidates:
                lock = candidate.lock
                key = (
                    lock.piece,
                    lock.final_rot,
                    lock.final_row,
                    lock.final_col,
                    int(lock.used_hold),
                )
                item = aggregate.setdefault(
                    key,
                    {
                        "piece": lock.piece,
                        "rot": lock.final_rot,
                        "row": lock.final_row,
                        "col": lock.final_col,
                        "hold": int(lock.used_hold),
                        "clear": lock.lines_cleared,
                        "solved": 0,
                        "tested_when_seen": 0,
                        "seen_partitions": 0,
                        "solved_partitions": 0,
                        "exhausted_partitions": 0,
                        "nodes": 0,
                        "terminal_checks": 0,
                        "kappa": lock.kappa,
                        "frames": lock.frames,
                        "inputs": " ".join(lock.input_sequence),
                    },
                )
                item["solved"] = int(item["solved"]) + candidate.solved_tails
                item["tested_when_seen"] = int(item["tested_when_seen"]) + candidate.tested_tails
                item["seen_partitions"] = int(item["seen_partitions"]) + 1
                if candidate.solved_tails > 0:
                    item["solved_partitions"] = int(item["solved_partitions"]) + 1
                if candidate.exhausted:
                    item["exhausted_partitions"] = int(item["exhausted_partitions"]) + 1
                item["nodes"] = int(item["nodes"]) + candidate.nodes
                item["terminal_checks"] = int(item["terminal_checks"]) + candidate.terminal_checks
            if candidates:
                top = candidates[0]
                lock = top.lock
                row.update(
                    {
                        "top_piece": lock.piece,
                        "top_rot": lock.final_rot,
                        "top_row": lock.final_row,
                        "top_col": lock.final_col,
                        "top_hold": int(lock.used_hold),
                        "top_clear": lock.lines_cleared,
                        "top_solved": top.solved_tails,
                        "top_tested": top.tested_tails,
                        "top_probability": f"{top.solved_probability:.6f}",
                        "top_groups": top.groups,
                        "top_nodes": top.nodes,
                        "top_terminal_checks": top.terminal_checks,
                        "top_exhausted": int(top.exhausted),
                        "top_kappa": lock.kappa,
                        "top_frames": lock.frames,
                        "top_inputs": " ".join(lock.input_sequence),
                    }
                )
            completed += 1
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError) as exc:
            row["error"] = str(exc)
        row["wall_seconds"] = f"{time.perf_counter() - row_started:.6f}"
        writer.writerow(row)
        output_handle.flush()
        if args.blitz_rust_belief_partition_progress:
            print(
                f"[{local_index}/{offset + len(partitions)}] prefix={row['prefix'] or '-'} "
                f"top={row.get('top_solved', 0)}/{row.get('top_tested', 0)} "
                f"sec={row['wall_seconds']} error={row.get('error') or '-'}",
                file=sys.stderr,
            )

    if output_path:
        output_handle.close()
    summary_stream = sys.stdout if output_path else sys.stderr
    prefix_text = ""
    if prefix_result is not None:
        prefix_text = (
            f" prefix_pcs={prefix_result.all_clears}"
            f" prefix_stopped={prefix_result.stopped_reason}"
        )
    print(
        f"BLITZ Rust belief partition rank {source_text}{prefix_text} "
        f"partitions={len(partitions)} completed={completed} "
        f"wall-sec={time.perf_counter() - started:.2f}",
        file=summary_stream,
    )
    if aggregate:
        print(
            "aggregate_action,piece,rot,row,col,hold,clear,solved,total_tested,"
            "p_conservative,tested_when_seen,seen_partitions,solved_partitions,"
            "exhausted_partitions,nodes,terminal_checks,kappa,frames,inputs",
            file=summary_stream,
        )
        ranked_actions = sorted(
            aggregate.values(),
            key=lambda item: (
                -int(item["solved"]),
                int(item["frames"]),
                int(item["kappa"]),
                int(item["seen_partitions"]),
                str(item["inputs"]),
            ),
        )
        for rank, item in enumerate(
            ranked_actions[: max(0, args.blitz_rust_belief_partition_summary_limit)],
            start=1,
        ):
            solved = int(item["solved"])
            probability = solved / aggregate_tested_tails if aggregate_tested_tails else 0.0
            print(
                f"{rank},{item['piece']},{item['rot']},{item['row']},{item['col']},"
                f"{item['hold']},{item['clear']},{solved},{aggregate_tested_tails},"
                f"{probability:.6f},{item['tested_when_seen']},{item['seen_partitions']},"
                f"{item['solved_partitions']},{item['exhausted_partitions']},"
                f"{item['nodes']},{item['terminal_checks']},{item['kappa']},"
                f"{item['frames']},{item['inputs']}",
                file=summary_stream,
            )
    if output_path:
        print(f"Wrote belief partition CSV to {output_path}.")
    return 0 if completed else 1


def run_blitz_rust_bridge_sweep(args: argparse.Namespace) -> int:
    from .agent.blitz import (
        DEFAULT_RUST_PC_SIGNATURES,
        random_blitz_seeds,
        rank_rust_pc_bridge_locks,
        solve_rust_pc_chain,
        visible_blitz_state,
    )
    from .board import Board

    try:
        seeds = _parse_blitz_benchmark_seeds(args.blitz_rust_bridge_sweep_seeds)
    except ValueError as exc:
        print(f"Invalid --blitz-rust-bridge-sweep-seeds: {exc}", file=sys.stderr)
        return 2
    if not seeds:
        seeds = random_blitz_seeds(
            args.blitz_rust_bridge_sweep,
            rng_seed=args.blitz_benchmark_rng_seed,
        )
    if not seeds:
        print("--blitz-rust-bridge-sweep requires a positive count or explicit seeds.", file=sys.stderr)
        return 2

    handling = _blitz_handling_from_args(args)
    max_chain_pcs = (
        args.blitz_rust_bridge_after_pcs
        if args.blitz_rust_bridge_after_pcs > 0
        else args.blitz_rust_chain_max_pcs
    )
    bridge_tail_limit = (
        None if args.blitz_rust_bridge_tail_limit <= 0 else args.blitz_rust_bridge_tail_limit
    )
    signatures = args.blitz_rust_pc_signatures or DEFAULT_RUST_PC_SIGNATURES
    rank_signatures = args.blitz_rust_pc_signatures or "any"

    fieldnames = (
        "seed",
        "prefix_pcs",
        "prefix_locks",
        "prefix_score",
        "prefix_stopped",
        "current",
        "hold",
        "preview",
        "bag_index",
        "candidate_count",
        "top_piece",
        "top_rot",
        "top_row",
        "top_col",
        "top_hold",
        "top_clear",
        "top_solved",
        "top_tested",
        "top_probability",
        "top_avg_bridge",
        "top_avg_pc",
        "top_checked",
        "top_expanded",
        "top_kappa",
        "top_frames",
        "top_inputs",
        "wall_seconds",
        "error",
    )
    rows: list[dict[str, object]] = []
    started = time.perf_counter()
    output_path = args.blitz_rust_bridge_sweep_csv
    output_handle = (
        open(output_path, "w", newline="", encoding="utf-8")
        if output_path
        else sys.stdout
    )
    writer = csv.DictWriter(output_handle, fieldnames=fieldnames)
    writer.writeheader()
    output_handle.flush()
    for index, seed in enumerate(seeds, start=1):
        row: dict[str, object] = {"seed": seed, "error": ""}
        seed_started = time.perf_counter()
        try:
            board = Board(generate_sequence(seed, args.queue_len, no_szo=args.blitz_no_szo))
            prefix = solve_rust_pc_chain(
                board,
                max_pcs=max_chain_pcs,
                max_total_locks=args.blitz_max_pieces,
                preview_pieces=args.blitz_preview_pieces,
                max_locks=args.blitz_rust_pc_max_locks,
                max_lines=args.blitz_rust_pc_max_lines,
                tail_limit=args.blitz_rust_pc_tail_limit,
                candidate_limit=args.blitz_rust_pc_candidate_limit,
                branch_limit=args.blitz_rust_chain_branch_limit,
                max_states=args.blitz_rust_pc_max_states,
                signatures=signatures,
                include_soft_drop=args.blitz_rust_chain_soft_drop,
                allow_hold=not args.no_hold,
                handling=handling,
            )
            boundary = prefix.final_board
            state = visible_blitz_state(boundary, preview_pieces=args.blitz_preview_pieces)
            candidates = rank_rust_pc_bridge_locks(
                boundary,
                unseen_length=args.blitz_rust_bridge_unseen_length,
                continuation_limit=bridge_tail_limit,
                first_candidate_limit=args.blitz_rust_bridge_first_candidate_limit,
                max_bridge_locks=args.blitz_rust_bridge_max_locks,
                bridge_beam_width=args.blitz_rust_bridge_beam_width,
                bridge_candidate_limit=args.blitz_rust_bridge_candidate_limit,
                bridge_check_limit=args.blitz_rust_bridge_check_limit,
                bridge_check_min_depth=args.blitz_rust_bridge_check_min_depth,
                preview_pieces=args.blitz_preview_pieces,
                pc_max_locks=args.blitz_rust_bridge_pc_max_locks,
                pc_max_lines=args.blitz_rust_bridge_pc_max_lines,
                pc_candidate_limit=args.blitz_rust_pc_candidate_limit,
                pc_max_states=args.blitz_rust_pc_max_states,
                signatures=rank_signatures,
                include_soft_drop=args.blitz_rust_bridge_soft_drop or args.blitz_rust_bridge_pc_soft_drop,
                allow_hold=not args.no_hold,
                handling=handling,
            )
            row.update(
                {
                    "prefix_pcs": prefix.all_clears,
                    "prefix_locks": prefix.locks,
                    "prefix_score": prefix.score,
                    "prefix_stopped": prefix.stopped_reason,
                    "current": state.current or "-",
                    "hold": state.hold or "-",
                    "preview": "".join(state.preview),
                    "bag_index": state.next_queue_bag_index,
                    "candidate_count": len(candidates),
                }
            )
            if candidates:
                top = candidates[0]
                lock = top.lock
                row.update(
                    {
                        "top_piece": lock.piece,
                        "top_rot": lock.final_rot,
                        "top_row": lock.final_row,
                        "top_col": lock.final_col,
                        "top_hold": int(lock.used_hold),
                        "top_clear": lock.lines_cleared,
                        "top_solved": top.solved_tails,
                        "top_tested": top.tested_tails,
                        "top_probability": f"{top.solved_probability:.6f}",
                        "top_avg_bridge": f"{top.average_bridge_locks:.3f}",
                        "top_avg_pc": f"{top.average_pc_locks:.3f}",
                        "top_checked": top.checked_states,
                        "top_expanded": top.expanded_states,
                        "top_kappa": lock.kappa,
                        "top_frames": lock.frames,
                        "top_inputs": " ".join(lock.input_sequence),
                    }
                )
        except (OSError, subprocess.CalledProcessError, ValueError) as exc:
            row["error"] = str(exc)
        row["wall_seconds"] = f"{time.perf_counter() - seed_started:.6f}"
        rows.append(row)
        writer.writerow(row)
        output_handle.flush()
        if args.blitz_rust_bridge_sweep_progress:
            print(
                f"[{index}/{len(seeds)}] seed={seed} "
                f"prefix_pcs={row.get('prefix_pcs', '-')} "
                f"candidates={row.get('candidate_count', 0)} "
                f"top={row.get('top_solved', 0)}/{row.get('top_tested', 0)} "
                f"sec={row['wall_seconds']} "
                f"error={row.get('error') or '-'}",
                file=sys.stderr,
            )
    if output_path:
        output_handle.close()

    completed = [row for row in rows if not row.get("error")]
    top_probs = [float(row.get("top_probability") or 0.0) for row in completed]
    top_solved = [int(row.get("top_solved") or 0) for row in completed]
    prefix_pcs = [int(row.get("prefix_pcs") or 0) for row in completed]
    summary_stream = sys.stdout if output_path else sys.stderr
    if completed:
        print(
            "BLITZ Rust bridge sweep "
            f"seeds={len(rows)} completed={len(completed)} "
            f"errors={len(rows) - len(completed)} "
            f"avg-prefix-pcs={sum(prefix_pcs) / len(prefix_pcs):.2f} "
            f"max-prefix-pcs={max(prefix_pcs)} "
            f"nonzero-top={sum(1 for solved in top_solved if solved > 0)}/{len(completed)} "
            f"avg-top-p={sum(top_probs) / len(top_probs):.3f} "
            f"max-top-p={max(top_probs):.3f} "
            f"wall-sec={time.perf_counter() - started:.2f}",
            file=summary_stream,
        )
    else:
        print(
            f"BLITZ Rust bridge sweep seeds={len(rows)} completed=0 errors={len(rows)}",
            file=summary_stream,
        )
    if output_path:
        print(f"Wrote bridge sweep CSV to {output_path}.")
    return 0 if completed else 1


def export_blitz_routes(args: argparse.Namespace) -> int:
    from .agent.blitz import (
        audit_replay_pc_opportunities,
        pc_routes_from_replay,
        save_pc_routes_json,
    )
    from .agent.cost import HandlingProfile

    replay = load_ttr(args.blitz_export_routes)
    handling = HandlingProfile(
        arr=args.arr,
        das=args.das,
        dcd=args.dcd,
        sdf=args.sdf,
        keypress_frames=args.keypress_frames,
    )
    routes = pc_routes_from_replay(replay, name_prefix=args.blitz_export_name_prefix)
    oracle_routes = []
    for after_lock in args.blitz_export_oracle_transition_lock:
        opportunities = audit_replay_pc_opportunities(
            replay,
            max_locks=args.blitz_audit_max_locks,
            max_nodes=args.blitz_audit_nodes,
            start_lock=after_lock,
            end_lock=after_lock,
            max_results=1,
            allow_hold=not args.no_hold,
            handling=handling,
            include_soft_drop=args.blitz_audit_soft_drop,
        )
        if not opportunities:
            print(f"Oracle transition after lock {after_lock}: none found.")
            continue
        opportunity = opportunities[0]
        oracle_routes.append(opportunity.route)
        print(
            f"Oracle transition after lock {after_lock}: "
            f"PC at {opportunity.oracle_pc_lock} "
            f"(reference {opportunity.reference_pc_lock}, "
            f"locks_saved={opportunity.locks_saved})."
        )
    routes = tuple(oracle_routes) + routes
    save_pc_routes_json(routes, args.blitz_export_routes_out)
    print(
        f"Exported {len(routes)} BLITZ PC routes "
        f"({len(oracle_routes)} oracle, {len(routes) - len(oracle_routes)} recorded) "
        f"from {args.blitz_export_routes} to {args.blitz_export_routes_out}."
    )
    return 0


def audit_blitz_replay(args: argparse.Namespace) -> int:
    from .agent.blitz import (
        analyze_replay_route_reveals,
        audit_replay_pc_opportunities,
        rank_replay_boundary_first_locks,
        verified_replay_boundary_transitions,
    )
    from .agent.cost import HandlingProfile

    replay = load_ttr(args.blitz_audit_replay)
    handling = HandlingProfile(
        arr=args.arr,
        das=args.das,
        dcd=args.dcd,
        sdf=args.sdf,
        keypress_frames=args.keypress_frames,
    )
    opportunities = audit_replay_pc_opportunities(
        replay,
        max_locks=args.blitz_audit_max_locks,
        max_nodes=args.blitz_audit_nodes,
        start_lock=args.blitz_audit_start_lock,
        end_lock=args.blitz_audit_end_lock,
        max_results=args.blitz_audit_max_results,
        allow_hold=not args.no_hold,
        handling=handling,
        include_soft_drop=args.blitz_audit_soft_drop,
        boundaries_only=args.blitz_audit_boundaries_only,
        min_reference_locks=args.blitz_audit_min_reference_locks,
    )
    end_lock = "-" if args.blitz_audit_end_lock is None else str(args.blitz_audit_end_lock)
    print(
        f"BLITZ oracle audit {replay.replay_id} "
        f"locks={args.blitz_audit_start_lock}..{end_lock} "
        f"horizon={args.blitz_audit_max_locks} nodes={args.blitz_audit_nodes} "
        f"soft_drop={int(args.blitz_audit_soft_drop)} "
        f"boundaries_only={int(args.blitz_audit_boundaries_only)} "
        f"min_reference_locks={args.blitz_audit_min_reference_locks}"
    )
    if args.blitz_audit_route_reveals:
        reveals = analyze_replay_route_reveals(
            replay,
            allow_hold=not args.no_hold,
            handling=handling,
        )
        print("route,start_lock,pc_lock,route_locks,revealed_after,remaining_at_reveal")
        for reveal in reveals:
            print(
                f"{reveal.route_name},{reveal.start_lock},{reveal.pc_lock},"
                f"{reveal.route_locks},{reveal.revealed_after_locks},"
                f"{reveal.remaining_locks_at_reveal}"
            )
    if args.blitz_audit_coverage_lock is not None:
        coverage = rank_replay_boundary_first_locks(
            replay,
            args.blitz_audit_coverage_lock,
            unseen_length=args.blitz_audit_unseen_length,
            max_locks=args.blitz_audit_coverage_horizon,
            candidate_limit=args.blitz_audit_candidate_limit,
            continuation_limit=args.blitz_audit_continuation_limit,
            allow_hold=not args.no_hold,
            handling=handling,
            max_nodes=args.blitz_audit_nodes,
        )
        print("coverage_piece,rot,row,col,consistent,tested,shape_pcs,shape_probability,inputs")
        for candidate in coverage:
            lock = candidate.lock
            print(
                f"{lock.piece},{lock.final_rot},{lock.final_row},{lock.final_col},"
                f"{candidate.consistent_continuations},{candidate.tested_continuations},"
                f"{candidate.shape_pc_continuations},"
                f"{candidate.shape_pc_probability:.6f},{' '.join(lock.input_sequence)}"
            )
        if args.blitz_audit_verify_candidates:
            transitions = verified_replay_boundary_transitions(
                replay,
                args.blitz_audit_coverage_lock,
                name_prefix=f"oracle-lock-{args.blitz_audit_coverage_lock}",
                unseen_length=args.blitz_audit_unseen_length,
                max_locks=args.blitz_audit_coverage_horizon,
                candidate_limit=args.blitz_audit_candidate_limit,
                continuation_limit=args.blitz_audit_continuation_limit,
                witness_limit=args.blitz_audit_witness_limit,
                allow_hold=not args.no_hold,
                handling=handling,
                shape_nodes=args.blitz_audit_nodes,
                verification_nodes=args.blitz_audit_verification_nodes,
                geometry_witness_limit=args.blitz_audit_geometry_witness_limit,
                include_soft_drop=args.blitz_audit_soft_drop,
            )
            print(
                "transition,shape_probability,witness_tail,revealed_after,"
                "locks,targets"
            )
            for transition in transitions:
                targets = " / ".join(
                    f"{target.piece}:r{target.rot}:{target.row}:{target.col}:c{target.cleared}:"
                    f"{target.expected_spin_kind.value}"
                    for target in transition.route.targets
                )
                print(
                    f"{transition.route.name},"
                    f"{transition.coverage.shape_pc_probability:.6f},"
                    f"{''.join(transition.witness_tail)},"
                    f"{transition.revealed_after_locks},"
                    f"{len(transition.route.targets)},{targets}"
                )
    if not opportunities:
        print("No earlier perfect-clear completion found within the bounded search.")
        return 0
    print(
        "after_lock,reference_pc,oracle_pc,locks_saved,visible_now_complete,revealed_after,"
        "reference_delta,oracle_delta,route,oracle_inputs"
    )
    for candidate in opportunities:
        inputs = " / ".join(" ".join(lock.input_sequence) for lock in candidate.oracle_plan.locks)
        reference_pc = (
            str(candidate.reference_pc_lock)
            if candidate.reference_pc_lock is not None
            else f"tail:{candidate.reference_end_lock}"
        )
        locks_saved = "-" if candidate.locks_saved is None else str(candidate.locks_saved)
        print(
            f"{candidate.after_lock},{reference_pc},"
            f"{candidate.oracle_pc_lock},{locks_saved},"
            f"{int(candidate.visible_supported)},{candidate.revealed_after_oracle_locks},"
            f"{candidate.reference_score_delta},"
            f"{candidate.oracle_score_delta},{candidate.route.name},{inputs}"
        )
    return 0


def analyze_blitz_route_patterns(args: argparse.Namespace) -> int:
    from .agent.blitz import (
        PcRouteObservation,
        PcTransitionLibrary,
        VisibleBlitzState,
        build_partitioned_visible_boundary_policy,
        build_visible_boundary_multi_horizon_policy,
        has_oracle_geometry_pc_within_horizon,
        format_surface_signature,
        pc_route_clear_surface_signature,
        pc_route_phase,
        pc_route_line_clear_signature,
        pc_route_piece_signature,
        pc_route_prefix_signature,
        pc_route_surface_signature,
        pc_routes_from_replay,
        possible_unseen_prefix_counts,
        possible_unseen_sequence_count,
        possible_unseen_sequences_with_prefix,
        possible_unseen_sequences,
        rank_belief_pc_locks,
        rank_family_prefix_locks,
        rank_explicit_tail_first_locks,
        rank_explicit_tail_oracle_first_locks,
        save_blitz_policy_json,
        scan_partitioned_visible_boundary_policy,
        score_board_locks,
        solve_line_clear_sequence_pc,
        solve_oracle_intermediate_pc_completion,
        solve_oracle_pc_completion,
    )
    from .agent.cost import HandlingProfile, replay_inputs
    from .board import Board

    handling = HandlingProfile(
        arr=args.arr,
        das=args.das,
        dcd=args.dcd,
        sdf=args.sdf,
        keypress_frames=args.keypress_frames,
    )

    paths = sorted(Path(args.blitz_pattern_dir).glob("*.ttr"))
    if not paths:
        print(f"No .ttr replays found in {args.blitz_pattern_dir}.")
        return 1

    phase_counts: Counter[object] = Counter()
    motif_counts: Counter[tuple[tuple[int, int, int], ...]] = Counter()
    prefix_counts: dict[
        tuple[int, int, int],
        Counter[tuple[tuple[str, tuple[tuple[int, int], ...]], ...]],
    ] = {}
    all_routes = []
    accepted = 0
    print("replay,status,pcs,phase_sequence")
    for path in paths:
        replay = load_ttr(str(path))
        board = simulate(replay)
        if (
            board.pieces_placed != replay.pieces_placed
            or board.lines_cleared != replay.lines_cleared
            or sum(1 for metadata in board.lock_metadata if metadata.all_clear)
            != replay.clear_stats.get("allclear")
        ):
            print(
                f"{path.name},skipped-geometry-mismatch,"
                f"recorded-pieces:{replay.pieces_placed}/simulated:{board.pieces_placed} "
                f"recorded-lines:{replay.lines_cleared}/simulated:{board.lines_cleared},"
            )
            continue
        accepted += 1
        modeled_score = score_board_locks(board).score
        status = (
            "verified"
            if modeled_score == replay.score
            else f"score-delta:{modeled_score - replay.score:+d}"
        )
        routes = pc_routes_from_replay(replay, name_prefix=path.stem)
        all_routes.extend(routes)
        phases = tuple(pc_route_phase(route) for route in routes)
        phase_counts.update(phases)
        structural = tuple(phase.structural_key for phase in phases)
        motif_counts.update(
            tuple(structural[index:index + 3])
            for index in range(max(0, len(structural) - 2))
        )
        for route, phase in zip(routes, phases):
            prefixes = prefix_counts.setdefault(phase.structural_key, Counter())
            prefixes[pc_route_prefix_signature(
                route,
                lock_count=args.blitz_pattern_prefix_locks,
            )] += 1
        phase_text = " ".join(
            f"{phase.lock_count}p/{phase.lines_cleared}L/b{phase.start_bag_index}"
            for phase in phases
        )
        print(f"{path.name},{status},{len(routes)},{phase_text}")

    if not accepted:
        print("No geometrically reproduced BLITZ replays available for pattern mining.")
        return 1

    print("count,locks,lines,start_bag,t_spin_clears")
    for phase, count in phase_counts.most_common(args.blitz_pattern_limit):
        spins = "+".join(str(lines) for lines in phase.t_spin_line_clears) or "-"
        print(
            f"{count},{phase.lock_count},{phase.lines_cleared},"
            f"{phase.start_bag_index},{spins}"
        )

    print("count,three_pc_structural_motif")
    for motif, count in motif_counts.most_common(args.blitz_pattern_limit):
        description = " -> ".join(
            f"{locks}p/{lines}L/b{bag}" for locks, lines, bag in motif
        )
        print(f"{count},{description}")

    print("phase,setup_prefix_count,setup_prefix_pieces")
    for phase, prefixes in sorted(prefix_counts.items()):
        phase_text = f"{phase[0]}p/{phase[1]}L/b{phase[2]}"
        for signature, count in prefixes.most_common(3):
            pieces = "".join(piece for piece, _cells in signature)
            print(f"{phase_text},{count},{pieces}")
    if args.blitz_pattern_boundary:
        try:
            current, hold, preview, bag_index = args.blitz_pattern_boundary.split(",")
            observation = PcRouteObservation(
                current=current or None,
                hold=None if hold in ("", "-") else hold,
                preview=tuple(preview),
                next_queue_bag_index=int(bag_index),
            )
        except ValueError:
            print(
                "--blitz-pattern-boundary must be CURRENT,HOLD,PREVIEW,BAG_INDEX "
                "(use - for empty hold)."
            )
            return 2
        library = PcTransitionLibrary(tuple(all_routes))
        exact = library.routes_for_observation(observation)
        family = library.family_routes_for_observation(observation)
        print(
            "boundary_query,"
            f"current:{observation.current},hold:{observation.hold},"
            f"preview:{''.join(observation.preview)},"
            f"bag:{observation.next_queue_bag_index},"
            f"exact:{len(exact)},family:{len(family)}"
        )
        print("boundary_family_route,phase,preview,setup_prefix,surface_prefix,clear_surfaces")
        for route in family[:args.blitz_pattern_limit]:
            phase = pc_route_phase(route)
            prefix = "".join(
                piece
                for piece, _cells in pc_route_prefix_signature(
                    route,
                    lock_count=args.blitz_pattern_prefix_locks,
                )
            )
            surface = format_surface_signature(
                pc_route_surface_signature(
                    route,
                    lock_count=args.blitz_pattern_prefix_locks,
                )
            )
            clear_surfaces = ";".join(
                f"{lines}:{before_mask:010x}>{after_mask:010x}"
                for lines, before_mask, after_mask in pc_route_clear_surface_signature(route)
            ) or "-"
            assert route.start_observation is not None
            print(
                f"{route.name},"
                f"{phase.lock_count}p/{phase.lines_cleared}L/b{phase.start_bag_index},"
                f"{''.join(route.start_observation.preview)},{prefix},"
                f"{surface},{clear_surfaces}"
            )
        print(
            "boundary_phase_witness,phase,preview,line_clears,pieces,"
            "setup_prefix,surface_prefix,clear_surfaces,route"
        )
        for route in library.phase_routes_for_observation(observation)[
            :args.blitz_pattern_witness_limit
        ]:
            phase = pc_route_phase(route)
            prefix = "".join(
                piece
                for piece, _cells in pc_route_prefix_signature(
                    route,
                    lock_count=args.blitz_pattern_prefix_locks,
                )
            )
            assert route.start_observation is not None
            clears = "+".join(str(lines) for lines in pc_route_line_clear_signature(route)) or "-"
            surface = format_surface_signature(
                pc_route_surface_signature(
                    route,
                    lock_count=args.blitz_pattern_prefix_locks,
                )
            )
            clear_surfaces = ";".join(
                f"{lines}:{before_mask:010x}>{after_mask:010x}"
                for lines, before_mask, after_mask in pc_route_clear_surface_signature(route)
            ) or "-"
            print(
                "boundary_phase_witness,"
                f"{phase.lock_count}p/{phase.lines_cleared}L/b{phase.start_bag_index},"
                f"{''.join(route.start_observation.preview)},"
                f"{clears},{pc_route_piece_signature(route)},{prefix},"
                f"{surface},{clear_surfaces},{route.name}"
            )
        if observation.current is not None:
            board = Board([observation.current, *observation.preview])
            board.hold = observation.hold
            board.pieces_dealt = observation.next_queue_bag_index
            candidates = rank_family_prefix_locks(
                board,
                library,
                prefix_locks=args.blitz_pattern_prefix_locks,
            )
            print(
                "boundary_family_candidate,"
                "piece,rot,row,col,matched_prefix,support,phases,inputs"
            )
            for candidate in candidates[:args.blitz_pattern_limit]:
                phases = ";".join(
                    f"{count}x{phase.lock_count}p/{phase.lines_cleared}L/b{phase.start_bag_index}"
                    for phase, count in candidate.phase_counts
                )
                print(
                    "boundary_family_candidate,"
                    f"{candidate.lock.piece},{candidate.lock.final_rot},"
                    f"{candidate.lock.final_row},{candidate.lock.final_col},"
                    f"{candidate.matched_prefix_locks},{candidate.support_count},"
                    f"{phases},{' '.join(candidate.lock.input_sequence)}"
                )
            if (
                args.blitz_pattern_policy_unseen_length is not None
                or args.blitz_pattern_policy_out
            ):
                if args.blitz_pattern_policy_unseen_length is None:
                    print(
                        "--blitz-pattern-policy-unseen-length is required when "
                        "--blitz-pattern-policy-out is used."
                    )
                    return 2
                horizons = tuple(
                    int(part)
                    for part in args.blitz_pattern_policy_horizons.split(",")
                    if part
                )
                if not horizons:
                    print("--blitz-pattern-policy-horizons must contain at least one integer.")
                    return 2
                policy_clear_signatures = tuple(
                    tuple(int(part) for part in signature.split("+") if part)
                    for signature in args.blitz_pattern_policy_clear_signatures.split(",")
                    if signature
                )
                state = VisibleBlitzState(
                    current=observation.current,
                    hold=observation.hold,
                    preview=observation.preview,
                    next_queue_bag_index=observation.next_queue_bag_index,
                    pieces_dealt=observation.next_queue_bag_index,
                )
                tail_prefix = tuple(args.blitz_pattern_policy_tail_prefix)
                if tail_prefix and args.blitz_pattern_policy_partitioned:
                    print(
                        "--blitz-pattern-policy-partitioned cannot be combined with "
                        "--blitz-pattern-policy-tail-prefix; partitioned export must "
                        "cover the full visible branch space."
                    )
                    return 2
                if (
                    args.blitz_pattern_policy_out
                    and args.blitz_pattern_policy_partitioned
                    and (
                        args.blitz_pattern_policy_partition_offset != 0
                        or args.blitz_pattern_policy_partition_limit is not None
                    )
                ):
                    print(
                        "--blitz-pattern-policy-out requires a complete partitioned "
                        "proof; remove partition offset/limit before exporting."
                    )
                    return 2
                if tail_prefix and args.blitz_pattern_policy_out:
                    print(
                        "--blitz-pattern-policy-out cannot be used with "
                        "--blitz-pattern-policy-tail-prefix because hidden-tail "
                        "partition probes are not live-safe policy entries."
                    )
                    return 2
                if args.blitz_pattern_policy_list_partitions:
                    partitions = possible_unseen_prefix_counts(
                        state,
                        length=args.blitz_pattern_policy_unseen_length,
                        prefix_length=args.blitz_pattern_policy_partition_length,
                    )
                    print("boundary_policy_partition,prefix,tails")
                    for prefix, count in partitions:
                        print(
                            "boundary_policy_partition,"
                            f"{''.join(prefix) or '-'},{count}"
                        )
                    return 0
                if args.blitz_pattern_policy_partitioned:
                    partitions = possible_unseen_prefix_counts(
                        state,
                        length=args.blitz_pattern_policy_unseen_length,
                        prefix_length=args.blitz_pattern_policy_partition_length,
                    )
                    selected = partitions[args.blitz_pattern_policy_partition_offset:]
                    if args.blitz_pattern_policy_partition_limit is not None:
                        selected = selected[:args.blitz_pattern_policy_partition_limit]
                    oversized = [
                        (prefix, count)
                        for prefix, count in selected
                        if count > args.blitz_pattern_policy_max_tails
                    ]
                    if oversized:
                        prefix, count = oversized[0]
                        print(
                            "boundary_policy,skipped_partition,"
                            f"prefix:{''.join(prefix) or '-'},"
                            f"tails:{count},"
                            f"max_tails:{args.blitz_pattern_policy_max_tails}"
                        )
                        return 2
                    scan = scan_partitioned_visible_boundary_policy(
                        board,
                        unseen_length=args.blitz_pattern_policy_unseen_length,
                        partition_length=args.blitz_pattern_policy_partition_length,
                        horizons=horizons,
                        route_library=library,
                        candidate_limit=args.blitz_pattern_policy_candidate_limit,
                        geometry_nodes=args.blitz_pattern_policy_geometry_nodes,
                        verification_nodes=args.blitz_pattern_policy_verification_nodes,
                        max_partition_tails=args.blitz_pattern_policy_max_tails,
                        partition_offset=args.blitz_pattern_policy_partition_offset,
                        partition_limit=args.blitz_pattern_policy_partition_limit,
                        recovery_line_clear_signatures=policy_clear_signatures,
                        verification_states=args.blitz_pattern_policy_verification_states,
                        generic_recovery_fallback=not args.blitz_pattern_policy_signatures_only,
                    )
                    print(
                        "boundary_policy,"
                        "entries,horizons,unseen_length,total_tails,total_partitions,"
                        "checked_tails,checked_partitions,offset,limit,complete,"
                        "failed_prefix,out"
                    )
                    print(
                        "boundary_policy,"
                        f"{len(scan.common_entries)},"
                        f"{'+'.join(str(horizon) for horizon in horizons)},"
                        f"{args.blitz_pattern_policy_unseen_length},"
                        f"{sum(count for _prefix, count in partitions)},"
                        f"{len(partitions)},"
                        f"{scan.checked_tails},"
                        f"{scan.checked_partitions},"
                        f"{scan.partition_offset},"
                        f"{args.blitz_pattern_policy_partition_limit if args.blitz_pattern_policy_partition_limit is not None else '-'},"
                        f"{int(scan.complete)},"
                        f"{''.join(scan.failed_prefix) if scan.failed_prefix is not None else '-'},"
                        f"{args.blitz_pattern_policy_out or '-'}"
                    )
                    print(
                        "boundary_policy_entry,"
                        "piece,rot,row,col,locks,lines,recovery,loop_reentry,"
                        "exact,family,phase,inputs"
                    )
                    for entry in scan.common_entries:
                        action = entry.action
                        print(
                            "boundary_policy_entry,"
                            f"{action.piece},{action.rot},{action.row},{action.col},"
                            f"{entry.lock_count},{entry.lines_cleared},"
                            f"{entry.recovery},{int(entry.loop_reentry)},"
                            f"{entry.exact_reentries},{entry.family_reentries},"
                            f"{entry.phase_reentries},{' '.join(action.inputs)}"
                        )
                    if args.blitz_pattern_policy_out:
                        save_blitz_policy_json(
                            build_partitioned_visible_boundary_policy(
                                (board,),
                                unseen_length=args.blitz_pattern_policy_unseen_length,
                                partition_length=args.blitz_pattern_policy_partition_length,
                                horizons=horizons,
                                route_library=library,
                                candidate_limit=args.blitz_pattern_policy_candidate_limit,
                                geometry_nodes=args.blitz_pattern_policy_geometry_nodes,
                                verification_nodes=args.blitz_pattern_policy_verification_nodes,
                                max_partition_tails=args.blitz_pattern_policy_max_tails,
                                recovery_line_clear_signatures=policy_clear_signatures,
                                verification_states=args.blitz_pattern_policy_verification_states,
                                generic_recovery_fallback=not args.blitz_pattern_policy_signatures_only,
                            ),
                            args.blitz_pattern_policy_out,
                        )
                    return 0
                tail_count = (
                    len(possible_unseen_sequences_with_prefix(
                        state,
                        length=args.blitz_pattern_policy_unseen_length,
                        prefix=tail_prefix,
                    ))
                    if tail_prefix
                    else possible_unseen_sequence_count(
                        state,
                        args.blitz_pattern_policy_unseen_length,
                    )
                )
                if tail_count > args.blitz_pattern_policy_max_tails:
                    print(
                        "boundary_policy,skipped,"
                        f"tails:{tail_count},"
                        f"max_tails:{args.blitz_pattern_policy_max_tails}"
                    )
                    return 2
                policy = build_visible_boundary_multi_horizon_policy(
                    (board,),
                    unseen_length=args.blitz_pattern_policy_unseen_length,
                    horizons=horizons,
                    route_library=library,
                    candidate_limit=args.blitz_pattern_policy_candidate_limit,
                    geometry_nodes=args.blitz_pattern_policy_geometry_nodes,
                    verification_nodes=args.blitz_pattern_policy_verification_nodes,
                    max_tail_count=args.blitz_pattern_policy_max_tails,
                    tail_prefix=tail_prefix,
                    recovery_line_clear_signatures=policy_clear_signatures,
                    verification_states=args.blitz_pattern_policy_verification_states,
                    generic_recovery_fallback=not args.blitz_pattern_policy_signatures_only,
                )
                print(
                    "boundary_policy,"
                    "entries,horizons,unseen_length,tails,out"
                )
                print(
                    "boundary_policy,"
                    f"{len(policy.entries)},"
                    f"{'+'.join(str(horizon) for horizon in horizons)},"
                    f"{args.blitz_pattern_policy_unseen_length},"
                    f"{tail_count},"
                    f"{args.blitz_pattern_policy_out or '-'}"
                )
                print(
                    "boundary_policy_entry,"
                    "piece,rot,row,col,locks,lines,recovery,loop_reentry,"
                    "exact,family,phase,inputs"
                )
                for entry in policy.entries:
                    action = entry.action
                    print(
                        "boundary_policy_entry,"
                        f"{action.piece},{action.rot},{action.row},{action.col},"
                        f"{entry.lock_count},{entry.lines_cleared},"
                        f"{entry.recovery},{int(entry.loop_reentry)},"
                        f"{entry.exact_reentries},{entry.family_reentries},"
                        f"{entry.phase_reentries},{' '.join(action.inputs)}"
                    )
                if args.blitz_pattern_policy_out:
                    save_blitz_policy_json(policy, args.blitz_pattern_policy_out)
            if args.blitz_pattern_evaluate_tails > 0 and candidates:
                state = VisibleBlitzState(
                    current=observation.current,
                    hold=observation.hold,
                    preview=observation.preview,
                    next_queue_bag_index=observation.next_queue_bag_index,
                    pieces_dealt=observation.next_queue_bag_index,
                )
                tails = possible_unseen_sequences(
                    state,
                    args.blitz_pattern_evaluate_tails,
                )
                if args.blitz_pattern_tail:
                    tail = tuple(args.blitz_pattern_tail)
                    if not possible_unseen_sequences_with_prefix(
                        state,
                        length=len(tail),
                        prefix=tail,
                    ):
                        print(
                            f"--blitz-pattern-tail {args.blitz_pattern_tail} is "
                            "not bag-consistent with the boundary."
                        )
                        return 2
                    tails = (tail,)
                if (
                    args.blitz_pattern_continuation_limit is not None
                    and args.blitz_pattern_continuation_limit < len(tails)
                ):
                    limit = args.blitz_pattern_continuation_limit
                    tails = tuple(
                        tails[(index * len(tails)) // limit]
                        for index in range(limit)
                    )
                remaining_horizon = max(1, args.blitz_pattern_recovery_horizon - 1)
                print(
                    "boundary_candidate_coverage,"
                    "piece,rot,row,col,tested,shape_pcs,exact_reentries,"
                    "family_reentries,phase_reentries,loop_reentries,"
                    "pc_probability,recovered_boundaries,inputs"
                )
                for candidate in candidates[:args.blitz_pattern_limit]:
                    pc_count = 0
                    exact_count = 0
                    family_count = 0
                    phase_count = 0
                    loop_count = 0
                    recovered_boundaries: Counter[str] = Counter()
                    for tail in tails:
                        full = Board([observation.current, *observation.preview, *tail])
                        full.hold = observation.hold
                        full.pieces_dealt = observation.next_queue_bag_index
                        after = replay_inputs(full, candidate.lock.input_sequence)
                        plan = None
                        if not args.blitz_pattern_recovery_legal:
                            if not has_oracle_geometry_pc_within_horizon(
                                after,
                                max_locks=remaining_horizon,
                                max_nodes=args.blitz_pattern_recovery_nodes,
                            ):
                                continue
                            pc_count += 1
                            continue
                        elif args.blitz_pattern_clear_signatures:
                            for signature in args.blitz_pattern_clear_signatures.split(","):
                                clears = tuple(
                                    int(part)
                                    for part in signature.split("+")
                                    if part
                                )
                                if not clears:
                                    continue
                                plan = solve_line_clear_sequence_pc(
                                    after,
                                    clears,
                                    max_locks=remaining_horizon,
                                    max_nodes=args.blitz_pattern_recovery_nodes,
                                    max_seen=args.blitz_pattern_recovery_states,
                                )
                                if plan is not None:
                                    break
                        elif args.blitz_pattern_recovery_intermediate:
                            plan = solve_oracle_intermediate_pc_completion(
                                after,
                                max_locks=remaining_horizon,
                                beam_width=args.blitz_pattern_recovery_beam,
                                max_expansions=args.blitz_pattern_recovery_expansions,
                                max_generated_states=args.blitz_pattern_recovery_states,
                                max_suffix_checks=args.blitz_pattern_recovery_suffix_checks,
                                max_nodes=args.blitz_pattern_recovery_nodes,
                            )
                        else:
                            plan = solve_oracle_pc_completion(
                                after,
                                max_locks=remaining_horizon,
                                max_nodes=args.blitz_pattern_recovery_nodes,
                            )
                        if plan is None:
                            continue
                        pc_count += 1
                        boundary = plan.locks[-1].board
                        recovered_observation = PcRouteObservation(
                            current=boundary.current.piece
                            if boundary.current is not None
                            else None,
                            hold=boundary.hold,
                            preview=tuple(boundary._queue[:5]),
                            next_queue_bag_index=boundary.pieces_dealt % 7,
                        )
                        classification = library.classify_boundary_observation(
                            recovered_observation,
                        )
                        recovered_boundaries[
                            f"{recovered_observation.current or '-'}:"
                            f"{recovered_observation.hold or '-'}:"
                            f"{''.join(recovered_observation.preview)}:"
                            f"{recovered_observation.next_queue_bag_index}"
                        ] += 1
                        if classification.exact_routes:
                            exact_count += 1
                        if classification.family_routes:
                            family_count += 1
                        if classification.phase_routes:
                            phase_count += 1
                        if classification.reenters_loop:
                            loop_count += 1
                    probability = 0.0 if not tails else pc_count / len(tails)
                    print(
                        "boundary_candidate_coverage,"
                        f"{candidate.lock.piece},{candidate.lock.final_rot},"
                        f"{candidate.lock.final_row},{candidate.lock.final_col},"
                        f"{len(tails)},{pc_count},{exact_count},{family_count},"
                        f"{phase_count},{loop_count},"
                        f"{probability:.6f},"
                        f"{';'.join(f'{count}x{key}' for key, count in recovered_boundaries.most_common(3)) or '-'},"
                        f"{' '.join(candidate.lock.input_sequence)}"
                    )
            if args.blitz_pattern_belief_rank:
                ranked = rank_belief_pc_locks(
                    board,
                    unseen_length=args.blitz_pattern_belief_unseen_length
                    or args.blitz_pattern_policy_unseen_length
                    or args.blitz_pattern_recovery_horizon,
                    max_locks=args.blitz_pattern_recovery_horizon,
                    decision_depth=args.blitz_pattern_belief_depth,
                    candidate_limit=args.blitz_pattern_direct_candidate_limit,
                    continuation_limit=args.blitz_pattern_continuation_limit,
                    allow_hold=not args.no_hold,
                    handling=handling,
                    max_nodes=args.blitz_pattern_recovery_nodes,
                    allow_intermediate=args.blitz_pattern_recovery_intermediate,
                )
                print(
                    "boundary_belief_candidate,"
                    "piece,rot,row,col,solved,tested,groups,probability,inputs"
                )
                for result in ranked[:args.blitz_pattern_limit]:
                    print(
                        "boundary_belief_candidate,"
                        f"{result.lock.piece},{result.lock.final_rot},"
                        f"{result.lock.final_row},{result.lock.final_col},"
                        f"{result.solved_tails},{result.tested_tails},"
                        f"{result.groups},{result.solved_probability:.6f},"
                        f"{' '.join(result.lock.input_sequence)}"
                    )
            if args.blitz_pattern_direct_tail_rank:
                if not args.blitz_pattern_tail:
                    print("--blitz-pattern-direct-tail-rank requires --blitz-pattern-tail.")
                    return 2
                state = VisibleBlitzState(
                    current=observation.current,
                    hold=observation.hold,
                    preview=observation.preview,
                    next_queue_bag_index=observation.next_queue_bag_index,
                    pieces_dealt=observation.next_queue_bag_index,
                )
                tail = tuple(args.blitz_pattern_tail)
                if not possible_unseen_sequences_with_prefix(
                    state,
                    length=len(tail),
                    prefix=tail,
                ):
                    print(
                        f"--blitz-pattern-tail {args.blitz_pattern_tail} is "
                        "not bag-consistent with the boundary."
                    )
                    return 2
                clear_signatures = tuple(
                    tuple(int(part) for part in signature.split("+") if part)
                    for signature in (args.blitz_pattern_clear_signatures or "").split(",")
                    if signature
                )
                ranked = rank_explicit_tail_first_locks(
                    board,
                    tail,
                    max_locks=args.blitz_pattern_recovery_horizon,
                    route_library=library,
                    candidate_limit=args.blitz_pattern_direct_candidate_limit,
                    candidate_offset=args.blitz_pattern_direct_candidate_offset,
                    recovery_line_clear_signatures=clear_signatures,
                    recovery_nodes=args.blitz_pattern_recovery_nodes,
                    recovery_states=args.blitz_pattern_recovery_states,
                    generic_recovery_fallback=not clear_signatures,
                )
                print(
                    "boundary_direct_candidate,"
                    "piece,rot,row,col,success,signature,exact,family,"
                    "phase,loop,recovered_boundary,inputs"
                )
                for result in ranked[:args.blitz_pattern_limit]:
                    recovered = result.recovered_observation
                    recovered_text = (
                        "-"
                        if recovered is None
                        else (
                            f"{recovered.current or '-'}:{recovered.hold or '-'}:"
                            f"{''.join(recovered.preview)}:"
                            f"{recovered.next_queue_bag_index}"
                        )
                    )
                    signature = (
                        "-"
                        if result.matched_signature is None
                        else "+".join(str(lines) for lines in result.matched_signature)
                    )
                    print(
                        "boundary_direct_candidate,"
                        f"{result.lock.piece},{result.lock.final_rot},"
                        f"{result.lock.final_row},{result.lock.final_col},"
                        f"{int(result.success)},{signature},"
                        f"{int(result.exact_reentry)},"
                        f"{int(result.family_reentry)},"
                        f"{int(result.phase_reentry)},"
                        f"{int(result.loop_reentry)},"
                        f"{recovered_text},{' '.join(result.lock.input_sequence)}"
                    )
            if args.blitz_pattern_oracle_tail_rank:
                if not args.blitz_pattern_tail:
                    print("--blitz-pattern-oracle-tail-rank requires --blitz-pattern-tail.")
                    return 2
                state = VisibleBlitzState(
                    current=observation.current,
                    hold=observation.hold,
                    preview=observation.preview,
                    next_queue_bag_index=observation.next_queue_bag_index,
                    pieces_dealt=observation.next_queue_bag_index,
                )
                tail = tuple(args.blitz_pattern_tail)
                if not possible_unseen_sequences_with_prefix(
                    state,
                    length=len(tail),
                    prefix=tail,
                ):
                    print(
                        f"--blitz-pattern-tail {args.blitz_pattern_tail} is "
                        "not bag-consistent with the boundary."
                    )
                    return 2
                horizons = tuple(
                    int(part)
                    for part in args.blitz_pattern_oracle_horizons.split(",")
                    if part
                )
                if not horizons:
                    print("--blitz-pattern-oracle-horizons must contain at least one integer.")
                    return 2
                ranked = rank_explicit_tail_oracle_first_locks(
                    board,
                    tail,
                    horizons=horizons,
                    route_library=library,
                    candidate_limit=args.blitz_pattern_oracle_candidate_limit,
                    candidate_offset=args.blitz_pattern_oracle_candidate_offset,
                    beam_width=args.blitz_pattern_recovery_beam,
                    max_expansions=args.blitz_pattern_recovery_expansions,
                    max_generated_states=args.blitz_pattern_recovery_states,
                    max_suffix_checks=args.blitz_pattern_recovery_suffix_checks,
                    max_nodes=args.blitz_pattern_recovery_nodes,
                    candidate_time_limit_seconds=args.blitz_pattern_oracle_candidate_seconds,
                )
                print(
                    "boundary_oracle_candidate,"
                    "piece,rot,row,col,success,horizon,solver,total_locks,"
                    "line_clears,timed_out,exact,family,phase,loop,"
                    "recovered_boundary,inputs"
                )
                for result in ranked[:args.blitz_pattern_limit]:
                    recovered = result.recovered_observation
                    recovered_text = (
                        "-"
                        if recovered is None
                        else (
                            f"{recovered.current or '-'}:{recovered.hold or '-'}:"
                            f"{''.join(recovered.preview)}:"
                            f"{recovered.next_queue_bag_index}"
                        )
                    )
                    line_clears = "-"
                    total_locks = "-"
                    if result.plan is not None:
                        total_locks = str(1 + len(result.plan.locks))
                        line_clears = (
                            "+".join(
                                str(lock.board.lock_metadata[-1].lines_cleared)
                                for lock in result.plan.locks
                                if lock.board.lock_metadata[-1].lines_cleared
                            )
                            or "0"
                        )
                    print(
                        "boundary_oracle_candidate,"
                        f"{result.lock.piece},{result.lock.final_rot},"
                        f"{result.lock.final_row},{result.lock.final_col},"
                        f"{int(result.success)},"
                        f"{result.horizon if result.horizon is not None else '-'},"
                        f"{result.solver or '-'},"
                        f"{total_locks},{line_clears},"
                        f"{int(result.timed_out)},"
                        f"{int(result.exact_reentry)},"
                        f"{int(result.family_reentry)},"
                        f"{int(result.phase_reentry)},"
                        f"{int(result.loop_reentry)},"
                        f"{recovered_text},{' '.join(result.lock.input_sequence)}"
                    )
    return 0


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
        "--blitz-seed",
        type=int,
        help="run the BLITZ score agent against a generated TETR.IO queue",
    )
    parser.add_argument(
        "--blitz-benchmark",
        type=int,
        default=0,
        help="run the BLITZ score agent across this many deterministic random seeds",
    )
    parser.add_argument(
        "--blitz-benchmark-seeds",
        help="explicit comma-separated BLITZ seeds or inclusive ranges like 1..10",
    )
    parser.add_argument(
        "--blitz-benchmark-rng-seed",
        type=int,
        default=1,
        help="RNG seed used to generate --blitz-benchmark seed lists",
    )
    parser.add_argument(
        "--blitz-benchmark-progress",
        action="store_true",
        help="print one progress line per evaluated BLITZ benchmark seed",
    )
    parser.add_argument(
        "--blitz-benchmark-csv",
        help="write per-seed BLITZ benchmark results to this CSV path",
    )
    parser.add_argument(
        "--blitz-benchmark-target-average",
        type=int,
        default=1_500_000,
        help="target score threshold counted in BLITZ benchmark output",
    )
    parser.add_argument(
        "--blitz-benchmark-target-max",
        type=int,
        default=2_500_000,
        help="max-score target threshold counted in BLITZ benchmark output",
    )
    parser.add_argument(
        "--blitz-recovery-benchmark",
        type=int,
        default=0,
        help=(
            "run the RECOVERY-setup agent (RecoveryPolicy, not the value layer) "
            "across this many deterministic random seeds"
        ),
    )
    parser.add_argument(
        "--blitz-recovery-seeds",
        help="explicit comma-separated recovery seeds or inclusive ranges like 1..10",
    )
    parser.add_argument(
        "--blitz-recovery-max-pieces",
        type=int,
        default=1_600,
        help=(
            "truncate each recovery game after this many locks; use 12 to isolate "
            "the committed opener from the rest of the game"
        ),
    )
    parser.add_argument(
        "--blitz-recovery-progress",
        action="store_true",
        help="print one progress line per evaluated recovery seed",
    )
    parser.add_argument(
        "--blitz-no-chain",
        action="store_true",
        help=(
            "with --blitz-opener-routes, skip the 4+6 chain libraries that "
            "build a second perfect clear from bag 2's leftovers. They load by "
            "default and are worth +0.425 PCs and +31%% score over 40 seeds, "
            "for +1.4s and +142 MB at startup; pass this to measure the opener "
            "alone, or to keep startup lean when many processes each load a copy"
        ),
    )
    parser.add_argument(
        "--blitz-opener-routes",
        action="store_true",
        help=(
            "load the committed PCO opener/completion route libraries from "
            "data/blitz and commit a pre-computed route at the empty board. "
            "OFF by default; without it the recovery policy is unchanged. "
            "Brings the chain libraries with it unless --blitz-no-chain"
        ),
    )
    parser.add_argument(
        "--blitz-opener-route-json",
        help=(
            "stage-1 setup route library path; implies --blitz-opener-routes. "
            "Defaults to data/blitz/pco_setup_routes.json"
        ),
    )
    parser.add_argument(
        "--blitz-completion-route-json",
        help=(
            "stage-2 completion route library path; implies --blitz-opener-routes. "
            "Defaults to data/blitz/pco_completion_routes.json"
        ),
    )
    parser.add_argument(
        "--blitz-rust-pc-rank",
        help=(
            "rank PC first moves for a visible empty boundary using the Rust core; "
            "format CURRENT,HOLD,PREVIEW,BAG_INDEX with - for empty hold"
        ),
    )
    parser.add_argument(
        "--blitz-rust-pc",
        action="store_true",
        help="use the Rust PC ranker as an online empty-boundary BLITZ selector",
    )
    parser.add_argument(
        "--blitz-rust-pc-max-locks",
        type=int,
        default=15,
        help="maximum PC horizon used by Rust PC ranking/online selection",
    )
    parser.add_argument(
        "--blitz-rust-pc-max-lines",
        type=int,
        default=6,
        help="maximum PC region lines used by Rust PC ranking/online selection",
    )
    parser.add_argument(
        "--blitz-rust-pc-tail-limit",
        type=int,
        default=60,
        help="maximum hidden tails tested by Rust PC ranking/online selection",
    )
    parser.add_argument(
        "--blitz-rust-pc-candidate-limit",
        type=int,
        default=32,
        help="maximum first placements tested by Rust PC ranking/online selection",
    )
    parser.add_argument(
        "--blitz-rust-pc-max-states",
        type=int,
        default=5000,
        help="maximum Rust mask states per first placement in Rust PC ranking/online selection",
    )
    parser.add_argument(
        "--blitz-rust-pc-min-probability",
        type=float,
        default=0.0,
        help="minimum sampled Rust-PC probability required by the online selector",
    )
    parser.add_argument(
        "--blitz-rust-pc-no-exhausted",
        action="store_true",
        help="reject online Rust-PC candidates that exhausted their state budget",
    )
    parser.add_argument(
        "--blitz-rust-pc-mask",
        default="0",
        help=(
            "bottom-region occupancy mask for --blitz-rust-pc-rank continuation "
            "debugging; accepts decimal or 0x-prefixed hex"
        ),
    )
    parser.add_argument(
        "--blitz-rust-pc-signatures",
        default="",
        help=(
            "comma-separated line-clear signatures for --blitz-rust-pc-rank, "
            "for example 1+1+2,2+2,1+3,4; default uses common PC signatures"
        ),
    )
    parser.add_argument(
        "--blitz-rust-chain",
        action="store_true",
        help="with --blitz-seed, chain exact Rust PC witness plans instead of the live bot",
    )
    parser.add_argument(
        "--blitz-rust-chain-max-pcs",
        type=int,
        default=50,
        help="maximum all-clears searched by --blitz-rust-chain",
    )
    parser.add_argument(
        "--blitz-rust-chain-branch-limit",
        type=int,
        default=8,
        help="maximum legally replayable PC plans recursively considered per boundary",
    )
    parser.add_argument(
        "--blitz-rust-chain-soft-drop",
        action="store_true",
        help="include sonic-drop/tuck paths in --blitz-rust-chain legal reconstruction",
    )
    parser.add_argument(
        "--blitz-rust-bridge",
        action="store_true",
        help="with --blitz-seed, search short non-PC bridge locks into a Rust PC plan",
    )
    parser.add_argument(
        "--blitz-rust-bridge-rank",
        action="store_true",
        help="rank visible bridge first locks by sampled hidden-tail Rust PC re-entry",
    )
    parser.add_argument(
        "--blitz-rust-belief-rank",
        action="store_true",
        help="rank visible first locks by sampled adaptive Rust PC policy coverage",
    )
    parser.add_argument(
        "--blitz-rust-belief-partition-rank",
        action="store_true",
        help="run --blitz-rust-belief-rank separately for hidden-tail prefix partitions",
    )
    parser.add_argument(
        "--blitz-rust-belief-partition-length",
        type=int,
        default=2,
        help="hidden-tail prefix length used by --blitz-rust-belief-partition-rank",
    )
    parser.add_argument(
        "--blitz-rust-belief-partition-offset",
        type=int,
        default=0,
        help="skip this many hidden-tail partitions before partition ranking",
    )
    parser.add_argument(
        "--blitz-rust-belief-partition-limit",
        type=int,
        help="rank at most this many hidden-tail partitions",
    )
    parser.add_argument(
        "--blitz-rust-belief-partition-csv",
        help="write hidden-tail partition rank rows to this CSV path instead of stdout",
    )
    parser.add_argument(
        "--blitz-rust-belief-partition-progress",
        action="store_true",
        help="print one progress line per hidden-tail partition",
    )
    parser.add_argument(
        "--blitz-rust-belief-partition-summary-limit",
        type=int,
        default=10,
        help="maximum aggregate action rows printed after partition ranking",
    )
    parser.add_argument(
        "--blitz-rust-belief-depth",
        type=int,
        default=3,
        help="visible decision depth used by --blitz-rust-belief-rank",
    )
    parser.add_argument(
        "--blitz-rust-belief-unseen-length",
        type=int,
        default=5,
        help="hidden bag-consistent tail length sampled by --blitz-rust-belief-rank",
    )
    parser.add_argument(
        "--blitz-rust-belief-tail-limit",
        type=int,
        default=16,
        help="maximum hidden tails sampled by --blitz-rust-belief-rank; use 0 to enumerate all",
    )
    parser.add_argument(
        "--blitz-rust-belief-tail-prefix",
        default="",
        help="restrict --blitz-rust-belief-rank hidden tails to this exact prefix",
    )
    parser.add_argument(
        "--blitz-rust-belief-candidate-limit",
        type=int,
        default=16,
        help="maximum top-level visible first locks scored by --blitz-rust-belief-rank",
    )
    parser.add_argument(
        "--blitz-rust-belief-branch-limit",
        type=int,
        default=4,
        help="maximum recursive visible actions expanded by --blitz-rust-belief-rank",
    )
    parser.add_argument(
        "--blitz-rust-belief-node-limit",
        type=int,
        default=0,
        help="maximum recursive belief nodes plus terminal checks; 0 disables the cap",
    )
    parser.add_argument(
        "--blitz-rust-belief-timeout-seconds",
        type=float,
        default=0.0,
        help="subprocess timeout per Rust belief-rank call; 0 disables the timeout",
    )
    parser.add_argument(
        "--blitz-rust-belief-max-locks",
        type=int,
        default=10,
        help="total lock horizon used by --blitz-rust-belief-rank",
    )
    parser.add_argument(
        "--blitz-rust-belief-max-lines",
        type=int,
        default=4,
        help="bottom-region line horizon used by --blitz-rust-belief-rank",
    )
    parser.add_argument(
        "--blitz-rust-belief-max-states",
        type=int,
        default=500,
        help="terminal PC search state budget used by --blitz-rust-belief-rank",
    )
    parser.add_argument(
        "--blitz-rust-bridge-sweep",
        type=int,
        default=0,
        help=(
            "run exact Rust PC chains across this many random seeds, then rank "
            "bridge re-entry at each stopping boundary"
        ),
    )
    parser.add_argument(
        "--blitz-rust-bridge-sweep-seeds",
        help="explicit comma-separated bridge sweep seeds or inclusive ranges like 1..10",
    )
    parser.add_argument(
        "--blitz-rust-bridge-sweep-csv",
        help="write bridge sweep rows to this CSV path instead of stdout",
    )
    parser.add_argument(
        "--blitz-rust-bridge-sweep-progress",
        action="store_true",
        help="print one progress line per bridge sweep seed",
    )
    parser.add_argument(
        "--blitz-rust-bridge-pc",
        action="store_true",
        help="use sampled Rust bridge re-entry coverage as a BLITZ fallback policy",
    )
    parser.add_argument(
        "--blitz-rust-bridge-boundary",
        help=(
            "search bridge locks from an explicit CURRENT,HOLD,PREVIEW,BAG_INDEX "
            "boundary; uses --blitz-rust-pc-mask for existing bottom occupancy"
        ),
    )
    parser.add_argument(
        "--blitz-rust-bridge-mask-lines",
        type=int,
        default=0,
        help="bottom-region row count used to materialize --blitz-rust-pc-mask; 0 infers from mask",
    )
    parser.add_argument(
        "--blitz-rust-bridge-after-pcs",
        type=int,
        default=0,
        help="chain this many exact Rust PCs before starting --blitz-rust-bridge",
    )
    parser.add_argument(
        "--blitz-rust-bridge-max-locks",
        type=int,
        default=4,
        help="maximum non-PC locks searched before trying to re-enter a Rust PC plan",
    )
    parser.add_argument(
        "--blitz-rust-bridge-unseen-length",
        type=int,
        default=5,
        help="number of hidden bag-consistent tail pieces sampled by --blitz-rust-bridge-rank",
    )
    parser.add_argument(
        "--blitz-rust-bridge-tail-limit",
        type=int,
        default=16,
        help="maximum hidden tails sampled by --blitz-rust-bridge-rank; use 0 to enumerate all",
    )
    parser.add_argument(
        "--blitz-rust-bridge-first-candidate-limit",
        type=int,
        default=12,
        help="maximum visible first bridge locks scored by --blitz-rust-bridge-rank",
    )
    parser.add_argument(
        "--blitz-rust-bridge-min-probability",
        type=float,
        default=0.0,
        help="minimum sampled recovery probability required by --blitz-rust-bridge-pc",
    )
    parser.add_argument(
        "--blitz-rust-bridge-beam-width",
        type=int,
        default=40,
        help="number of bridge states retained at each non-PC bridge depth",
    )
    parser.add_argument(
        "--blitz-rust-bridge-candidate-limit",
        type=int,
        default=12,
        help="maximum bridge locks expanded from each bridge state",
    )
    parser.add_argument(
        "--blitz-rust-bridge-check-limit",
        type=int,
        default=24,
        help="maximum bridge states checked for PC re-entry at each bridge depth",
    )
    parser.add_argument(
        "--blitz-rust-bridge-check-min-depth",
        type=int,
        default=0,
        help="minimum bridge depth before checking states for PC re-entry",
    )
    parser.add_argument(
        "--blitz-rust-bridge-pc-max-locks",
        type=int,
        default=20,
        help="maximum locks in the re-entry Rust PC plan after bridge locks",
    )
    parser.add_argument(
        "--blitz-rust-bridge-pc-max-lines",
        type=int,
        default=8,
        help="maximum bottom-region lines cleared by the re-entry Rust PC plan",
    )
    parser.add_argument(
        "--blitz-rust-bridge-soft-drop",
        action="store_true",
        help="include sonic-drop/tuck paths in the Rust bridge/re-entry search",
    )
    parser.add_argument(
        "--blitz-rust-bridge-pc-soft-drop",
        action="store_true",
        help="also enable sonic-drop/tuck paths in the Rust bridge/re-entry search",
    )
    parser.add_argument(
        "--blitz-rust-policy-out",
        help="write a sampled Rust-PC visible-boundary policy JSON to this path",
    )
    parser.add_argument(
        "--blitz-rust-policy-observations",
        type=int,
        default=20,
        help="number of sampled visible boundaries to rank for --blitz-rust-policy-out",
    )
    parser.add_argument(
        "--blitz-rust-policy-rng-seed",
        type=int,
        default=1,
        help="random seed used to sample queue windows for --blitz-rust-policy-out",
    )
    parser.add_argument(
        "--blitz-rust-policy-seed-count",
        type=int,
        default=100,
        help="number of generated TETR.IO seeds sampled by --blitz-rust-policy-out",
    )
    parser.add_argument(
        "--blitz-rust-policy-hold-mode",
        choices=("none", "current", "all"),
        default="all",
        help="hold variants sampled for each visible queue window in Rust policy build",
    )
    parser.add_argument(
        "--blitz-rust-policy-min-probability",
        type=float,
        default=0.25,
        help="minimum sampled Rust-PC probability required before writing a policy entry",
    )
    parser.add_argument(
        "--blitz-rust-policy-allow-exhausted",
        action="store_true",
        help="allow Rust-PC candidates that exhausted their per-candidate state budget",
    )
    parser.add_argument(
        "--blitz-rust-policy-no-legal-verify",
        action="store_true",
        help="write Rust geometry candidates without Python legal continuation verification",
    )
    parser.add_argument(
        "--blitz-rust-policy-verification-tails",
        type=int,
        default=8,
        help="sampled hidden tails legally verified before writing each Rust policy entry",
    )
    parser.add_argument(
        "--blitz-rust-policy-verification-nodes",
        type=int,
        default=5000,
        help="node budget for each legal Rust policy continuation verification",
    )
    parser.add_argument(
        "--blitz-rust-policy-verification-states",
        type=int,
        default=2000,
        help="seen-state cap for each legal Rust policy continuation verification",
    )
    parser.add_argument(
        "--blitz-audit-replay",
        help="search a BLITZ replay for earlier PC completions using its known future queue",
    )
    parser.add_argument(
        "--blitz-pattern-dir",
        help="linearly summarize PC phases and recurring setup prefixes in a replay directory",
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
        default=1800,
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
    parser.add_argument(
        "--blitz-max-pieces",
        type=int,
        default=1600,
        help="maximum pieces to place in --blitz-seed mode",
    )
    parser.add_argument(
        "--blitz-frame-limit",
        type=int,
        default=7200,
        help="frame budget for --blitz-seed mode; default is two minutes at 60 FPS",
    )
    parser.add_argument(
        "--blitz-pc-nodes",
        type=int,
        default=1000,
        help="exact PC search node budget per BLITZ placement",
    )
    parser.add_argument(
        "--blitz-preview-pieces",
        type=int,
        default=5,
        help="number of preview queue pieces visible to BLITZ selectors; default 5",
    )
    parser.add_argument(
        "--blitz-route-replay",
        help="load all visible-prefix PC routes extracted from a simulated replay",
    )
    parser.add_argument(
        "--blitz-route-dir",
        help="load visible-prefix PC routes extracted from every .ttr in this directory",
    )
    parser.add_argument(
        "--blitz-route-json",
        help="load precomputed BLITZ PC route data instead of extracting it at startup",
    )
    parser.add_argument(
        "--blitz-policy-json",
        help="load a precomputed BLITZ visible-state policy JSON",
    )
    parser.add_argument(
        "--blitz-export-routes",
        help="export replay-derived BLITZ PC routes from this .ttr file as JSON",
    )
    parser.add_argument(
        "--blitz-export-routes-out",
        default="blitz_routes.json",
        help="output JSON path for --blitz-export-routes",
    )
    parser.add_argument(
        "--blitz-export-name-prefix",
        default="recorded-pc",
        help="route name prefix used by --blitz-export-routes",
    )
    parser.add_argument(
        "--blitz-export-oracle-transition-lock",
        type=int,
        action="append",
        default=[],
        help=(
            "with --blitz-export-routes, prepend a bounded oracle transition "
            "searched after this replay lock; repeatable"
        ),
    )
    parser.add_argument(
        "--blitz-oracle-transition-lock",
        type=int,
        action="append",
        default=[],
        help=(
            "with --blitz-route-replay, search this replay PC boundary for an "
            "earlier-PC transition and prepend it to the live route library; repeatable"
        ),
    )
    parser.add_argument(
        "--blitz-no-szo",
        action="store_true",
        help="apply the no-S/Z/O first-piece queue option used by some Blitz replays",
    )
    parser.add_argument(
        "--blitz-placements",
        action="store_true",
        help="with --blitz-seed, print one CSV row per selected lock",
    )
    parser.add_argument(
        "--blitz-oracle-chain",
        action="store_true",
        help="with --blitz-seed, greedily chain full-queue oracle PCs instead of the live bot",
    )
    parser.add_argument(
        "--blitz-oracle-chain-max-pcs",
        type=int,
        default=50,
        help="maximum all-clears searched by --blitz-oracle-chain",
    )
    parser.add_argument(
        "--blitz-oracle-chain-max-locks-per-pc",
        type=int,
        default=15,
        help="maximum locks allowed for each PC in --blitz-oracle-chain",
    )
    parser.add_argument(
        "--blitz-oracle-chain-nodes",
        type=int,
        default=20000,
        help="PC search node budget per all-clear in --blitz-oracle-chain",
    )
    parser.add_argument(
        "--blitz-oracle-chain-intermediate",
        action="store_true",
        help="allow bounded intermediate-clear bridge search in --blitz-oracle-chain",
    )
    parser.add_argument(
        "--blitz-oracle-chain-soft-drop",
        action="store_true",
        help="include soft-drop paths in --blitz-oracle-chain legal reconstruction",
    )
    parser.add_argument(
        "--blitz-family-prefix-locks",
        type=int,
        default=0,
        help=(
            "experimental: when no exact PC route matches an empty boundary, "
            "play the best visible same-family prefix of this length; default off"
        ),
    )
    parser.add_argument(
        "--blitz-macro-pc",
        action="store_true",
        help="use route-derived macro policy search before symbolic/adaptive PC search",
    )
    parser.add_argument(
        "--blitz-macro-max-locks",
        type=int,
        default=10,
        help="maximum remaining locks searched by --blitz-macro-pc",
    )
    parser.add_argument(
        "--blitz-macro-candidate-limit",
        type=int,
        default=32,
        help="maximum macro actions expanded per visible state",
    )
    parser.add_argument(
        "--blitz-macro-max-states",
        type=int,
        default=2000,
        help="maximum visible states expanded per macro PC query",
    )
    parser.add_argument(
        "--blitz-macro-min-probability",
        type=float,
        default=1.0,
        help="minimum expected PC probability required by --blitz-macro-pc",
    )
    parser.add_argument(
        "--blitz-macro-no-phase-routes",
        action="store_true",
        help="restrict --blitz-macro-pc boundary candidates to exact/family routes",
    )
    parser.add_argument(
        "--blitz-macro-tail-limit",
        type=int,
        default=2520,
        help=(
            "maximum hidden tails sampled per route macro probability check; "
            "use 0 to enumerate all"
        ),
    )
    parser.add_argument(
        "--blitz-macro-loop-weight",
        type=float,
        default=0.0,
        help=(
            "rank route macros by immediate PC probability plus this weight "
            "times next-boundary route continuation probability"
        ),
    )
    parser.add_argument(
        "--blitz-macro-loop-tail-limit",
        type=int,
        default=420,
        help=(
            "maximum hidden tails sampled when checking a post-PC route "
            "continuation; use 0 to enumerate all"
        ),
    )
    parser.add_argument(
        "--blitz-macro-commit-route",
        action="store_true",
        help="after a route macro lock, keep following that selected route when legal",
    )
    parser.add_argument(
        "--blitz-no-geometric-pc",
        action="store_true",
        help="disable the default geometry-first bottom-four PC selector",
    )
    parser.add_argument(
        "--blitz-geometric-max-locks",
        type=int,
        default=10,
        help="maximum lock horizon used by the geometry-first PC selector",
    )
    parser.add_argument(
        "--blitz-geometric-candidate-limit",
        type=int,
        default=12,
        help="maximum legal first locks scored by the geometry-first PC selector",
    )
    parser.add_argument(
        "--blitz-geometric-tail-limit",
        type=int,
        default=8,
        help=(
            "maximum hidden tails sampled by the geometry-first PC selector; "
            "use 0 to enumerate all"
        ),
    )
    parser.add_argument(
        "--blitz-geometric-min-probability",
        type=float,
        default=0.0,
        help="minimum sampled PC probability required by the geometry-first selector",
    )
    parser.add_argument(
        "--blitz-geometric-max-states",
        type=int,
        default=200,
        help="maximum mask states expanded per geometry-first candidate",
    )
    parser.add_argument(
        "--blitz-slow-fallback",
        action="store_true",
        help="use the older beam-search BLITZ fallback instead of the fast one-ply scorer",
    )
    parser.add_argument(
        "--blitz-symbolic-pc",
        action="store_true",
        help=(
            "use a visible-state symbolic PC policy search before sampled "
            "adaptive heuristics"
        ),
    )
    parser.add_argument(
        "--blitz-symbolic-shape-pc",
        action="store_true",
        help=(
            "use a fast shape-level hidden-tail PC screen before raw symbolic "
            "legal search"
        ),
    )
    parser.add_argument(
        "--blitz-symbolic-max-locks",
        type=int,
        default=10,
        help="maximum PC lock horizon used by --blitz-symbolic-pc",
    )
    parser.add_argument(
        "--blitz-symbolic-candidate-limit",
        type=int,
        default=24,
        help="maximum visible actions expanded per symbolic PC state",
    )
    parser.add_argument(
        "--blitz-symbolic-max-states",
        type=int,
        default=2000,
        help="maximum memoized visible states expanded per symbolic PC query",
    )
    parser.add_argument(
        "--blitz-symbolic-min-probability",
        type=float,
        default=1.0,
        help=(
            "minimum expected PC probability required by --blitz-symbolic-pc; "
            "1.0 requires a guarantee"
        ),
    )
    parser.add_argument(
        "--blitz-symbolic-soft-drop",
        action="store_true",
        help="include sonic-drop/soft-drop paths in symbolic PC legal search",
    )
    parser.add_argument(
        "--blitz-adaptive-pc",
        action="store_true",
        help=(
            "use a live hidden-tail PC setup heuristic before the generic "
            "BLITZ fallback"
        ),
    )
    parser.add_argument(
        "--blitz-adaptive-tree",
        action="store_true",
        help=(
            "with --blitz-adaptive-pc, use a recursive sampled hidden-tail "
            "policy search before the one-step heuristic"
        ),
    )
    parser.add_argument(
        "--blitz-adaptive-unseen-length",
        type=int,
        default=5,
        help="unseen bag-consistent tail length sampled by --blitz-adaptive-pc",
    )
    parser.add_argument(
        "--blitz-adaptive-max-locks",
        type=int,
        default=10,
        help="direct PC horizon used by --blitz-adaptive-pc",
    )
    parser.add_argument(
        "--blitz-adaptive-tree-depth",
        type=int,
        default=3,
        help="visible decision depth used by --blitz-adaptive-tree",
    )
    parser.add_argument(
        "--blitz-adaptive-candidate-limit",
        type=int,
        default=48,
        help="maximum visible setup locks scored by --blitz-adaptive-pc",
    )
    parser.add_argument(
        "--blitz-adaptive-continuation-limit",
        type=int,
        default=48,
        help=(
            "maximum hidden tails sampled by --blitz-adaptive-pc; "
            "use 0 to enumerate all"
        ),
    )
    parser.add_argument(
        "--blitz-adaptive-min-probability",
        type=float,
        default=0.0,
        help="minimum sampled PC coverage required by --blitz-adaptive-pc",
    )
    parser.add_argument(
        "--blitz-adaptive-tree-min-probability",
        type=float,
        default=1.0,
        help="minimum sampled recursive coverage required by --blitz-adaptive-tree",
    )
    parser.add_argument(
        "--blitz-adaptive-tree-intermediate",
        action="store_true",
        help="allow bounded intermediate-clear oracle terminals in --blitz-adaptive-tree",
    )
    parser.add_argument(
        "--blitz-audit-max-locks",
        type=int,
        default=3,
        help="maximum alternate locks searched before a replay PC during oracle audit",
    )
    parser.add_argument(
        "--blitz-audit-nodes",
        type=int,
        default=25,
        help="PC-search node budget per replay state during oracle audit",
    )
    parser.add_argument(
        "--blitz-audit-start-lock",
        type=int,
        default=0,
        help="first replay lock state considered by oracle audit",
    )
    parser.add_argument(
        "--blitz-audit-end-lock",
        type=int,
        help="last replay lock state considered by oracle audit",
    )
    parser.add_argument(
        "--blitz-audit-max-results",
        type=int,
        default=10,
        help="maximum earlier-PC witnesses printed during oracle audit",
    )
    parser.add_argument(
        "--blitz-audit-soft-drop",
        action="store_true",
        help="include sonic-drop/tuck paths in oracle audit; materially slower",
    )
    parser.add_argument(
        "--blitz-audit-boundaries-only",
        action="store_true",
        help="during oracle audit, search only states immediately after recorded PCs",
    )
    parser.add_argument(
        "--blitz-audit-min-reference-locks",
        type=int,
        default=0,
        help="skip replay intervals shorter than this many locks during oracle audit",
    )
    parser.add_argument(
        "--blitz-audit-route-reveals",
        action="store_true",
        help="report when each recorded PC continuation becomes fully visible",
    )
    parser.add_argument(
        "--blitz-audit-coverage-lock",
        type=int,
        help="rank visible first placements by PC coverage at this replay lock boundary",
    )
    parser.add_argument(
        "--blitz-audit-unseen-length",
        type=int,
        default=5,
        help="number of unseen bag-consistent pieces evaluated for first-lock coverage",
    )
    parser.add_argument(
        "--blitz-audit-coverage-horizon",
        type=int,
        default=10,
        help="PC lock horizon used for first-lock coverage evaluation",
    )
    parser.add_argument(
        "--blitz-audit-candidate-limit",
        type=int,
        default=20,
        help="maximum visible first locks evaluated for continuation coverage",
    )
    parser.add_argument(
        "--blitz-audit-continuation-limit",
        type=int,
        default=50,
        help="sample at most this many legal unseen continuations per first lock",
    )
    parser.add_argument(
        "--blitz-audit-verify-candidates",
        action="store_true",
        help="legally reconstruct sampled shape-coverage witnesses into route transitions",
    )
    parser.add_argument(
        "--blitz-audit-witness-limit",
        type=int,
        default=1,
        help="maximum legally verified oracle transition witnesses printed",
    )
    parser.add_argument(
        "--blitz-audit-verification-nodes",
        type=int,
        default=100000,
        help="legal reconstruction node budget per sampled oracle transition witness",
    )
    parser.add_argument(
        "--blitz-audit-geometry-witness-limit",
        type=int,
        default=25,
        help="maximum geometric suffix witnesses tried per sampled oracle tail",
    )
    parser.add_argument(
        "--blitz-pattern-prefix-locks",
        type=int,
        default=2,
        help="number of early placements included in mirrored setup-prefix signatures",
    )
    parser.add_argument(
        "--blitz-pattern-limit",
        type=int,
        default=10,
        help="maximum route phases and three-PC motifs printed in pattern analysis",
    )
    parser.add_argument(
        "--blitz-pattern-witness-limit",
        type=int,
        default=8,
        help="maximum same-phase witness routes printed for a pattern boundary",
    )
    parser.add_argument(
        "--blitz-pattern-boundary",
        help=(
            "with --blitz-pattern-dir, inspect exact and phase-family route examples "
            "for CURRENT,HOLD,PREVIEW,BAG_INDEX; use - for empty hold"
        ),
    )
    parser.add_argument(
        "--blitz-pattern-evaluate-tails",
        type=int,
        default=0,
        help=(
            "with --blitz-pattern-boundary, evaluate family-prefix candidates "
            "against this many unseen bag-consistent tail pieces; default off"
        ),
    )
    parser.add_argument(
        "--blitz-pattern-tail",
        help=(
            "with --blitz-pattern-boundary, evaluate this explicit unseen tail "
            "instead of sampled tails; must be bag-consistent"
        ),
    )
    parser.add_argument(
        "--blitz-pattern-direct-tail-rank",
        action="store_true",
        help="rank visible no-clear first locks against --blitz-pattern-tail",
    )
    parser.add_argument(
        "--blitz-pattern-belief-rank",
        action="store_true",
        help="rank visible first locks with sampled recursive hidden-tail search",
    )
    parser.add_argument(
        "--blitz-pattern-belief-depth",
        type=int,
        default=3,
        help="visible decision depth for --blitz-pattern-belief-rank",
    )
    parser.add_argument(
        "--blitz-pattern-belief-unseen-length",
        type=int,
        help="unseen tail length for --blitz-pattern-belief-rank",
    )
    parser.add_argument(
        "--blitz-pattern-direct-candidate-limit",
        type=int,
        default=20,
        help="maximum visible first locks tested by --blitz-pattern-direct-tail-rank",
    )
    parser.add_argument(
        "--blitz-pattern-direct-candidate-offset",
        type=int,
        default=0,
        help="skip this many visible first locks before direct explicit-tail ranking",
    )
    parser.add_argument(
        "--blitz-pattern-oracle-tail-rank",
        action="store_true",
        help=(
            "rank visible first locks against --blitz-pattern-tail using a "
            "full-information bounded intermediate-clear oracle"
        ),
    )
    parser.add_argument(
        "--blitz-pattern-oracle-horizons",
        default="15,20,25",
        help="comma-separated total lock horizons tried by --blitz-pattern-oracle-tail-rank",
    )
    parser.add_argument(
        "--blitz-pattern-oracle-candidate-limit",
        type=int,
        default=20,
        help="maximum visible first locks tested by --blitz-pattern-oracle-tail-rank",
    )
    parser.add_argument(
        "--blitz-pattern-oracle-candidate-offset",
        type=int,
        default=0,
        help="skip this many visible first locks before oracle explicit-tail ranking",
    )
    parser.add_argument(
        "--blitz-pattern-oracle-candidate-seconds",
        type=float,
        default=10.0,
        help="wall-clock seconds allowed per oracle explicit-tail candidate",
    )
    parser.add_argument(
        "--blitz-pattern-policy-out",
        help=(
            "with --blitz-pattern-boundary, write a small multi-horizon policy "
            "JSON artifact for this full visible boundary"
        ),
    )
    parser.add_argument(
        "--blitz-pattern-policy-unseen-length",
        type=int,
        help=(
            "with --blitz-pattern-boundary, run the policy builder across this "
            "many bag-consistent unseen tail pieces"
        ),
    )
    parser.add_argument(
        "--blitz-pattern-policy-horizons",
        default="10,15",
        help="comma-separated legal recovery horizons tried by the policy builder",
    )
    parser.add_argument(
        "--blitz-pattern-policy-tail-prefix",
        default="",
        help=(
            "restrict policy generation to unseen tails with this prefix; "
            "used for partitioned proofs"
        ),
    )
    parser.add_argument(
        "--blitz-pattern-policy-list-partitions",
        action="store_true",
        help="list unseen-tail partitions instead of running policy generation",
    )
    parser.add_argument(
        "--blitz-pattern-policy-partitioned",
        action="store_true",
        help=(
            "prove each unseen-tail partition separately and export only if one "
            "visible action is proven across every partition"
        ),
    )
    parser.add_argument(
        "--blitz-pattern-policy-partition-length",
        type=int,
        default=1,
        help="unseen-tail prefix length used by --blitz-pattern-policy-list-partitions",
    )
    parser.add_argument(
        "--blitz-pattern-policy-partition-offset",
        type=int,
        default=0,
        help="skip this many hidden-tail partitions before a partitioned proof scan",
    )
    parser.add_argument(
        "--blitz-pattern-policy-partition-limit",
        type=int,
        help="prove at most this many hidden-tail partitions in one scan",
    )
    parser.add_argument(
        "--blitz-pattern-policy-max-tails",
        type=int,
        default=200,
        help="refuse policy generation when unseen tails exceed this count",
    )
    parser.add_argument(
        "--blitz-pattern-policy-candidate-limit",
        type=int,
        default=3,
        help="maximum first-lock candidates evaluated by boundary policy generation",
    )
    parser.add_argument(
        "--blitz-pattern-policy-geometry-nodes",
        type=int,
        default=1000,
        help="geometry screen node budget per policy candidate branch",
    )
    parser.add_argument(
        "--blitz-pattern-policy-verification-nodes",
        type=int,
        default=5000,
        help="legal reconstruction node budget per policy candidate branch",
    )
    parser.add_argument(
        "--blitz-pattern-policy-verification-states",
        type=int,
        default=2000,
        help="seen-state cap for witness-guided policy reconstruction",
    )
    parser.add_argument(
        "--blitz-pattern-policy-clear-signatures",
        default="",
        help=(
            "comma-separated line-clear signatures tried by policy reconstruction, "
            "for example 1+1+2,2+2,1+2+1,4"
        ),
    )
    parser.add_argument(
        "--blitz-pattern-policy-signatures-only",
        action="store_true",
        help="do not fall back to the generic PC solver after policy clear signatures fail",
    )
    parser.add_argument(
        "--blitz-pattern-continuation-limit",
        type=int,
        default=20,
        help="sample at most this many unseen tails during pattern-boundary coverage",
    )
    parser.add_argument(
        "--blitz-pattern-recovery-horizon",
        type=int,
        default=10,
        help="total lock horizon, including first prefix lock, for candidate recovery checks",
    )
    parser.add_argument(
        "--blitz-pattern-recovery-nodes",
        type=int,
        default=1000,
        help="node budget for each bounded candidate recovery check",
    )
    parser.add_argument(
        "--blitz-pattern-recovery-intermediate",
        action="store_true",
        help="with --blitz-pattern-recovery-legal, allow bounded intermediate-clear bridge checks",
    )
    parser.add_argument(
        "--blitz-pattern-recovery-legal",
        action="store_true",
        help=(
            "legally reconstruct candidate recoveries instead of using the fast "
            "geometric shape screen; slower"
        ),
    )
    parser.add_argument(
        "--blitz-pattern-clear-signatures",
        help=(
            "with --blitz-pattern-recovery-legal, try comma-separated nonzero "
            "line-clear sequences such as 1+1+2,2+2,1+2+1 before broad bridge search"
        ),
    )
    parser.add_argument(
        "--blitz-pattern-recovery-beam",
        type=int,
        default=20,
        help="beam width for intermediate candidate recovery checks",
    )
    parser.add_argument(
        "--blitz-pattern-recovery-expansions",
        type=int,
        default=80,
        help="maximum bridge expansions for intermediate candidate recovery checks",
    )
    parser.add_argument(
        "--blitz-pattern-recovery-states",
        type=int,
        default=800,
        help="maximum generated bridge states for intermediate candidate recovery checks",
    )
    parser.add_argument(
        "--blitz-pattern-recovery-suffix-checks",
        type=int,
        default=8,
        help="maximum suffix checks for intermediate candidate recovery checks",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.blitz_export_routes:
        return export_blitz_routes(args)
    if args.blitz_pattern_dir:
        return analyze_blitz_route_patterns(args)
    if args.blitz_audit_replay:
        return audit_blitz_replay(args)
    if args.blitz_rust_policy_out:
        return build_blitz_rust_pc_policy(args)
    if args.blitz_rust_pc_rank:
        return rank_blitz_rust_pc_boundary(args)
    if args.blitz_benchmark > 0 or args.blitz_benchmark_seeds:
        return benchmark_blitz_seeds(args)
    if args.blitz_recovery_benchmark > 0 or args.blitz_recovery_seeds:
        return benchmark_recovery_seeds(args)
    if args.blitz_oracle_chain:
        return run_blitz_oracle_chain(args)
    if args.blitz_rust_bridge_sweep > 0 or args.blitz_rust_bridge_sweep_seeds:
        return run_blitz_rust_bridge_sweep(args)
    if args.blitz_rust_belief_partition_rank:
        return run_blitz_rust_belief_partition_rank(args)
    if args.blitz_rust_belief_rank:
        return run_blitz_rust_belief_rank(args)
    if args.blitz_rust_bridge_rank:
        return run_blitz_rust_bridge_rank(args)
    if args.blitz_rust_bridge:
        return run_blitz_rust_bridge(args)
    if args.blitz_rust_chain:
        return run_blitz_rust_chain(args)
    if args.blitz_seed is not None:
        return play_blitz_seed(args)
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
