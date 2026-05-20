from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import ceil

from ttr.board import Board
from ttr.prng import generate_sequence
from ttr.replay import KeyEvent
from ttr.simulator import FrameState

from .cost import WESTL_HANDLING, HandlingProfile
from .sprint import choose_agent_lock


@dataclass(frozen=True)
class SeedPlayConfig:
    seed: int
    queue_len: int = 360
    max_pieces: int = 260
    well_col: int = 9
    agent_mode: str = "any"
    beam_depth: int = 1
    beam_width: int = 40
    astar_budget: int = 2000
    allow_hold: bool = True
    handling: HandlingProfile = WESTL_HANDLING


def build_seed_frames(config: SeedPlayConfig) -> list[FrameState]:
    board = Board(generate_sequence(config.seed, config.queue_len))
    frames = [FrameState(0, deepcopy(board), (), ())]
    frame = 0
    while board.current is not None and board.lines_cleared < 40:
        if board.pieces_placed >= config.max_pieces:
            break
        lock = choose_agent_lock(
            board,
            well_col=config.well_col,
            mode=config.agent_mode,
            beam_depth=config.beam_depth,
            beam_width=config.beam_width,
            allow_hold=config.allow_hold,
            astar_budget=config.astar_budget,
            handling=config.handling,
        )
        if lock is None:
            break
        inputs = lock.input_sequence
        input_index = 0
        while input_index < len(inputs):
            key = inputs[input_index]
            if key in ("moveLeft", "moveRight"):
                run = 1
                while input_index + run < len(inputs) and inputs[input_index + run] == key:
                    run += 1
                frame += 1
                board.apply_key(key)
                event = KeyEvent(frame=frame, subframe=0.0, type="keydown", key=key)
                frames.append(FrameState(frame, deepcopy(board), (event,), (key,)))
                if run > 1:
                    repeat_frame = frame + max(1, ceil(config.handling.das)) - 1
                    while frame < repeat_frame:
                        frame += 1
                        frames.append(FrameState(frame, deepcopy(board), (), (key,)))
                    repeat_events: list[KeyEvent] = []
                    for repeat_index in range(1, run):
                        board.apply_key(key)
                        repeat_events.append(KeyEvent(
                            frame=frame,
                            subframe=repeat_index / run,
                            type="keydown",
                            key=key,
                        ))
                    frames[-1] = FrameState(frame, deepcopy(board), tuple(repeat_events), (key,))
                input_index += run
                continue

            frame += 1
            board.apply_key(key)
            event = KeyEvent(frame=frame, subframe=0.0, type="keydown", key=key)
            frames.append(FrameState(frame, deepcopy(board), (event,), ()))
            input_index += 1
    return frames
