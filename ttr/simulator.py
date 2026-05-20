from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from math import ceil

from . import board as board_mod
from .prng import generate_sequence
from .replay import KeyEvent, Replay


MOVE_KEYS = ("moveLeft", "moveRight")
ROTATE_DELTAS = {"rotateCW": 1, "rotateCCW": -1, "rotate180": 2}


def _frame_delta(value: float | int) -> int:
    return max(1, int(ceil(value)))


def _das_repeat_subframe(replay: Replay, keydown_subframe: float) -> float:
    """Return the subframe used for the first DAS repeat.

    TETR.IO's 0 ARR path is quantized differently from ordinary ARR repeats:
    the instant wall-shift fires at the fractional remainder of the DAS delay
    inside the target frame, not at the original keydown subframe.  This is
    observable in very fast 40L replays with fractional DAS such as 4.6F.
    Non-zero ARR replays keep the keydown subframe, which preserves older
    slower replay reproduction.
    """
    if replay.handling.arr != 0:
        return keydown_subframe
    das = float(replay.handling.das)
    subframe = ceil(das) - das
    if subframe <= 1e-9 or subframe >= 1:
        return keydown_subframe
    return round(subframe, 10)


@dataclass(frozen=True)
class FrameState:
    frame: int
    board: board_mod.Board
    events: tuple[KeyEvent, ...]
    held: tuple[str, ...] = ()


class ReplayTimeline:
    """Cached immutable-enough frame snapshots for random-access replay inspection."""

    def __init__(self, replay: Replay) -> None:
        self.replay = replay
        self.states = self._build_states(replay)
        self.index = 0
        self.lock_frames = self._find_lock_frames()

    @staticmethod
    def _build_states(replay: Replay) -> list[FrameState]:
        simulator = ReplaySimulator(replay)
        states: list[FrameState] = []
        while True:
            state = simulator.step()
            if state is None:
                break
            states.append(FrameState(
                frame=state.frame,
                board=deepcopy(state.board),
                events=state.events,
                held=tuple(sorted(simulator.held)),
            ))
        return states

    def _find_lock_frames(self) -> list[int]:
        lock_frames: list[int] = []
        previous = self.states[0].board.pieces_placed if self.states else 0
        for state in self.states[1:]:
            placed = state.board.pieces_placed
            if placed != previous:
                lock_frames.append(state.frame)
            previous = placed
        return lock_frames

    @property
    def current(self) -> FrameState:
        return self.states[self.index]

    @property
    def total_frames(self) -> int:
        return self.replay.total_frames

    def seek(self, frame: int) -> FrameState:
        if not self.states:
            raise ValueError("replay has no frames")
        bounded = max(0, min(frame, len(self.states) - 1))
        self.index = bounded
        return self.current

    def next_frame(self) -> FrameState:
        return self.seek(self.current.frame + 1)

    def previous_frame(self) -> FrameState:
        return self.seek(self.current.frame - 1)

    def start(self) -> FrameState:
        return self.seek(0)

    def end(self) -> FrameState:
        return self.seek(len(self.states) - 1)

    def next_lock(self) -> FrameState:
        current_frame = self.current.frame
        for frame in self.lock_frames:
            if frame > current_frame:
                return self.seek(frame)
        return self.end()

    def previous_lock(self) -> FrameState:
        current_frame = self.current.frame
        for frame in reversed(self.lock_frames):
            if frame < current_frame:
                return self.seek(frame)
        return self.start()

    def recent_events(self, limit: int = 12) -> tuple[KeyEvent, ...]:
        frame = self.current.frame
        recent = [
            event for event in self.replay.key_events
            if event.frame <= frame
        ]
        recent.sort(key=lambda event: (event.frame, event.subframe))
        return tuple(recent[-limit:])


class ReplaySimulator:
    def __init__(self, replay: Replay, queue_size: int = 300) -> None:
        self.replay = replay
        self.board = board_mod.Board(generate_sequence(replay.seed, queue_size))
        self.frame = -1
        self.held: set[str] = set()
        self.move_next: dict[str, tuple[int, float]] = {}
        self.move_das_active: set[str] = set()
        self.move_press_order: list[str] = []
        self.lock_active = False
        self.lock_frames = 0
        self.events_by_frame: dict[int, list[KeyEvent]] = defaultdict(list)
        for event in replay.key_events:
            self.events_by_frame[event.frame].append(event)

    def step(self) -> FrameState | None:
        next_frame = self.frame + 1
        if next_frame > self.replay.total_frames:
            return None
        self.frame = next_frame
        events = tuple(sorted(self.events_by_frame.get(self.frame, ()), key=lambda e: e.subframe))

        actions: list[tuple[float, str, str]] = []
        for key in MOVE_KEYS:
            next_fire = self.move_next.get(key)
            if next_fire is not None and next_fire[0] == self.frame and key in self.held:
                actions.append((next_fire[1], key, "repeat"))
        for event in events:
            actions.append((event.subframe, event.key, event.type))

        for subframe, key, kind in sorted(actions, key=lambda a: a[0]):
            if kind == "repeat":
                if key not in self.held or self.move_next.get(key) != (self.frame, subframe):
                    continue
                self.move_das_active.add(key)
                self._do_action(key, subframe)
                if self.replay.handling.arr == 0:
                    while self.board.current is not None:
                        before = (self.board.current.row, self.board.current.col)
                        self._do_action(key, subframe)
                        if self.board.current is None:
                            break
                        if (self.board.current.row, self.board.current.col) == before:
                            break
                else:
                    self.move_next[key] = (self.frame + _frame_delta(self.replay.handling.arr), subframe)
            elif kind == "keydown":
                self.held.add(key)
                if key in MOVE_KEYS:
                    if key in self.move_press_order:
                        self.move_press_order.remove(key)
                    self.move_press_order.append(key)
                    self.move_das_active.discard(key)
                    self._do_action(key, subframe)
                    self.move_next[key] = (
                        self.frame + _frame_delta(self.replay.handling.das),
                        _das_repeat_subframe(self.replay, subframe),
                    )
                else:
                    self._do_action(key, subframe)
                    if key in ROTATE_DELTAS:
                        self._pause_active_das(subframe)
            elif kind == "keyup":
                self.held.discard(key)
                if key in MOVE_KEYS:
                    self.move_das_active.discard(key)
                    self.move_next.pop(key, None)
                    if key in self.move_press_order:
                        self.move_press_order.remove(key)

        self._process_held_soft_drop()
        self._process_lock_delay()
        return FrameState(self.frame, self.board, events)

    def run(self) -> board_mod.Board:
        while self.step() is not None:
            pass
        return self.board

    def _reset_lock_delay(self) -> None:
        self.lock_frames = 0

    def _after_spawn(self) -> None:
        self.lock_active = False
        self._reset_lock_delay()
        self._apply_spawn_das()

    def _apply_spawn_das(self) -> None:
        if self.board.current is None:
            return
        if self.replay.handling.arr != 0:
            return
        key = self._active_das_move_key()
        if key is None:
            return
        while self.board.current is not None:
            before = (self.board.current.row, self.board.current.col)
            self._do_action(key, 0.0)
            if self.board.current is None:
                break
            if (self.board.current.row, self.board.current.col) == before:
                break

    def _active_das_move_key(self) -> str | None:
        for key in reversed(self.move_press_order):
            if key in self.held and key in self.move_das_active:
                return key
        return None

    def _pause_active_das(self, subframe: float) -> None:
        if self.replay.handling.dcd <= 0:
            return
        for move_key in MOVE_KEYS:
            if move_key in self.held and move_key in self.move_das_active:
                self.move_next[move_key] = (self.frame + _frame_delta(self.replay.handling.dcd), subframe)

    def _do_action(self, key: str, subframe: float) -> None:
        moved = False
        if key == "moveLeft":
            moved = self.board.move_left()
        elif key == "moveRight":
            moved = self.board.move_right()
        elif key in ROTATE_DELTAS:
            moved = self.board.rotate(ROTATE_DELTAS[key])
        elif key == "softDrop":
            if self.replay.handling.sdf >= 41:
                moved = bool(self.board.sonic_drop())
                if self.board.current is not None and self.board.grounded():
                    self.lock_active = True
                    self._reset_lock_delay()
            else:
                moved = bool(self.board.soft_drop())
        elif key == "hardDrop":
            self.board.hard_drop()
            self._after_spawn()
            return
        elif key == "hold":
            if self.board.do_hold():
                self._after_spawn()
            return

        if moved:
            self._reset_lock_delay()
            if self.lock_active and self.board.current is not None and not self.board.grounded():
                self.lock_active = False

    def _process_held_soft_drop(self) -> None:
        if "softDrop" not in self.held or self.replay.handling.sdf >= 41:
            return
        for _ in range(max(1, self.replay.handling.sdf)):
            if not self.board.soft_drop():
                break
        self._reset_lock_delay()

    def _process_lock_delay(self) -> None:
        if not self.lock_active or self.board.current is None:
            return
        if not self.board.grounded():
            self.lock_active = False
            return
        self.lock_frames += 1
        if self.lock_frames >= 30:
            self.board.lock_current()
            self._after_spawn()


def simulate(replay: Replay) -> board_mod.Board:
    return ReplaySimulator(replay).run()
