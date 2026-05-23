from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from math import floor

from . import board as board_mod
from .prng import generate_sequence
from .replay import KeyEvent, Replay


MOVE_KEYS = ("moveLeft", "moveRight")
ROTATE_DELTAS = {"rotateCW": 1, "rotateCCW": -1, "rotate180": 2}
BOARD_WIDTH = 10
LOCK_TIME_FRAMES = 30.0
DROP_FRACTION_THRESHOLD = 0.04
SPAWN_SOFT_DROP_FRACTION_THRESHOLD = 1.0 / 30.0
BLITZ_LEVEL_TOTALS = (
    0,
    3,
    8,
    15,
    24,
    35,
    48,
    63,
    80,
    99,
    120,
    144,
    170,
    198,
    228,
    260,
)

@dataclass(frozen=True)
class FrameState:
    frame: int
    board: board_mod.Board
    events: tuple[KeyEvent, ...]
    held: tuple[str, ...] = ()


@dataclass
class ShiftState:
    held: bool
    arr: float
    das: float
    direction: int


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
        queue_size = max(queue_size, replay.pieces_placed + 50)
        self.board = board_mod.Board(
            generate_sequence(replay.seed, queue_size, no_szo=replay.no_szo)
        )
        self.frame = -1
        self.gravity_accumulator = 0.0
        self._gravity_y_frac = 0.0
        self.subframe = 0.0
        self.input_soft_drop = False
        self.input_hold = False
        self.input_rotate_ccw = False
        self.input_rotate_cw = False
        self.input_rotate_180 = False
        self.held: set[str] = set()
        self.left_shift = ShiftState(False, float(replay.handling.arr), 0.0, -1)
        self.right_shift = ShiftState(False, float(replay.handling.arr), 0.0, 1)
        self.last_shift = -1
        self.lock_active = False
        self.lock_frames = 0.0
        self.events_by_frame: dict[int, list[KeyEvent]] = defaultdict(list)
        for event in replay.key_events:
            self.events_by_frame[event.frame].append(event)

    def step(self) -> FrameState | None:
        next_frame = self.frame + 1
        if next_frame > self.replay.total_frames:
            return None
        self.frame = next_frame
        self.subframe = 0.0
        events = tuple(sorted(self.events_by_frame.get(self.frame, ()), key=lambda e: e.subframe))

        for event in events:
            self._process_subframe(event.subframe)
            if event.type == "keydown":
                self._key_down(event)
            elif event.type == "keyup":
                self._key_up(event)

        self._process_subframe(1.0)
        return FrameState(self.frame, self.board, events)

    def run(self) -> board_mod.Board:
        while self.step() is not None:
            pass
        return self.board

    def _reset_lock_delay(self) -> None:
        self.lock_frames = 0.0

    def _after_spawn(self) -> None:
        spawn_soft_drop_adjust = (
            1 if self._gravity_y_frac >= SPAWN_SOFT_DROP_FRACTION_THRESHOLD else 0
        )
        self.lock_active = False
        self._reset_lock_delay()
        self.gravity_accumulator = 0.0
        self._apply_spawn_rotation_and_hold()
        if self.board.current is not None and self._is_20g():
            if self.input_soft_drop:
                self.board.sonic_drop(sd_cell_adjust=spawn_soft_drop_adjust)
            else:
                self.board.gravity_drop()
        self._gravity_y_frac = 0.0

    def _apply_spawn_rotation_and_hold(self) -> None:
        if self.board.current is None:
            return
        if self.replay.handling.irs == "hold":
            irs = 0
            if self.input_rotate_ccw:
                irs -= 1
            if self.input_rotate_cw:
                irs += 1
            if self.input_rotate_180:
                irs += 2
            if irs:
                self.board.rotate(irs)
        if self.replay.handling.ihs == "hold" and self.input_hold:
            if self.board.do_hold():
                self._after_spawn()

    def _key_down(self, event: KeyEvent) -> None:
        key = event.key
        self.held.add(key)
        if key == "moveLeft":
            self._activate_shift(self.left_shift, event.hoisted)
            self._internal_shift()
        elif key == "moveRight":
            self._activate_shift(self.right_shift, event.hoisted)
            self._internal_shift()
        elif key == "softDrop":
            self.input_soft_drop = True
        elif key == "rotateCCW":
            self.input_rotate_ccw = True
            self._rotate(-1)
        elif key == "rotateCW":
            self.input_rotate_cw = True
            self._rotate(1)
        elif key == "rotate180":
            self.input_rotate_180 = True
            if self.replay.allow_180:
                self._rotate(2)
        elif key == "hardDrop":
            if self.board.current is not None:
                self.board.hard_drop(hd_cell_adjust=self._spawn_offset_adjust())
                self._after_spawn()
        elif key == "hold":
            self.input_hold = True
            if self.board.current is not None and self.board.do_hold():
                self._after_spawn()

    def _key_up(self, event: KeyEvent) -> None:
        key = event.key
        self.held.discard(key)
        if key == "moveLeft":
            self.left_shift.held = False
            self.left_shift.das = 0.0
            if self.right_shift.held:
                self.last_shift = self.right_shift.direction
            if self.replay.handling.cancel:
                self.right_shift.arr = float(self.replay.handling.arr)
                self.right_shift.das = 0.0
        elif key == "moveRight":
            self.right_shift.held = False
            self.right_shift.das = 0.0
            if self.left_shift.held:
                self.last_shift = self.left_shift.direction
            if self.replay.handling.cancel:
                self.left_shift.arr = float(self.replay.handling.arr)
                self.left_shift.das = 0.0
        elif key == "softDrop":
            self.input_soft_drop = False
        elif key == "rotateCCW":
            self.input_rotate_ccw = False
        elif key == "rotateCW":
            self.input_rotate_cw = False
        elif key == "rotate180":
            self.input_rotate_180 = False
        elif key == "hold":
            self.input_hold = False

    def _activate_shift(self, shift: ShiftState, hoisted: bool) -> None:
        shift.held = True
        shift.das = max(0.0, float(self.replay.handling.das) - float(self.replay.handling.dcd)) if hoisted else 0.0
        shift.arr = float(self.replay.handling.arr)
        self.last_shift = shift.direction

    def _process_subframe(self, target: float) -> None:
        target = max(0.0, min(1.0, target))
        if target <= self.subframe:
            return
        delta = target - self.subframe
        self._process_all_shift(delta)
        self._process_fall(delta)
        self.subframe = target

    def _process_all_shift(self, delta: float) -> None:
        self._process_shift(self.left_shift, delta)
        self._process_shift(self.right_shift, delta)

    def _process_shift(self, shift: ShiftState, delta: float) -> None:
        if not shift.held or self.last_shift != shift.direction:
            return
        das = float(self.replay.handling.das)
        arr = float(self.replay.handling.arr)
        charge_delta = max(0.0, delta - max(0.0, das - shift.das))
        shift.das = min(shift.das + delta, das)
        if shift.das < das:
            return
        if self.board.current is None:
            return
        shift.arr += charge_delta
        if shift.arr < arr:
            return
        repeats = BOARD_WIDTH if arr == 0 else floor(shift.arr / arr)
        if arr != 0:
            shift.arr -= arr * repeats
        for _ in range(repeats):
            self._internal_shift()

    def _spawn_offset_adjust(self) -> int:
        if self._gravity_y_frac >= DROP_FRACTION_THRESHOLD:
            return 1
        if self.input_soft_drop and self.gravity_accumulator >= DROP_FRACTION_THRESHOLD:
            return 1
        return 0

    def _internal_shift(self) -> bool:
        if self.board.current is None:
            return False
        moved = self.board.move_left() if self.last_shift < 0 else self.board.move_right()
        if moved:
            self._reset_lock_delay()
            if self.board.current is not None and self._is_20g():
                if self.input_soft_drop:
                    self.board.sonic_drop(sd_cell_adjust=self._spawn_offset_adjust())
                else:
                    self.board.gravity_drop()
            if self.lock_active and self.board.current is not None and not self.board.grounded():
                self.lock_active = False
        return moved

    def _rotate(self, delta: int) -> None:
        if self.board.current is None:
            return
        if self.board.rotate(delta):
            self._reset_lock_delay()
            if self.lock_active and self.board.current is not None and not self.board.grounded():
                self.lock_active = False
            if self.board.current is not None and self._is_20g():
                if self.input_soft_drop:
                    self.board.sonic_drop(sd_cell_adjust=self._spawn_offset_adjust())
                else:
                    self.board.gravity_drop()
            self._internal_dcd()

    def _internal_dcd(self) -> None:
        if self.replay.handling.dcd <= 0:
            return
        self.left_shift.das = min(
            self.left_shift.das,
            max(0.0, float(self.replay.handling.das) - float(self.replay.handling.dcd)),
        )
        self.left_shift.arr = float(self.replay.handling.arr)
        self.right_shift.das = min(
            self.right_shift.das,
            max(0.0, float(self.replay.handling.das) - float(self.replay.handling.dcd)),
        )
        self.right_shift.arr = float(self.replay.handling.arr)

    def _blitz_level(self) -> int:
        level = 1
        for index, threshold in enumerate(BLITZ_LEVEL_TOTALS[1:], start=2):
            if self.board.lines_cleared < threshold:
                return level
            level = index
        return level

    def _gravity_g(self) -> float:
        if self.replay.gamemode != "blitz" or not self.replay.levels:
            return 0.0
        level = self._blitz_level()
        base = self.replay.levelgbase
        speed = self.replay.levelgspeed
        denom = max(1e-9, base - (level - 1) * speed) ** (level - 1)
        return (1.0 / 60.0) / denom

    def _is_20g(self) -> bool:
        if self.board.current is None:
            return False
        if self.input_soft_drop:
            return self.replay.handling.sdf == 41
        return self._gravity_g() >= 20 and self.replay.gravity_may20g

    def _process_fall(self, delta: float) -> None:
        if self.board.current is None:
            return

        if self.input_soft_drop:
            if self.replay.handling.sdf == 41:
                cells = 400.0 * delta
            else:
                cells = max(self._gravity_g() * self.replay.handling.sdf * delta, 0.05 * self.replay.handling.sdf * delta)
            use_soft_drop = True
        else:
            cells = self._gravity_g() * delta
            use_soft_drop = False

        use_instant_sd = use_soft_drop and self.replay.handling.sdf == 41

        if cells <= 0:
            self._process_lock_delay(delta)
            return

        old_row = self.board.current.row if not use_instant_sd else None

        self.gravity_accumulator += cells
        steps = int(self.gravity_accumulator)
        self.gravity_accumulator -= steps
        for _ in range(steps):
            dropped = self.board.soft_drop() if use_soft_drop else self.board.gravity_drop(1)
            if not dropped:
                self._process_lock_delay(delta)
                break
            if self.board.current is None:
                break
        else:
            self._process_lock_delay(delta)

        if not use_instant_sd and self.board.current is not None and old_row is not None:
            if self.board.current.row != old_row or not self.board.grounded():
                self._gravity_y_frac = self.gravity_accumulator

    def _process_lock_delay(self, delta: float) -> None:
        if self.board.current is None:
            return
        if not self.board.grounded():
            self.lock_active = False
            self._reset_lock_delay()
            return
        self.lock_active = True
        self.lock_frames += delta
        if self.lock_frames > LOCK_TIME_FRAMES:
            self.board.lock_current()
            self._after_spawn()


def simulate(replay: Replay) -> board_mod.Board:
    return ReplaySimulator(replay).run()
