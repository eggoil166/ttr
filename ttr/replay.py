from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class Handling:
    arr: float
    das: float
    dcd: int
    sdf: int
    safelock: bool
    cancel: bool
    may20g: bool
    irs: str
    ihs: str


@dataclass(frozen=True)
class KeyEvent:
    frame: int
    subframe: float
    type: Literal["keydown", "keyup"]
    key: str
    hoisted: bool = False


@dataclass(frozen=True)
class GarbageEvent:
    frame: int
    lines: int
    column: int


@dataclass(frozen=True)
class Replay:
    replay_id: str
    gamemode: str
    timestamp: str
    username: str
    seed: int
    handling: Handling
    total_frames: int
    key_events: list[KeyEvent]
    garbage_events: list[GarbageEvent]
    pieces_placed: int
    lines_cleared: int
    clear_stats: dict[str, int]
    final_time_ms: int
    inputs: int
    allow_180: bool
    spin_bonuses: str
    nolockout: bool
    pro: bool
    stride: bool
    no_szo: bool
    score: int = 0
    level: int = 1
    level_lines: int = 0
    level_lines_needed: int = 0
    combo: int = 0
    topcombo: int = 0
    btb: int = 0
    topbtb: int = 0
    tspins: int = 0
    levels: bool = False
    levelspeed: float = 0.0
    levelgbase: float = 0.0
    levelgspeed: float = 0.007
    gravity_may20g: bool = True


def load_ttr(path: str | Path) -> Replay:
    data = Path(path).read_bytes()
    try:
        raw = json.loads(data)
    except json.JSONDecodeError:
        raw = json.loads(gzip.decompress(data))

    opts = raw["replay"]["options"]
    handling_raw = opts["handling"]
    handling = Handling(
        arr=handling_raw["arr"],
        das=handling_raw["das"],
        dcd=handling_raw["dcd"],
        sdf=handling_raw["sdf"],
        safelock=handling_raw["safelock"],
        cancel=handling_raw["cancel"],
        may20g=handling_raw["may20g"],
        irs=handling_raw.get("irs", "tap"),
        ihs=handling_raw.get("ihs", "tap"),
    )

    key_events: list[KeyEvent] = []
    garbage_events: list[GarbageEvent] = []
    for event in raw["replay"]["events"]:
        event_type = event["type"]
        if event_type in ("keydown", "keyup"):
            event_data = event["data"]
            key_events.append(KeyEvent(
                frame=event["frame"],
                subframe=event_data["subframe"],
                type=event_type,
                key=event_data["key"],
                hoisted=event_data.get("hoisted", False),
            ))
        elif event_type == "garbage":
            event_data = event["data"]
            garbage_events.append(GarbageEvent(
                frame=event["frame"],
                lines=event_data.get("lines", 1),
                column=event_data.get("column", 0),
            ))

    stats = raw["replay"]["results"]["stats"]
    return Replay(
        replay_id=raw["id"],
        gamemode=raw["gamemode"],
        timestamp=raw["ts"],
        username=raw["users"][0]["username"],
        seed=opts["seed"],
        handling=handling,
        total_frames=raw["replay"]["frames"],
        key_events=key_events,
        garbage_events=garbage_events,
        pieces_placed=stats["piecesplaced"],
        lines_cleared=stats["lines"],
        clear_stats=dict(stats.get("clears", {})),
        final_time_ms=stats["finaltime"],
        inputs=stats["inputs"],
        allow_180=opts.get("allow180", False),
        spin_bonuses=opts.get("spinbonuses", "T-spins"),
        nolockout=opts.get("nolockout", False),
        pro=opts.get("pro", False),
        stride=opts.get("stride", False),
        no_szo=opts.get("no_szo", False),
        score=stats.get("score", 0),
        level=stats.get("level", 1),
        level_lines=stats.get("level_lines", 0),
        level_lines_needed=stats.get("level_lines_needed", 0),
        combo=stats.get("combo", 0),
        topcombo=stats.get("topcombo", 0),
        btb=stats.get("btb", 0),
        topbtb=stats.get("topbtb", 0),
        tspins=stats.get("tspins", 0),
        levels=opts.get("levels", False),
        levelspeed=opts.get("levelspeed", 0.0),
        levelgbase=opts.get("levelgbase", 0.0),
        levelgspeed=opts.get("levelgspeed", 0.007),
        gravity_may20g=opts.get("gravitymay20g", True),
    )


def summary(replay: Replay) -> str:
    h = replay.handling
    return "\n".join((
        f"Replay:  {replay.replay_id} ({replay.gamemode})",
        f"Player:  {replay.username} @ {replay.timestamp}",
        f"Frames:  {replay.total_frames} ({replay.final_time_ms / 1000:.2f}s)",
        f"Result:  {replay.pieces_placed} pieces, {replay.lines_cleared} lines",
        f"Score:   {replay.score}  Level {replay.level}",
        f"Inputs:  {replay.inputs} keypresses",
        f"Seed:    {replay.seed}",
        f"Handling ARR={h.arr} DAS={h.das} DCD={h.dcd} SDF={h.sdf} "
        f"safelock={h.safelock} may20g={h.may20g}",
        f"Options:  allow180={replay.allow_180} nolockout={replay.nolockout} "
        f"pro={replay.pro} stride={replay.stride} no_szo={replay.no_szo}",
    ))
