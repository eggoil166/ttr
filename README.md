# ttr — TETR.IO Replay Inspector & 40L Agent

A Python package for parsing TETR.IO `.ttr` replay files, simulating board state
with exact game physics, and running 40-line sprint placement agents.

The timing model is validated against the WestL 13.430 s 40L world-record replay
(`data/0266e1db49f5.ttr`): pieces, lines, and clear mix all match.

---

## Features

- **Replay parser** — reads JSON and gzip `.ttr` files; reconstructs the 7-bag
  piece queue from the replay seed using TETR.IO's PRNG.
- **Board simulator** — full SRS+ rotation system including all JLSTZ and I kick
  tables, hold, sonic drop, hard drop, line clears, and topout detection.
- **Timing model** — reproduces TETR.IO's DAS/ARR/DCD/SDF frame timing, including
  the ARR=0 fractional-DAS edge case where the first wall-shift fires at
  `ceil(DAS) − DAS` subframes after the DAS threshold.
- **CLI viewer** — frame-by-frame text display of board state, events, and piece
  info (`--play`); or a Textual TUI with colored piece blocks, recent inputs, and
  agent-selected optimal-placement overlay (`--tui`).
- **Agent** — A\* quad-stack 40L solver and beam-search any-clear 40L solver with
  configurable depth, width, and heuristic weights.
- **Experiment runner** — `simulate_agent_variants.py` benchmarks named agent
  variants across multiple seeds and prints per-trial and summary CSV.

---

## Requirements

- Python ≥ 3.11
- [`textual`](https://github.com/Textualize/textual) ≥ 0.80 (TUI mode only)

[`uv`](https://github.com/astral-sh/uv) is recommended; a `uv.lock` is included.

---

## Installation

```sh
# with uv (recommended)
uv sync
python main.py --help

# with pip
pip install -e .
python main.py --help
```

---

## Usage

### CLI flags

| Flag | Description |
|------|-------------|
| `--verify` | Simulate the full replay and compare pieces, lines, and clear mix against replay metadata. Exits 0 on match. |
| `--placements` | Print every reconstructed piece lock: index, piece, rotation, row, column, and lines cleared. |
| `--play` | Open a keypress-per-frame terminal viewer. Press any key to advance, `q` to quit. |
| `--tui` | Open the Textual TUI: colored board, recent-input log, and optimal next-lock panel. |
| `--rows N` | Number of board rows to render in `--play` mode (default 40, capped at 40). |
| `--seed N` | Generate a queue from seed `N` and open the agent frame viewer. |
| `--seed-placements` | With `--seed`, print the selected lock sequence instead of opening the viewer. |

### Examples

```sh
python main.py data/0266e1db49f5.ttr --verify
python main.py data/b08e3ee0e89b.ttr --placements
python main.py data/0266e1db49f5.ttr --play --rows 20
python main.py data/0266e1db49f5.ttr --tui
python main.py --seed 550069346 --max-pieces 260
python main.py --seed 550069346 --max-pieces 260 --seed-placements
```

### TUI key bindings

| Key | Action |
|-----|--------|
| `→` / `←` | Next / previous frame |
| `↓` / `↑` | Next / previous piece lock |
| `PgUp` / `PgDn` | Scroll the field |
| `Home` / `End` | Jump to start / end |
| `q` | Quit |

### Agent variant experiment

```sh
python simulate_agent_variants.py --seeds 1 2 3 4 5 --max-pieces 180
```

Prints two CSV blocks: one row per `(variant, seed)` trial, then a summary row
per variant with completion rate and averages for lines, pieces, keypresses, and
frames.

### Tests

```sh
python -m unittest discover -v
```

---

## Architecture

| Module | Role |
|--------|------|
| `ttr.replay` | `.ttr` file parser; replay metadata, key events, seed extraction |
| `ttr.prng` | TETR.IO 7-bag PRNG — reconstructs piece queues from replay seeds |
| `ttr.board` | `Board` class: SRS+ piece data, kick tables, all move/rotate/lock actions |
| `ttr.simulator` | Frame engine: applies key events with DAS/ARR/DCD/SDF timing per frame |
| `ttr.cli` | Argument parsing and entry point for all CLI modes |
| `ttr.tui` | `ReplayTui` (Textual): board renderer, optimal-lock overlay, panel layout |
| `ttr.agent.input_planner` | BFS over legal key sequences to reach every reachable lock position |
| `ttr.agent.search` | `astar_40l_quad` and `beam_search_40l_any` search policies |
| `ttr.agent.heuristic` | Board evaluation: quad-stack quality, well column, surface scoring |
| `ttr.agent.cost` | Board grid signature for A\* duplicate detection |
| `ttr.agent.placer` | Cell-coordinate utilities for rendering and overlap checks |
| `ttr.agent.sprint` / `zen` | Strategy runners: drive the agent for a full game and return metrics |
| `ttr.agent.experiment` | Named variant registry and multi-seed benchmark harness |

### Timing model detail

TETR.IO's ARR=0 mode does not mean zero delay between wall-shifts. With a DAS
value like 4.6, the first shift fires at subframe `ceil(4.6) − 4.6 = 0.4` after
the DAS threshold is crossed, and subsequent shifts fire every 1/`ARR` subframes
(or every subframe when ARR = 0). Reproducing this detail is necessary to match
the WestL replay's input ordering exactly.

---

## Verified Replays

| File | Player | Time | Pieces | Lines | Clear mix |
|------|--------|------|--------|-------|-----------|
| `data/0266e1db49f5.ttr` | WestL | 13.430 s | 101 | 40 | 6 singles / 5 doubles / 0 triples / 6 quads |
| `data/b08e3ee0e89b.ttr` | — | — | 103 | 40 | — |

Run `--verify` on either file to confirm the simulation matches.

---

## Agent

### `astar_40l_quad`

A\* search constrained to quad (4-line clear) stacks. The cost function counts
keypresses (`kappa`); the admissible heuristic is
`ceil((40 − lines_cleared) / 4)` remaining quad locks. The search returns the
first lock of the best discovered terminal path, or the best frontier lock if the
expansion budget is exhausted, making it usable as a receding-horizon controller.

### `beam_search_40l_any`

Beam search that allows any line-clear size. Each candidate is scored by a
completion-first metric: `lines × 10 000 − remaining × 2 000 − pieces × 80 −
kappa × 6 − frames × 0.8 + board_quality`. Depth and width are configurable;
the TUI uses `depth=2, width=80` for interactive latency.

### Variant experiments

`simulate_agent_variants.py` runs named agent configurations (defined in
`ttr.agent.experiment.default_variants`) over a set of random seeds. Metrics
reported per trial: `completed`, `lines`, `pieces`, `kappa`, `frames`, `quads`.
Summary metrics add `completed_avg_pieces`, `completed_avg_kappa`, and
`completed_avg_frames` over completed runs only.

### Seed play

`python main.py --seed N` runs the sprint agent directly from a generated TETR.IO
7-bag queue and opens the same Textual-style viewer used by replay mode: colored
field, recent inputs, status, legend, and optimal next-lock panel. Use the same
navigation keys as replay TUI. Add `--seed-placements` to print one CSV-style
move row per lock instead.

By default this uses the same receding-horizon any-clear policy as the agent
smoke tests (`--agent-mode any --beam-depth 1 --beam-width 40`). Seed play uses
bot handling settings when scoring lock paths and building the frame timeline;
the defaults match the WestL replay's fast 60 FPS handling (`--arr 0 --das 4.6
--dcd 0 --sdf 41`). The board has the standard single hold slot and agent
decisions are constrained to the current piece plus the next five preview
pieces. The hidden generated queue is still kept by the simulator and revealed
only as pieces are placed.
