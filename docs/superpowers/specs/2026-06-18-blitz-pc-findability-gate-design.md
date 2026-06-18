# Design: Parity/Feasibility-Aware PC-Able Gate + Findability Funnel

> Branch `blitz-family-graph`. Untracked-WIP module, committed locally per task.
> Tests: `py -3 -m unittest`. Builds on the committed PC re-entry (Spec 2b) in
> `ttr/agent/blitz/recovery.py`. Background: handoff
> `docs/superpowers/handoffs/2026-06-18-blitz-pc-findability.md`, memory
> `blitz-recovery-setup`.

## Problem

Committed PC re-entry (`solve_rust_pc_bridge`, queued + executed to all-clear,
cooldown-rate-limited) is correct and cost-safe but **finds nothing**: measured 0
`pc-reentry` locks across full games. The cheap gate
(`recovery._grid_is_pc_able`: `max_height ≤ 6` and `covered_cells ≤ 0`) passes most
low+clean boards, but those boards rarely admit an *exact* PC from the concrete
5-preview queue at the re-entry budget, so the solver returns `None` almost every
time. "Low and clean" ≠ "PC-completable."

We do not yet know whether findability is gated by **recognition** (boards are
genuinely PC-able but the gate/solver misses them) or by **reachability** (the
value layer never builds a PC-able residue, so no PC exists to find). This spec
ships the cheapest experiment that disambiguates the two **and** is a real,
can't-regress improvement.

## The parity insight

A PC fills `L` complete rows = `10L` cells. From a residue with `R` filled cells,
placing `P` tetrominoes: `R + 4P = 10L`. Therefore:

- `R` is always even (`R = 2(5L − 2P)`).
- `R mod 4 = 2L mod 4`. Since `L` (lines the PC clears) is free, **any even `R`
  is parity-compatible** — pure parity filters exactly 50% of boards.
- The sharper, still-O(1) condition is *piece-count feasibility*: a PC is
  reachable within the pieces we can see only if there exists an integer
  `L ≥ max_height` with `(10L − R)` divisible by 4 and
  `P = (10L − R)/4 ∈ [0, available_pieces]`.

Both conditions are **necessary** — they can never reject a board from which a PC
genuinely exists. That soundness property is the design's central guarantee
(contrast the reverted covered-hole prune, which was unsound because intermediate
line clears shift cells down; see `blitz-pc-solver-perf`).

## Goal of this increment

A single probe game whose **funnel** answers recognition-vs-reachability, while
the default gate becomes *stricter and cheaper* (never looser). Success criteria
for the increment:

- Funnel data that classifies the bottleneck.
- Whether `pc-reentry` PCs start firing at all.
- No regression to the ~866K value-layer baseline (the gate only ever removes
  doomed solve attempts; the value fallback is untouched). Mode `off` restores
  exact current behavior.

## Architecture

### 1. New pure module `ttr/agent/blitz/pc_feasibility.py`

No board imports — pure arithmetic, fully unit-testable.

```python
class FeasibilityMode:
    OFF = "off"
    PARITY = "parity"
    PARITY_PIECECOUNT = "parity_piececount"

def pc_feasible(occupied: int, max_height: int, available_pieces: int,
                mode: str) -> bool
def pc_funnel_levels(occupied: int, max_height: int,
                     available_pieces: int) -> tuple[bool, bool]
```

- `pc_feasible`:
  - `OFF` → `True` (no parity constraint; restores current behavior).
  - `PARITY` → `occupied` even.
  - `PARITY_PIECECOUNT` → even **and** ∃ integer `L ≥ max_height` with
    `(10L − occupied) % 4 == 0` and `0 ≤ (10L − occupied)//4 ≤ available_pieces`.
    The `L` search is bounded: `L` ranges
    `max_height .. (occupied + 4·available_pieces)//10`, a handful of values.
- `pc_funnel_levels` returns `(parity_ok, piececount_ok)` so instrumentation
  records every level in one pass, independent of the active gate mode.

`available_pieces` is supplied by the caller as
`preview_pieces + 1 (current) + (1 if allow_hold else 0)` (≈7 at realistic
5-preview).

### 2. Gate wiring (`ttr/agent/blitz/recovery.py`)

- `RecoveryConfig` gains `pc_feasibility_mode: str = FeasibilityMode.PARITY_PIECECOUNT`.
- `_grid_is_pc_able` / `_board_is_pc_able` AND the existing `height ≤
  pc_trigger_height` / `covered_cells ≤ pc_trigger_max_covered` test with
  `pc_feasible(occupied, max_height, available_pieces, mode)`.
- **Cooldown fix falls out for free.** Today a failed `solve_rust_pc_bridge` sets
  a 7-piece cooldown. Because parity/piece-count-fail boards never reach the
  solve (the outer gate is false), they stop burning the cooldown. A genuinely
  PC-able board that previously appeared *during* a cooldown spent on a doomed
  board now gets its solve attempt. This is a plausible net-positive mechanism,
  not merely a filter.

### 3. Funnel instrumentation

A small mutable counter, attached to the policy so the benchmark can read it:

```python
@dataclass
class PcFunnel:
    gate_height_covered: int = 0   # passed existing height/covered check
    gate_parity: int = 0           # + occupied even
    gate_piececount: int = 0       # + piece-count feasible
    solve_attempt: int = 0
    solve_success: int = 0
    solve_fail: int = 0
    cooldown_skip: int = 0
```

`_default_pc_hook` increments these at **every level regardless of the active
mode** (it computes `pc_funnel_levels` for the funnel even when the gate mode
would short-circuit), so one game compares all filters without separate runs.
`RecoveryPolicy` keeps a reference to the `_CommitmentState` and `PcFunnel`
created in `with_defaults`, exposed via an attribute (e.g. `policy.pc_funnel`).

### 4. Benchmark surfacing (`ttr/agent/blitz/benchmark.py`)

`RecoverySeedEvaluation` gains `pc_funnel: tuple[tuple[str, int], ...]`.
`evaluate_recovery_seed` reads `policy.pc_funnel` after the game loop and includes
it. (Today the function constructs the policy locally via
`RecoveryPolicy.with_defaults(config)`, so the reference is already in scope.)

### 5. Knob mirror + probe script

- `BlitzTuning` (`tuning.py`) gains `pc_feasibility_mode: str` (default
  `parity_piececount`) → wired into `to_recovery_config()`.
- Untracked top-level `probe_pc_funnel.py`: runs `evaluate_recovery_seed` on 1–2
  seeds, prints score / pc_count / longest_pc_streak / source_counts / pc_funnel;
  built for `run_in_background`. Run at mode `off` vs `parity_piececount` to read
  the funnel and whether `pc-reentry` finally fires.

## Testing (TDD)

- `tests/test_pc_feasibility.py`:
  - Odd `R` rejected at `parity` and `parity_piececount`; accepted at `off`.
  - `L`-existence cases: residue requiring exactly `available_pieces` pieces
    passes; one piece short of feasible fails.
  - `max_height` lower bound respected (no `L < max_height`).
  - "Never-reject" sanity: a couple of small known-PC-able residues (e.g. an even
    `R` completable with few pieces) return `True`.
- Recovery tests (extend existing recovery test module):
  - Gate honors `pc_feasibility_mode` (odd-`R` board rejected at
    `parity_piececount`, accepted at `off`).
  - Funnel counters increment correctly with fake hooks.
  - **Cooldown is NOT set on a parity-fail board** (the key behavioral
    assertion distinguishing this from the old gate).
- All via `py -3 -m unittest`.

## Reading the result

- Many boards reach `gate_piececount` but `solve_success ≈ 0` →
  **recognition/budget** problem (boards look feasible but the exact solver can't
  find a PC at the re-entry budget) → next lever: budget gridsearch / shape
  steering.
- Few boards reach `gate_parity` → **reachability** problem (value layer never
  builds PC-able residues) → next lever: value-layer steering (Spec 3,
  `family-graph sustain_value`).
- `solve_success > 0` and `pc-reentry` source bucket appears → re-entry is alive;
  proceed to tune it for recurrence.

## Non-goals

- Value-layer steering terms (deferred to Spec 3, gated on the funnel result).
- Solver budget/perf changes.
- Any change to the value fallback or opener path.
- Shape/column-level feasibility (risk of unsoundness; explicitly out).

## Constraints

- Realistic preview (5) for any score claim vs the human replays.
- Keep a full game ~15–20 min; the gate only reduces solve attempts, so runtime
  can only improve.
- Don't regress ~866K; mode `off` is the escape hatch.
