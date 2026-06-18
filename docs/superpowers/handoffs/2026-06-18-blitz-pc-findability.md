# Handoff: Solve PC Findability for the BLITZ Bot

> **For the next agent.** This is a cold-start briefing. Read it fully, then read
> the memory file `blitz-recovery-setup.md` (and the linked `blitz-family-graph`,
> `blitz-pc-chaining`, `blitz-committed-opener-chaining`, `blitz-pc-solver-perf`)
> before writing code. Work on branch `blitz-family-graph` in `C:\Users\danie\ttr`.
> Tests run with `py -3 -m unittest` (NOT pytest). The `ttr/agent/blitz/` module is
> intentionally untracked WIP, committed **locally** on this branch only — never
> push or merge. Use the superpowers brainstorming → writing-plans →
> subagent-driven-development workflow; get design approval before implementing.

## Mission

**Make Perfect Clears (PCs) recur throughout a BLITZ game — solve "PC findability"
once and for all.** PCs are the primary score engine (the human replays in
`data/blitz/` reach 1.7–2.4M points by PC-ing most bags; each PC ≈ `3500 × level`
all-clear bonus + a `800 × level` quad + B2B, chained). Our bot currently sits at
~866K because PCs essentially never happen after the opener. Closing that gap is
the whole game.

## Where the bot is now (what works)

A "recovery-setup" policy in `ttr/agent/blitz/recovery.py` (`RecoveryPolicy`):
- **PC primary** at empty boards (opener) via `choose_rust_pc_lock`.
- **Value-driven fallback** for every other piece via `value_policy.choose_value_lock`
  — a Cold-Clear-style beam over `value_eval.py` (board quality, BLITZ-retargeted
  clear rewards, T-slot detection, PC-proximity bias). This is solid: full
  2-minute games, ~866K mean, ~72% of points from tetrises/T-spins/PCs (all-spin
  meta fires, verified). **This is the best working config.**
- **PC re-entry** (committed): on a non-empty "PC-able" board, `solve_rust_pc_bridge`
  finds a full bridge+PC plan, which is committed to a lock queue and executed to
  the all-clear; a cooldown rate-limits failed solves.

Measurement harness: `ttr/agent/blitz/benchmark.py` —
`evaluate_recovery_seed(seed, config=RecoveryConfig())` runs a full game and
returns score / pc_count / longest_pc_streak / source_counts; `random_blitz_seeds`,
`load_replay_baseline("data/blitz")`. A full game is ~800 pieces / ~15–20 min wall.
`BlitzTuning` in `ttr/agent/blitz/tuning.py` is a flat dataclass of the gridsearch
knobs (`pc_trigger_height`, `pc_reentry_bridge_locks`, `pc_reentry_max_states`,
`pc_reentry_cooldown`, beam + key weights) → `.to_recovery_config()`.

## The precise problem

Re-entry PCs almost never fire. Measured (2 seeds, default config): **0 `pc-reentry`
locks**, scores back at ~stage-a (845K / 785K), runtime sane (~15 min). The
committed re-entry is correct and cost-safe — it just finds nothing.

**Root cause: the cheap "PC-able" gate is too loose.** Today's gate
(`recovery._grid_is_pc_able`: `max_height ≤ pc_trigger_height` and
`covered_cells ≤ pc_trigger_max_covered`) passes most low+clean boards, but those
boards rarely admit an **exact** PC from the concrete queue at the re-entry budget
(`max_bridge_locks=2`, `pc_max_states=2000`, 5-preview). So `solve_rust_pc_bridge`
returns None almost every time. (The earlier *stateless* re-entry used the
*optimistic* `choose_rust_pc_bridge_lock`, which fired 26×/game chasing PHANTOM PCs
that never completed — confirming the boards weren't really PC-able.)

In short: **"low and clean" ≠ "PC-completable."** We need the bot to reach (and
recognize) residues from which a PC genuinely exists.

## Why the obvious fixes are insufficient (don't just redo these)

- **Bigger solve budget alone:** worth a gridsearch (lever 1 below), but a PC that
  doesn't exist for the residue's *cell parity/shape* can't be found at any budget.
- **More preview:** the sim knows the full queue, but real BLITZ shows only 5
  preview; solutions that "cheat" with deep preview won't transfer to real play.
  Keep `preview_pieces` realistic (≤ a small cap) for any claim about achievable
  score vs the human replays.
- **Stateless re-entry / commitment:** already done; commitment fixed the thrash.
  The blocker is upstream of execution — it's *reaching/recognizing* PC-able states.

## The key insight to start from: PC parity

A PC fills `L` complete rows = `10·L` cells. Starting from a residue with `R`
filled cells and placing `P` tetrominoes (4 cells each): `R + 4P = 10L`. So
`R ≡ 10L ≡ 2L (mod 4)`, i.e. **`R` must be even, and `R mod 4 ∈ {0, 2}`** (0 when
the PC clears an even number of lines, 2 when odd). This is a *necessary* (cheap,
O(board)) condition the current gate ignores entirely. A **parity-aware gate**
(only attempt a solve when `R` has PC-compatible parity *and* the implied piece
count fits the available preview) would turn ~all wasted solves into a few likely
ones — and, more importantly, points at the deeper fix.

## The deeper fix (the real "once and for all")

The bot must **construct genuinely PC-able residues**, not just survive. This is
the recovery-SETUP model from the family-graph work (read `blitz-family-graph`):
stack so a PC CAN exist next (right parity, completable shape, controllable
`(hold, bag-phase)`), then execute it. Candidate directions to design and test:

1. **Parity/shape-aware PC-able gate** (cheap, start here): gate the solve on PC
   parity + piece-count feasibility, not just height/holes. Measure whether
   re-entries start firing.
2. **Value-layer steering toward PC-able states:** add terms to `value_eval` that
   reward residues with PC-compatible parity and "PC-shaped" surfaces (e.g.
   reachable via the family-graph's known PC-able `(hold, phase)` boundaries), so
   the beam actively *builds* toward a PC instead of generic low+clean. This is the
   deferred "Spec 3" `sustain_value(hold, phase)` term — the family graph
   (`graph_run2.json`, `family_graph.py`, `coverage.py`, `analyze_phases.py`)
   already characterizes which boundaries are PC-able.
3. **Proactive PC-setup planner:** when near a bag boundary, plan a short sequence
   that lands on a known high-coverage PC opener boundary (the project already has
   exact opener coverage tooling — see `blitz-opener-coverage-methodology`,
   `coverage.enumerate_openers`, and the 207/210 OSILZ result) and commit to it.

A rigorous answer probably combines (1) a sound parity/feasibility gate with (2)
value-function steering, validated by measurement.

## Constraints & conventions

- **Realistic preview** for any score claim vs the human replays (they see 5).
- **Runtime:** keep a full game near ~15–20 min (the cooldown + a tight gate are
  what kept committed re-entry cost-safe; don't regress to the 6–8 hr stateless
  blowup).
- **Don't regress** the ~866K value-layer baseline. Re-entry must be net-positive
  or off.
- **TDD**, `py -3 -m unittest`, commit locally per task on `blitz-family-graph`.
- **Measure on the real metric:** mean score over ~10–15 seeds vs the `data/blitz`
  replay distribution (mean ~2.01M, range 1.73–2.42M). Probe 1–2 seeds first
  before any full sweep (full sweeps are multi-hour).

## Success criteria

PCs **recur** (pc_count ≫ 1/game, longest_pc_streak > 1, a real `pc-reentry`
source bucket) and **mean score climbs meaningfully above 866K toward the
1.73–2.42M replay band**, at sane runtime and realistic preview.

## Key files / entry points

- `ttr/agent/blitz/recovery.py` — `RecoveryPolicy`, `_default_pc_hook`,
  `_grid_is_pc_able`/`_board_is_pc_able` (the gate to improve), `_CommitmentState`
  (queue/cooldown), `RecoveryConfig`.
- `ttr/agent/blitz/value_eval.py` / `value_policy.py` — the value brain (where
  steering terms would go).
- `ttr/agent/blitz/rust_core.py` — `solve_rust_pc_bridge` (exact re-entry, returns
  `bridge_locks + pc_locks`), `choose_rust_pc_lock` (opener), `_bottom_region_mask`,
  the coverage/boundary solvers.
- `ttr/agent/blitz/coverage.py`, `family_graph.py` — PC-ability characterization.
- `ttr/agent/blitz/benchmark.py`, `tuning.py` — measurement + gridsearch knobs.
- Specs/plans under `docs/superpowers/specs|plans/2026-06-1*-blitz-*`.

## First concrete step (suggested)

Brainstorm the design with the user. The cheapest experiment to ground everything:
add a **parity/feasibility-aware PC-able gate**, then probe 1–2 seeds to see if
re-entries start firing — this immediately tells you whether findability is gated
by *recognition* (gate) or by the *board never being PC-able* (needs steering). Let
that result steer the deeper work.
