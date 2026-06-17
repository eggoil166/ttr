# BLITZ PC Re-Entry from PC-able Boards — Design (Phase 2, Spec 2)

Date: 2026-06-17
Branch: `blitz-family-graph`
Status: approved for planning

## Background

Spec 1 built a Cold-Clear-style value-driven recovery layer
(`ttr/agent/blitz/value_eval.py`, `value_policy.py`) wired as `RecoveryPolicy`'s
fallback. It fixed the top-out: stage (a) (value layer only, PC disabled) scores
~866K mean over a full 2-minute game vs the old 68K/27s-death, with ~72% of clear
points from tetrises/T-spins/PCs (the all-spin meta fires). See memory
`blitz-recovery-setup.md`.

But **stage (b) (full policy, PC enabled) ≈ stage (a)** — PCs essentially never
fire (a measured game produced 0 PCs and an identical score). Root cause: the PC
hook (`_default_pc_hook` in `recovery.py`) only attempts a PC when the board is
**literally empty** (`_occupied_cell_count(board) == 0`), which happens **once at
the opener** and never again, because the value layer always keeps the board
non-empty. PCs are the primary score engine (the replays reach 1.7–2.4M by
PC-ing most bags), so an inert PC path caps us at ~866K.

## Goal

Make PC attempts **recur throughout the game** by triggering them whenever the
board is **PC-able** (low, clean residue), not only when empty — closing the
recovery-setup loop. Success metric (unchanged): average real BLITZ score over
seeds, vs the `data/blitz` replay band (1.73–2.42M). Concretely, Spec 2 succeeds
if PCs recur (longest streak > 1, PC count ≫ 0.7/game) and mean score climbs
meaningfully above the ~866K stage-(a) baseline.

## Key technical facts (verified)

- `choose_rust_pc_lock` is an **empty-board opener solver**: it passes only
  `(current, hold, preview, bag_index)` to the Rust ranker and ignores the
  board's filled cells. It cannot PC from a non-empty board — hence the existing
  `at_empty` gate.
- The **non-empty PC solver is the bridge machinery**:
  `choose_rust_pc_bridge_lock` (`rust_core.py`) builds its initial mask from
  `_bottom_region_mask(board, pc_max_lines)` and finds a first lock that re-enters
  an exact PC from the *current* residue, optionally via a short non-clearing
  bridge. It returns a `RustPcBridgeCoverageCandidate` (`.lock`, `.solved_tails`,
  `.tested_tails`, `.solved_probability`). This is the recovery-setup re-entry
  primitive; it was wired as the Phase-1 `bridge_hook` and disabled by default in
  Spec 1 for being per-piece-expensive.
- `value_eval` provides cheap board features: `max_height(grid)` (via
  `..heuristic`), `covered_cells(grid)`, `choose_well`, etc., operating on
  `lock.new_grid` / a board's grid.
- `RecoveryPolicy.choose` precedence is PC-hook → bridge-hook → fallback-hook;
  `_default_pc_hook(board, config, state)` holds the empty-only trigger and the
  `_CommitmentState` commit/continue logic; the value fallback is unchanged.

## Architecture

A single change in concept: **broaden the PC trigger and add a gated re-entry
path**, reusing existing solvers. No new solver, no change to the value layer.

### 1. Cheap PC-able gate (`recovery.py`, pure-Python, per piece)

`_board_is_pc_able(board, config) -> bool`: True when the current residue is
plausibly completable into a PC —
`max_height(grid) <= config.pc_trigger_height` AND
`covered_cells(grid) <= config.pc_trigger_max_covered`. Computed from
`visible_player_board(board)`'s grid via the `value_eval` helpers. This runs every
piece but is O(board) cheap; it gates whether any Rust PC search runs at all.

### 2. Two-tier PC trigger in `_default_pc_hook`

Replace the `at_empty`-only logic with:
1. **Committed continuation** (unchanged): if `state.active`, continue via
   `choose_rust_pc_continuation_lock`.
2. **Empty board** → `choose_rust_pc_lock` (opener PC), commit on success
   (unchanged path).
3. **Non-empty AND `_board_is_pc_able`** → `choose_rust_pc_bridge_lock` (re-entry
   PC from the residue, `max_bridge_locks` small). On success, emit its first lock
   with source `"pc-reentry:{solved}/{tested}"` and commit to the resulting PC.
4. Otherwise return None (value fallback handles the piece).

`disable_pc` still short-circuits to None at the top (stage-(a) measurement).

### 3. Commitment for re-entry

`choose_rust_pc_bridge_lock` returns a coverage candidate (first lock only). To
commit the rest of the PC, the re-entry path uses the **same continuation
discipline** as the opener: after emitting the first lock, set `_CommitmentState`
from the bridge result's PC signature/goal-locks so subsequent pieces complete via
`choose_rust_pc_continuation_lock`. Because the bridge candidate exposes only the
first lock (not the full plan signature), the simplest sound commitment is:
re-evaluate the PC-able trigger each piece and re-solve the (now shorter) re-entry
until an all-clear occurs — i.e. **stateless re-entry**: each piece, if PC-able,
attempt the bridge re-entry; because each emitted lock fills the residue toward
complete lines, successive re-solves should make progress and walk into the PC
over consecutive pieces. Commitment state is therefore optional for Spec 2; prefer
the stateless form for simplicity. Add explicit commitment (lock the chosen PC's
signature/goal and complete it via `choose_rust_pc_continuation_lock`) only if
measurement shows the per-piece re-solve is **too slow** OR **thrashes** — i.e. it
keeps switching to a different PC and fails to converge to an all-clear (detectable
as PC-able stretches that never produce an `all_clear`). Implement stateless first;
the measurement will show whether commitment is needed.

### 4. Config (`RecoveryConfig`)

Add: `pc_trigger_height: int = 6`, `pc_trigger_max_covered: int = 0`,
`pc_reentry_bridge_locks: int = 2`, `pc_reentry_max_states: int = 2000` (a modest
per-call budget so each gated attempt is bounded). The existing bridge budget
fields (`bridge_beam_width`, `bridge_candidate_limit`, etc.) are reused for the
re-entry call. All tunable for the sweep.

## Data flow

```
board ─► RecoveryPolicy.choose ─► _default_pc_hook
   ├─ disable_pc?                      → None
   ├─ state.active?                    → continuation lock (commit path)
   ├─ occupied==0?                     → choose_rust_pc_lock (opener)        PRIMARY
   ├─ _board_is_pc_able(board)?        → choose_rust_pc_bridge_lock (re-entry)  NEW
   └─ else                             → None → value fallback (Spec 1)
        first lock ─► replay_inputs ─► score_lock_metadata
        on all_clear: board empties → opener path can re-fire next bag
```

## Error handling / edge cases

- **Gate cheapness:** `_board_is_pc_able` must not call any Rust/subprocess; it is
  a pure grid scan. Only a True result permits the (expensive) bridge solve.
- **No PC found when PC-able:** the bridge solver returns None → fall through to
  the value fallback; no wasted move, just one bounded Rust call.
- **Runtime guard:** the gate should keep total Rust calls to a handful per game
  (only at PC-able boards). Measurement must confirm runtime stays near stage (a)
  (~20 min/game); if a PC-able board recurs every piece and re-solves, that is the
  signal to add explicit commitment (§3).
- **Survival unaffected:** when not PC-able and no PC, the value fallback still
  guarantees a legal lock (no new top-out risk).
- **Soundness:** the bridge solver replays an exact witness PC on the concrete
  residue; a returned lock is a real step toward a real PC (no false PCs).

## Testing (`py -3 -m unittest`)

- **`_board_is_pc_able`:** unit tests on constructed boards — low clean board →
  True; tall board → False; board with a covered hole → False; threshold
  boundaries.
- **Re-entry trigger (fast, fakes):** with injected hooks, assert that on a
  non-empty PC-able board the policy calls the re-entry (bridge) hook and emits a
  `"pc-reentry:…"` source; on a non-PC-able board it does not (falls to fallback).
- **Integration smoke (slow, tiny budget):** on a constructed low-clean board with
  a real queue, `RecoveryPolicy.with_defaults` produces a decision (re-entry or
  fallback) without error.
- **Measurement** is manual (stage b′ probe + sweep), as in Spec 1.

## Measurement plan

- **Stage (b′):** full policy with the new trigger, the same probe seeds, vs
  stage (a) ~866K and the replay band. Report PC count, longest streak, score,
  and per-game wall time.
- **Sweep:** `pc_trigger_height ∈ {4, 6, 8}` × `pc_reentry_bridge_locks ∈ {1, 2}`
  on a few seeds; pick the setting that maximizes mean score without blowing up
  runtime.

## Scope

In scope: the PC-able gate, the re-entry trigger/path, config knobs, tests, and
the stage-(b′) measurement + small sweep. Out of scope (Spec 3): the family-graph
`sustain_value(hold, phase)` term in `eval_value`, and choosing *which* PC lands
in a good `(hold, phase)` family. Spec 2 only makes PCs **recur**.
