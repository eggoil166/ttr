# BLITZ Committed PC Re-Entry — Design (Phase 2, Spec 2b)

Date: 2026-06-17
Branch: `blitz-family-graph`
Status: approved for planning

## Background

Spec 2 added a gated PC re-entry: on a non-empty PC-able board, `_default_pc_hook`
called `choose_rust_pc_bridge_lock` and emitted its **first lock** tagged
`pc-reentry` (stateless — no commitment). Stage-(b′) measurement (2 seeds, default
config) showed it **fails on every axis**:

- **Thrashes:** 36 re-entry locks emitted across two games, **0 PCs completed** —
  the stateless re-solve picks a different first-lock toward a different PC each
  piece and never executes one plan to the all-clear.
- **Regresses score:** 717K / 767K, *below* the value-layer-only baseline
  (827K / 785K) — the non-clearing re-entry bridges displace productive all-spin
  play and never pay off.
- **Catastrophically slow:** ~6–8 hours/game — the bridge solve fires on nearly
  every PC-able piece.

This is exactly the failure the Spec 2 doc anticipated (§3). See memory
`blitz-recovery-setup.md`.

## Goal

**Ensure a PC actually completes when the solver says one is possible.** Commit to
a full PC plan and execute it to the all-clear, and stop re-solving every piece.
Success metric (unchanged): average real BLITZ score over seeds vs the `data/blitz`
replay band (1.73–2.42M). Concretely: PCs **complete** (pc_count ≫ 0, longest
streak > 1), mean score climbs above the ~866K value-layer baseline, and runtime
returns near stage-(a) (~20 min/game, not hours).

## Key technical facts (verified)

- **`solve_rust_pc_bridge(board, *, max_bridge_locks, bridge_beam_width,
  bridge_candidate_limit, bridge_check_limit, bridge_check_min_depth,
  preview_pieces, pc_max_locks, pc_max_lines, pc_tail_limit, pc_candidate_limit,
  pc_max_states, signatures, include_soft_drop, allow_hold, handling, use_cargo)`**
  → `RustPcBridgeResult | None`. The result carries the **full concrete sequence**:
  `.bridge_locks: tuple[LegalLock, …]` (non-clearing) then `.pc_locks:
  tuple[LegalLock, …]` (completing the PC). The PC replay is validated with
  `require_all_clear=True`, so a returned result's `bridge_locks + pc_locks`
  **ends in an all-clear**. (`choose_rust_pc_bridge_lock`, used in Spec 2, returns
  only the first lock + coverage stats — insufficient to commit.)
- `_default_pc_hook(board, config, state)` already has the empty-board opener
  (with its own `_CommitmentState` signature commitment) and the Spec-2 re-entry
  branch (to be replaced). `_PcHookResult(lock, source, pc_plan=None)` carries a
  per-result source label that `RecoveryPolicy.choose` reads via
  `getattr(pc, "source", "pc")`.
- `_board_is_pc_able(board, config)` (Spec 2) is the cheap PC-able gate.
- `LegalLock` exposes `.input_sequence` and `.final_state = (piece, rot, row, col)`.
- The macro/queue precedent: `BlitzBot.active_family_prefix_locks` emits a stored
  lock sequence one per `choose`.
- In the simulator the full queue is known, so a concrete plan replays
  deterministically; the live preview cap is `config.preview_pieces`.

## Architecture

One change in `recovery.py`: replace the stateless re-entry with a **committed
plan queue + cooldown**, reusing `_default_pc_hook` and `_CommitmentState`.

### 1. `_CommitmentState` additions

Add two fields (it is a mutable `@dataclass`):

```python
    queued: tuple[LegalLock, ...] = ()   # remaining committed re-entry locks
    cooldown: int = 0                    # pieces to skip before re-attempting a solve
```

The existing opener fields (`signature`, `max_locks`, `start_lock_count`,
`active`) are unchanged and independent.

### 2. `_default_pc_hook` precedence (revised)

1. `disable_pc` → None (unchanged).
2. Compute `at_empty = _occupied_cell_count(board) == 0`; if `at_empty`, reset
   `state.active = False`, `state.queued = ()`, `state.cooldown = 0` (the board
   reset means any prior plan is done). The `at_empty` reset runs **before** the
   queue emit so a stale queue can never fire on an empty board.
3. **Committed re-entry queue:** if `state.queued`, emit `state.queued[0]`
   (defensively validated, §4), set `state.queued = state.queued[1:]`, return a
   `_PcHookResult(lock=…, source="pc-reentry")`. No solve.
4. Opener continuation (`state.active` → `choose_rust_pc_continuation_lock`) —
   unchanged.
5. Opener at empty (`choose_rust_pc_lock` + signature commitment) — unchanged.
6. **Re-entry solve:** non-empty AND `_board_is_pc_able` AND `state.cooldown == 0`
   → `solve_rust_pc_bridge(board, …)`. On a result, set
   `state.queued = tuple(result.bridge_locks + result.pc_locks)`, emit
   `state.queued[0]`, pop it, return `_PcHookResult(source="pc-reentry")`. On
   `None`, set `state.cooldown = config.pc_reentry_cooldown` and fall through.
7. If we reach here without acting and `state.cooldown > 0`, decrement it.
8. Return None → value fallback.

### 3. Config (`RecoveryConfig`)

Reuse the Spec-2 fields (`pc_trigger_height=6`, `pc_trigger_max_covered=0`,
`pc_reentry_bridge_locks=2`, `pc_reentry_max_states=2000`). Add:

```python
    pc_reentry_cooldown: int = 7   # pieces to skip after a failed PC-able solve (tunable)
```

The re-entry call maps config → `solve_rust_pc_bridge` params:
`max_bridge_locks=config.pc_reentry_bridge_locks`,
`pc_max_states=config.pc_reentry_max_states`,
`pc_max_lines=config.pc_max_lines`, `preview_pieces=config.preview_pieces`,
`signatures=config.pc_signatures`, `allow_hold=config.allow_hold`,
`handling=config.handling`, and the existing `bridge_*` budget fields for
`bridge_beam_width`/`bridge_candidate_limit`/`bridge_check_limit`/
`bridge_check_min_depth`.

### 4. Defensive queue validity

The queued locks are concrete for the board at solve time and, emitted
consecutively with nothing else perturbing the board, replay deterministically —
so divergence should not occur. As belt-and-suspenders, before emitting
`state.queued[0]`, validate it is still playable: replay its `input_sequence` on a
clone of the board and confirm it locks a piece. If it does not, **drop the whole
commitment** (`state.queued = ()`) and fall through to the rest of the hook (no
crash, no illegal move). This keeps a stale plan from ever reaching the session's
`replay_inputs` (which would raise).

## Data flow

```
board ─► _default_pc_hook
  ├─ disable_pc                                  → None
  ├─ at_empty           → reset active/queued/cooldown
  ├─ state.queued?      → validate & emit queued[0]; queued = queued[1:]   COMMITTED
  ├─ state.active       → opener continuation
  ├─ at_empty           → opener (choose_rust_pc_lock, commit signature)
  ├─ pc_able & cd==0    → solve_rust_pc_bridge → store full seq, emit first  NEW
  │                       (on None: cooldown = K)
  ├─ cd>0               → cooldown -= 1
  └─ else               → None → value fallback
       on all_clear (PC completes): board empties → opener path re-fires
```

## Error handling / edge cases

- **Plan completes the PC:** the stored `pc_locks` reach an all-clear by
  construction (validated solve), so emitting the full queue completes the PC —
  the explicit goal. Measurement confirms via pc_count.
- **Solve cost:** runs at most once per PC plus once per cooldown window; the
  cooldown caps wasted solves on PC-able-but-not-completable boards. Runtime must
  return near stage (a); measurement is the check.
- **Stale queued lock:** dropped via the §4 clone-replay guard; never reaches the
  session.
- **Opener vs re-entry independence:** opener commitment uses
  `signature`/`active`; re-entry uses `queued`. They do not interfere (a re-entry
  plan is a literal lock queue, not a re-solved signature). At an empty board both
  are cleared.
- **Survival unaffected:** when not committed, not PC-able / in cooldown, and no
  opener PC, the value fallback still guarantees a legal lock.

## Testing (`py -3 -m unittest`)

- **Queue emission (fast, fakes):** seed `state.queued` with two fake locks; call
  `_default_pc_hook` twice; assert it emits them in order (source `"pc-reentry"`)
  and clears the queue, calling no solver.
- **Commit-on-solve (fast, mocked):** mock `solve_rust_pc_bridge` to return a fake
  result with `bridge_locks=(L0,)`, `pc_locks=(L1, L2)`; on a non-empty PC-able
  board assert the hook stores `state.queued == (L0, L1, L2)` minus the emitted
  first, and returns L0 with source `"pc-reentry"`.
- **Cooldown (fast, mocked):** mock `solve_rust_pc_bridge` → None on a PC-able
  board; assert `state.cooldown` is set to `pc_reentry_cooldown` and the next call
  does **not** call the solver (decrements instead).
- **Stale-queue guard (fast):** seed `state.queued` with a lock whose
  `input_sequence` cannot replay on the board; assert the commitment is dropped and
  the hook falls through (returns None or a non-queue result), not raising.
- **Integration smoke (slow, tiny budget):** `with_defaults` on a PC-able board
  produces a decision without error.
- **Measurement** is manual: stage-(b″) probe (does pc_count > 0, score, runtime),
  then a K/threshold gridsearch later.

## Measurement plan

- **Stage (b″):** full policy with committed re-entry, same probe seeds, vs stage
  (a) ~866K and the replay band. Report pc_count, longest streak, score, and
  per-game wall time. Success = PCs complete (pc_count > 0), score > 866K, runtime
  near stage (a).
- **Gridsearch (later):** `pc_reentry_cooldown` (K) × `pc_trigger_height` ×
  `pc_reentry_bridge_locks` over several seeds.

## Scope

In scope: the committed-queue + cooldown re-entry, the `pc_reentry_cooldown` knob,
the §4 guard, tests, and the stage-(b″) measurement. Out of scope (Spec 3): the
family-graph `sustain_value(hold, phase)` term and steering *which* PC lands in a
good `(hold, phase)` family. This spec only makes re-entered PCs **complete**.
