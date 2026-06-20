# Design: Horizon-Aware Guaranteed PC Re-entry (Increment 1)

> Branch `blitz-family-graph`. Untracked-WIP module, committed locally per task.
> Tests: `py -3 -m unittest`. Builds on the parity/feasibility gate + funnel
> (`2026-06-18-blitz-pc-findability-gate-design.md`) and the committed exact
> re-entry (Spec 2b). Diagnostic basis: memory `blitz-recovery-setup`
> (`diag_resolve.py`, `diag_probability.py`).

## Problem (root cause, measured)

The committed exact re-entry calls `solve_rust_pc_bridge`, which is **horizon-limited
to the visible 5 preview** (`current + 5 preview + hold` ≈ 6 pieces) and demands a
*fully-determined* PC plan. Measured on real gate-passing residues: the search
terminates `no_pc` exhaustively at <2000 states (budget is NOT the limit), because
the real re-entry PCs need `avg_pc ≈ 6–7.5` locks — more pieces than the window
holds. Yet the belief ranker (`rank_rust_pc_bridge_locks`, which looks `unseen_length`
deeper over bag-consistent tails) finds real plans: of 8 residues, one is
**belief-GUARANTEED** (coverage 1.0 over all sampled tails) and several sit at
0.34–0.56 — all discarded by the strict-horizon exact path, including the guaranteed
one (exact-pv5 said `no_pc`, yet coverage = 1.0 by bag structure).

So PCs ARE re-enterable mid-game; the exact path just can't see far enough. This
increment captures the **safe subset**: belief-guaranteed re-entries only.

## Goal & scope (this increment)

Commit a re-entry **only** when a plan is belief-guaranteed (high coverage proxy),
execute it without thrash, and complete it to the all-clear. Zero phantom, zero
thrash, bounded runtime. Success = `pc-reentry` PCs recur beyond the opener
(`reentry_complete > 0`/game, `pc_count` rises), with **no regression** below the
~845K/785K value-layer baseline and sane runtime (~15–20 min/game). Partial-coverage
re-entry (lowering the threshold for more score) is an explicit **future** increment,
deliberately out of scope.

## Architecture

The change lives entirely in `ttr/agent/blitz/recovery.py`'s `_default_pc_hook` and
`_CommitmentState`, reusing existing primitives. No Rust changes.

### Trigger (two-stage, cost-managed)

Only on a board that passes the cheap PC-able gate (`_grid_is_pc_able`) and is off
cooldown and not already committed:

1. **Sampled screen.** Run `rank_rust_pc_bridge_locks` with a small tail sample
   (`continuation_limit = pc_reentry_screen_tails`, `unseen_length =
   pc_reentry_unseen_length`, modest `first_candidate_limit`, and the existing
   `pc_reentry_*` bridge/PC budget). Cost is bounded by the cheap gate + cooldown
   (≈16 screens/game today).
2. **Coverage check.** Let `best = candidates[0]` (ranker returns best-first). If
   `best.solved_probability >= pc_reentry_min_coverage` → **enter belief-lead**
   (Section: Execution), emitting `best.lock` as source `pc-reentry`. Else → set
   `state.cooldown = pc_reentry_cooldown`, return None.

The high coverage threshold (default ~0.95) is a *proxy* for "guaranteed". True
exhaustive verification (`continuation_limit=None`, gated by a tail cap) is a
deliberate future tightening — the commit+bail discipline below makes a rare
proxy-miss harmless (a graceful bail, not a thrash), so the proxy is the right
cost/safety trade for increment 1.

### Execution: belief-lead → exact-finish handoff

A guaranteed PC is ~7 locks, longer than the 6-piece window, so it cannot be
pre-committed as a fixed sequence. Execute in two phases, both inside
`_CommitmentState`:

- **Phase A — belief lead.** While committed in lead, each piece:
  1. First try the cheap exact `solve_rust_pc_bridge` (the existing call, same
     `pc_reentry_*` budget). If it returns a full plan, **hand off to Phase B**:
     `state.queued = tuple(bridge_locks) + tuple(pc_locks)`, clear the lead flag,
     emit the first queued lock (reusing `_emit_queued`).
  2. Else re-run `rank_rust_pc_bridge_locks` (same screen params). If
     `candidates[0].solved_probability >= pc_reentry_min_coverage`, emit its
     `.lock` (source `pc-reentry`), increment `state.lead_count`.
  3. **Bail** if: ranker empty / top coverage below threshold, OR `state.lead_count
     >= pc_reentry_max_lead`, OR the board is no longer PC-able. Bail = clear lead
     flag, set cooldown, return None (fall through to value play).
- **Phase B — exact finish.** The `state.queued` deterministic sequence is emitted
  one lock/piece to the all-clear via the existing `_emit_queued` path. On all-clear
  / empty board the existing reset logic clears all state.

Staying committed through Phase A (never flipping back to value play except on an
explicit bail) is what prevents the old stateless thrash (re-solving and abandoning
every piece). Entering only on a (near-)guaranteed coverage is what prevents phantom
commitment.

### State & config

`_CommitmentState` gains:
- `lead: bool = False` — in Phase-A belief lead.
- `lead_count: int = 0` — pieces emitted in the current lead (for the cap).

`RecoveryConfig` gains:
- `pc_reentry_min_coverage: float = 0.95` — commit threshold (the safety knob).
- `pc_reentry_unseen_length: int = 5` — belief tail length.
- `pc_reentry_screen_tails: int = 24` — sampled tails per screen.
- `pc_reentry_max_lead: int = 4` — Phase-A piece cap before bail.

Existing `pc_reentry_bridge_locks`, `pc_reentry_max_states`, `pc_reentry_cooldown`,
and `pc_feasibility_mode` are reused unchanged. All knobs mirror into `BlitzTuning`.
A new `pc_reentry_min_coverage >= 1.1` (unreachable) or reusing `disable_pc` cleanly
turns the feature off for A/B.

### Measurement (funnel extension)

`PcFunnel` gains counters, so one probe game reads recurrence directly:
- `screen_attempt` — sampled screens run.
- `guaranteed_commit` — screens that entered belief-lead.
- `lead_pieces` — total Phase-A locks emitted.
- `reentry_complete` — committed re-entries that reached an all-clear.
- `reentry_bail` — committed re-entries that bailed.

(The existing `solve_attempt/success/fail` keep meaning the Phase-B exact solve.)

## Data flow

```
piece -> _default_pc_hook
  at_empty? -> opener PC (unchanged)
  state.queued? -> emit next queued lock (Phase B / opener; unchanged path)
  state.active? -> exact-chain continuation (unchanged)
  state.lead?  -> Phase A:
        try exact solve -> found? queue + handoff (Phase B)
        else re-rank -> coverage>=T? emit lead lock : BAIL(cooldown)
        lead_count>=max_lead? BAIL(cooldown)
  gate-pass + cooldown==0 + not committed -> SCREEN:
        rank sampled -> best coverage>=T? enter lead, emit best.lock
                       else cooldown
  cooldown-- ; return None
```

## Error handling / edge cases

- Ranker returns no candidates, or `tested_tails == 0` (`solved_probability` → 0):
  treated as below-threshold → cooldown (screen) or bail (lead).
- Stale emitted lock (replay adds no piece): the existing `_emit_queued` staleness
  guard drops the queued plan; in Phase A a stale lead lock bails.
- All-clear mid-lead (a lead lock itself clears to empty): the `at_empty` reset
  fires next call; `reentry_complete` is incremented when an emitted lock's
  metadata reports `all_clear`.

## Testing (TDD)

Unit (fake ranker/solver hooks, no Rust): 
- Screen commits belief-lead when top coverage ≥ threshold; emits `best.lock`.
- Screen sets cooldown (no commit) when coverage below threshold.
- Phase A re-ranks and emits a lead lock while exact unfound; increments `lead_count`.
- Phase A→B handoff: when exact solve returns a plan, it is queued and the first
  queued lock is emitted; `lead` cleared.
- Phase A bail at `max_lead` and on below-threshold coverage sets cooldown, returns
  None.
- Funnel counters increment correctly (`guaranteed_commit`, `lead_pieces`,
  `reentry_complete`, `reentry_bail`).
- `disable_pc` / unreachable `min_coverage` ⇒ no screens (off-switch).

Run via `py -3 -m unittest`.

## Runtime probe (before any sweep — mandatory)

Extend `probe_pc_funnel.py` (or a new `probe_reentry.py`) and run 1–2 seeds in the
background to measure: added wall time from ~16 screens/game, `guaranteed_commit`,
`reentry_complete`, `pc_count`, and score vs the 845K/785K baseline. If screening
cost is too high, tighten the cheap gate or lower `screen_tails` before proceeding.
Realistic preview (5) for any score claim.

## Non-goals

- Partial-coverage / probabilistic re-entry (lowering the threshold) — future.
- Exhaustive guarantee verification (`continuation_limit=None`) — future tightening.
- Value-layer steering toward PC-able shapes (Spec 3) — separate track.
- Any Rust solver change, or change to the value fallback / opener path.

## Constraints

- No regression below ~845K/785K; the feature is additive and off-switchable.
- Keep a full game ~15–20 min; the two-stage trigger + cooldown govern cost.
- Realistic 5 preview for score claims vs the human replays.
