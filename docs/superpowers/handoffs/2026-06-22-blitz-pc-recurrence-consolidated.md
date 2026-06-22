# Handoff: BLITZ PC Recurrence — Consolidated Findings & The Real Next Step

> **For the next agent.** This consolidates a long investigation into making Perfect
> Clears recur mid-game (lift the bot from ~866K toward the ~2M human-replay band).
> It documents what is **conclusively refuted** (so you don't re-walk dead ends) and
> the **one convergent path forward**. Branch `blitz-family-graph`, commit locally
> only. Tests: `py -3 -m unittest`. Read the memory `blitz-recovery-setup` (the full
> blow-by-blow) and its links before acting.

## TL;DR

The recovery policy tries to **find PCs by live search** — the opener via per-piece
re-search, mid-game re-entry via a belief screen. **Live PC search at the realistic
5-piece preview is fundamentally phantom-prone**, and this single root cause sank
every approach tried this session. Real play (and the replays) don't search; they
follow **pre-computed guaranteed routes**. The project already has the route
infrastructure (`patterns.py` `PcRoute`, the 207/210 OSILZ exact-coverage tooling) —
it is **not wired into the recovery policy**. That wiring is the real next project.

**Current best/working config: the value layer with PC re-entry OFF** (now the
default: `RecoveryConfig.pc_reentry_min_coverage = 1.1`). ~845K/785K in the recovery
harness, ~866K full-game, ~72% of points from tetrises/T-spins. Don't regress it.

## What was conclusively refuted (do NOT retry these)

1. **Parity/feasibility gate (Spec 2c).** Sound necessary-condition gate (parity is
   non-discriminating — real boards are always even-celled; piece-count filters
   mildly). But a gate is not findability: necessary ≠ sufficient. Built, measured,
   net-zero. Kept as a cheap pre-filter.

2. **Live belief-ranker re-entry screen (Spec 2d).** `rank_rust_pc_bridge_locks` as a
   live gate costs **~10 min/call** → 3.4-hour games, and its coverage is **phantom**
   (a "1.0" residue is not concretely PC-able). Built (commit/lead/bail state machine
   is sound + dormant), measured: `guaranteed_commit=0`, no fire. Now OFF by default.

3. **Recognition library of PC-able residues (oracle sub-project 1).** Harvest
   residues that are belief-guaranteed AND have an exact witness → **empty
   intersection (0 templates)**. The guarantee (belief coverage) and the witness
   (exact solve) are **anti-correlated**: the belief-guaranteed board has no concrete
   witness; the witness-solvable boards need 11-preview lookahead and aren't
   live-executable. Module `pc_setup_library.py` built + 16 tests; premise refuted,
   code dormant/harmless.

4. **Post-PC chaining via budget bump.** Raising the empty-board PC budget 16×
   (5000/32 → 80000/64) to match the `chain_eval` 5.5-deep study **regressed** (score
   845K→775K, pc_count 1→0). The budget knob is global and broke the opener.

## The root cause, pinned (this session's key result)

`diag_opener.py` traced the committed opener PC at both budgets on seed 255808013:

- Both budgets commit the **identical** plan `signature='1+1+2' goal_locks=10` (a
  10-piece PC via intermediate clears).
- The continuation (`choose_rust_pc_continuation_lock`) derails after **2–3 locks**
  (`None`) and never recovers. **No opener PC completes** at either budget. The "1
  PC/game" baseline was incidental *fallback* all-clears, not the committed opener.
- **Why:** the opener commits only a *signature + goal_locks*, then re-searches the
  plan from scratch each piece from 5-preview belief. A 10-piece PC cannot be
  reliably re-derived at 5-preview → phantom commit, derailed continuation.

So even **PC #1** (the opener) mostly fails. Chaining never had a foundation.

## What was fixed this session (committed)

- **Zombie-commitment bug** (`recovery.py`): when the continuation returned `None`,
  `state.active` stayed `True` and the expensive continuation re-ran every piece
  until `max_locks` exhausted. Now bails immediately (`state.active = False`). Saves
  wasted compute; does **not** make PCs complete (the derail is upstream). Tests:
  `ZombieCommitmentBailTest`.
- **Default config flipped** to value-layer + re-entry off (above).

## The real next step (the convergent fix)

**Wire pre-computed guaranteed PC routes into the recovery policy's opener (and
chain) path, replacing per-piece belief re-search with deterministic execution of a
known belief-playable setup.**

- The opener should follow a **committed route** (a concrete, bag-belief-guaranteed
  placement sequence, e.g. the PCO / the 207/210 OSILZ winner), emitted
  deterministically — the way the re-entry `state.queued`/`_emit_queued` path already
  executes a fixed plan, but for a route that is *guaranteed for the bag*, not a
  phantom belief search.
- Existing infrastructure to build on (verify each still exists before relying on it):
  `ttr/agent/blitz/patterns.py` (`PcRoute`, `PcTransitionLibrary`,
  `STANDARD_PCO_HOLD_I`); `coverage.py` (`enumerate_openers`, `opener_pc_exact`,
  `measure_opener_coverage`, the exact labeler); the family graph
  (`family_graph.py`, `graph_run2.json`) characterizing PC-able `(hold, phase)`
  boundaries; memories `blitz-opener-coverage-methodology`,
  `blitz-boundary-osilz-opener`, `blitz-committed-opener-chaining`, `blitz-pc-chaining`.
- **Chaining note:** the family-graph result says **no guaranteed pure-PC loop exists**
  from OSILZ (the bag scatters the ending hold into weak `(hold,phase)` nodes). So the
  realistic target is **high-probability** chaining with non-PC recovery bridges +
  height-mixing (4/6-line realignment), not a guaranteed loop. Expect a few chained
  PCs, then graceful fall-back to value play — still a large score win over today's ~1.

## Suggested first move for the next agent

Brainstorm "committed guaranteed opener route in the recovery policy" as its own
spec → plan. The cheapest grounding experiment: take a known belief-playable opener
route (PCO / the OSILZ winner), commit it deterministically at the opening empty
board (bypassing `choose_rust_pc_lock`'s re-search), and measure whether **the opener
PC completes reliably** (pc_count ≥ 1 *deterministically*, not incidentally). If the
deterministic route completes where re-search derails, that confirms the fix and
unblocks chaining work.

## Conventions / operational facts (unchanged)

- Tests: `py -3 -m unittest` (NOT pytest). Windows/PowerShell. `ttr/agent/blitz/` is
  untracked WIP, committed locally on `blitz-family-graph` — never push/merge.
- Always probe 1–2 seeds in the background before any multi-hour sweep; you're
  auto-notified on completion. Keep preview realistic (5) for score claims.
- Scoring: `ttr/agent/blitz/blitz_score.py`; the level multiplier grows with total
  lines, so late-game PCs compound. Harness: `benchmark.py`
  (`evaluate_recovery_seed`), `tuning.py` (`BlitzTuning`).
- Diagnostics written this session (untracked, reusable): `diag_resolve.py`,
  `diag_probability.py`, `diag_livebudget.py`, `diag_witness.py`, `diag_opener.py`,
  `probe_pc_funnel.py`, `probe_reentry.py`, `probe_chain.py`,
  `build_pc_setup_library.py`.
