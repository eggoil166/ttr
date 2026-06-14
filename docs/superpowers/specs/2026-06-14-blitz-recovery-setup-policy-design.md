# BLITZ Recovery-Setup Looping Policy — Design

Date: 2026-06-14
Branch: `blitz-family-graph`
Status: approved for planning

## Background

The previous work proved (via the complete 49-node `(hold, bag-phase)` family
graph) that **no guaranteed pure-PC loop exists from OSILZ**, and that the
negative is structural: you cannot control which piece ends in hold, and the
7-bag funnel forces you into weak `(hold, phase)` states (phases 0 and 6 each
have exactly one safe hold). See memory `blitz-family-graph.md` and artifacts
`graph_run2.json`, `offline_sweep.py`, `analyze_phases.py`.

Conclusion carried into this session: guaranteed pure-PC looping is off the
table. The realistic model — how strong humans actually play — is the
**recovery-setup model**: stack so a PC *can* exist next (advantageous
placement), and play non-clearing **bridge** pieces to re-enter a PC when the
queue scatters you into a bad state. Success is **probabilistic**, not
guaranteed.

## Goal and success metric

Ground-truth metric: **average real BLITZ score across 10–15 seeds**, using the
existing score model (`ttr/agent/blitz_score.py`) and full-game runner
(`run_blitz_bot_seed` / `BlitzSession`, 120 s = 7200 frames).

Baseline: the `data/blitz/*.ttr` replays (~2.5M points), treated as a **score
distribution** and compared **spread-to-spread** — the 2.5M figure is likely a
post-seed-reset result, so a single-number target is misleading. Replays carry
their seeds (`ttr/replay.py::load_ttr` exposes `.seed`, `.score`, `.level`),
enabling an optional paired same-seed comparison as a bonus.

Scoring facts that shape the model (from `blitz_score.py`):
- The level multiplier **grows with total lines cleared**, so a PC late in the
  game is worth far more than an early one.
- A 4-line PC's value is dominated by `all_clear_bonus = 3500 × level` plus the
  quad (`800 × level`) plus b2b; combos do **not** drive PC play (every
  non-clearing lock resets combo to -1).
- **Bridge pieces are 0-line locks**: they score ~nothing and cost frames. They
  buy a *future* PC at the cost of *present* pace. The metric therefore rewards
  re-entering PCs cheaply, not bridging indefinitely.

## Scope

This session is **Phase 1 only**: formalize, clean, and package today's
implicit "PC-if-available, else bridge back to a PC" behavior as a first-class,
tested, named policy — with an explicit seam for the Phase-2 value function, but
**without building that value function**.

The live `BlitzBot` already contains this behavior implicitly: `choose` with
`rust_pc=True` + `rust_bridge_pc=True`, buried in a ~60-field `BlitzBotConfig`
interleaved with a dozen dormant PC strategies (geometric, symbolic, macro,
adaptive…). Phase 1 extracts it into a focused unit and leaves `BlitzBot`
untouched as one consumer.

### Out of scope (Phase 2, designed-for but not built)
- The value function `V(landing) = expected_immediate_score + λ·sustain_value`,
  with the family-graph coverage repurposed as `sustain_value(hold, phase)`,
  and `λ` tuning / multi-ply lookahead.
- We build only the `value_fn` **seam** and the pace/sustain **stats** that will
  later tell us whether turning the value term on actually helps.

## Architecture

Four components. The policy logic lives in one new focused module; everything
else reuses existing machinery.

### 1. `ttr/agent/blitz/recovery.py` — the policy unit

Narrow interface, independent of `BlitzBotConfig`.

- **`RecoveryConfig`** — a *small* (~10-field) dataclass: PC budget (escalating
  chain-solver knobs: `max_locks`, `max_lines`, `candidate_limit`,
  `max_states`), bridge budget (`unseen_length`, `tail_limit`,
  `first_candidate_limit`, `bridge_beam_width`, `bridge_candidate_limit`,
  `bridge_check_limit`), `allow_hold`, `handling`. Not the 60-field soup.

- **`RecoveryDecision`** — `lock: LegalLock`, `source: str`
  (`"pc"` / `"pc-follow"` / `"bridge:{solved}/{tested}"` / `"fallback"`),
  `pc_plan: PerfectClearPlan | None`, and a cheap `landing` summary
  `(hold, phase, region_mask)` recorded for sustain stats and Phase 2 (unused in
  Phase-1 ranking). Shaped to be `BlitzDecision`-compatible so it drops into a
  session loop without a parallel scoring path.

- **`RecoveryPolicy`** — stateful wrapper holding PC-chain commitment / bridging
  state across calls; resets on all-clear (mirroring `BlitzBot.active_rust_pc`).
  Exposes one method:

  **`choose(board, *, score_state) -> RecoveryDecision | None`** with this
  fixed precedence:
  1. **Attempt PC.** At a PC boundary (empty board) or while continuing a
     committed chain, solve via the escalating chain solver /
     `choose_rust_pc_lock` (+ `choose_rust_pc_continuation_lock` for follows).
     If a PC plan exists, commit and emit its first lock (`source="pc"` /
     `"pc-follow"`).
  2. **Else bridge.** No PC this bag → `choose_rust_pc_bridge_lock`: emit the
     single non-clearing bridge piece ranked highest by PC-reentry coverage over
     sampled tails (`source="bridge:{solved}/{tested}"`).
  3. **Else safe stack (folded in).** Neither available → existing
     `choose_fast_blitz_lock` / `beam_search_40l_any` fallback so we never top
     out (`source="fallback"`). Folding this into `recovery.py` is intended:
     the policy owns "never die," and the caller need not implement fallback.

- **Phase-2 seam (stub only):** an optional `value_fn(landing) -> float` hook on
  `RecoveryConfig`, default `None`. When set, it will re-rank PC plans and bridge
  candidates by `immediate_score + λ·sustain_value`. Phase 1 ranks purely by the
  existing coverage primitives and never calls it.

### 2. `BlitzBot` as a consumer — no rewrite

Leave `BlitzBot.choose` and the dormant strategies untouched. Add a thin entry —
`BlitzBot.recovery_setup(config=…)` constructor (or a `recovery_policy`
injection) — that delegates `choose` to a `RecoveryPolicy`. This realizes
"dedicated module, `BlitzBot` is one consumer" without disturbing the untracked
WIP module.

### 3. Evaluation harness — extend `ttr/agent/blitz/benchmark.py`

Reuse the existing `BlitzSeedEvaluation` / `BlitzBenchmarkSummary` stat
machinery (score mean/median/min/max, `average_all_clears`, `source_counts`,
`count_scores_at_least`). Add:

- **`evaluate_recovery_seed(seed, *, config: RecoveryConfig, …)`** — drives a
  session loop with a `RecoveryPolicy` as the chooser, reusing `replay_inputs` +
  `score_lock_metadata` + `BLITZ_FRAMES` (a thin parallel to
  `evaluate_blitz_seed` / `BlitzSession.step`).
- **`run_recovery_benchmark(seeds, *, config, …)`** — loops seeds, returns a
  summary.
- **Baseline loader** — `load_replay_baseline(dir="data/blitz")` →
  `(seed, score, level)` distribution via `replay.load_ttr`.
- **Extended sustain stats** on the summary: per-game all-clear (PC) count,
  **longest consecutive-PC streak**, **fraction of bags that PC'd**,
  **bridge-piece overhead** (non-clearing locks per PC), and pace signals
  **score/frame** and **pieces/PC**. These feed the Phase-2 decision.
- A reporting helper that prints our distribution vs. the replay distribution
  (and optional paired same-seed deltas).

### 4. Tests — `py -3 -m unittest` (no pytest)

Unit tests on constructed boards with small budgets:
- (a) PC-available board → decision `source == "pc"`.
- (b) No-PC board with a known re-entry → `source` starts `"bridge"`, and the
  resulting board admits a PC.
- (c) Neither → safe fallback, no top-out, decision still returned.
- (d) All-clear resets chain/bridge commitment state.
- (e) Smoke test of `evaluate_recovery_seed` on 1–2 seeds at low budget.

Tests keep budgets small so the Rust solver cost stays bounded.

## Data flow

```
seed ─► generate_sequence ─► Board
                              │  (per placement)
                              ▼
                      RecoveryPolicy.choose(board, score_state)
                        1. attempt PC  (escalating chain / rust_pc)
                        2. else bridge (rust_pc_bridge, coverage-ranked)
                        3. else safe stack (fast / beam)
                              │  RecoveryDecision(lock, source, landing)
                              ▼
                  replay_inputs ─► score_lock_metadata ─► BlitzScoreState
                              │  (loop until 7200 frames)
                              ▼
                BlitzSeedEvaluation ─► BlitzBenchmarkSummary
                              ▲
        data/blitz/*.ttr ─► load_replay_baseline (distribution to compare)
```

## Error handling / edge cases

- **Top-out avoidance:** step (3) guarantees a legal lock whenever any exists;
  if even the fallback returns `None` (no legal placement), `choose` returns
  `None` and the session loop ends that game (already handled by the loop).
- **Chain commitment desync:** reset commitment on all-clear and whenever the
  committed signature no longer matches the board (reuse the
  `_remaining_rust_pc_target` discipline from `BlitzBot`).
- **Frame budget:** the session loop already refuses a lock that would exceed
  `frame_limit`; recovery does not need to re-check.
- **Solver false negatives:** a "no PC" at low `max_states` can be false; Phase 1
  accepts this (it matches today's live behavior) and surfaces it via the
  `pieces/PC` and `fraction-bags-PC'd` stats rather than guaranteeing exactness.

## Phase-2 readiness (build the seam, not the function)

The one decision point (`RecoveryPolicy.choose`) and the `value_fn` hook are the
only places Phase 2 touches: swap coverage-ranked selection for
`argmax V(landing)` with `V = immediate_score + λ·sustain_value`, default
`λ=0` (pure score-greedy, measurable immediately), then turn on the
family-graph sustain term and measure the lift on the same harness. No other
component changes.
