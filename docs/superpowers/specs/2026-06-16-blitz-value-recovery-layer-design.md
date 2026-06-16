# BLITZ Value-Driven Recovery Layer — Design (Phase 2, Spec 1)

Date: 2026-06-16
Branch: `blitz-family-graph`
Status: approved for planning

## Background

Phase 1 built and measured a recovery-setup policy (`ttr/agent/blitz/recovery.py`,
spec `2026-06-14-blitz-recovery-setup-policy-design.md`). A single full-game
diagnostic (seed 12345, default budget) was **decisively negative**: score
**68,122** vs the `data/blitz` replay band of **1.73M–2.42M**, because the policy
**topped out at ~27 game-seconds** (184 pieces, 1 PC). Two root causes:

1. **No competent baseline.** On the ~95% of pieces where no PC was immediately
   available, the policy fell back to a depth-1 beam (`beam_search_40l_any`) that
   stacked itself to death without clearing lines. Bridges were futile (no PC to
   bridge *to*).
2. **Catastrophic per-piece cost.** The Rust PC/bridge search fired on nearly
   every piece (~minutes/piece), making the 10–15-seed sweep infeasible.

See memory `blitz-recovery-setup.md`.

## Strategic framing (the goal is unchanged)

**PC chaining remains the primary score engine** — the replays reach 1.7–2.4M by
PC-ing most bags (each PC ≈ `3500×level` all-clear + B2B + `800×level` quad,
chained). What was missing is a competent **recovery/fallback layer** for when we
are *not* mid-chain. This spec builds that layer as a **value-driven placement
policy** modeled on Cold Clear (the canonical strong TETR.IO bot). The layer does
double duty:

1. **Survive + score** when scattered (all-spin / tetris / B2B, never top out), and
2. **Funnel back toward a PC** — keep the board clean / low / PC-able so the next
   empty boundary re-enters a chain.

This also fixes the cost problem: the expensive Rust PC search runs **only at
empty boundaries** (chain-entry points); the pure-Python value eval drives every
other piece.

## Prior art surveyed (grounding the eval)

Cold Clear's `bot/src/evaluation/standard.rs` evaluates a board as
**board-quality (transient) + clear-reward (accumulated)**. Key features/weights:

- **Board quality:** tiered height (`height -39`, `top_half(>10) -150`,
  `top_quarter(>15) -511`), `bumpiness -24` + `bumpiness_sq -7`,
  `row_transitions -5`, and a hole taxonomy our repo lacks —
  **`cavity_cells -173`** (enclosed, deadly) vs **`overhang_cells -34`** vs
  **`covered_cells -17`** (the milder overhang/cover penalties are what *permit*
  spin setups), `well_depth +57`, `back_to_back +52`.
- **Clear rewards:** `clear1 -143, clear2 -100, clear3 -58` (small clears
  **penalized** to protect B2B), `clear4 +390`, `tspin1 +121, tspin2 +410,
  tspin3 +602`, `mini_tspin -93/-158`, `perfect_clear +999`, `wasted_t -152`.
- **T-slot setup detection (spin construction):** cheap hand-coded shape macros
  (`sky_tslot`, `tst_twist`, `fin`, `cave_tslot`) that detect a *ready* T-slot
  and reward it `tslot = [8, 148, 192, 407]`. This is the construction signal —
  tractable board features, not a learned model.

MisaMino corroborates: hand-tuned eval + multi-ply lookahead, "usually goes for
T-spins and downstack combos."

Existing repo machinery to reuse: `ttr/agent/heuristic.py` (right shape, too
coarse — lumps all holes), `ttr/agent/search.py` beam scaffold
(`beam_search_40l_any` / `beam_search_baseline` over `cached_legal_locks`),
`LegalLock` (`.new_grid`, `.lines_cleared`, `.kappa`, `.frames`, `.board`,
`.board.lock_metadata[-1].spin_kind/all_clear`), `ttr/agent/blitz_score.py`
(`score_lock_metadata` for the exact BLITZ score delta), `board.py::_classify_spin`
(spin **execution** is already detected at lock time).

## Scope

**Spec 1 = the value-driven recovery/fallback layer**, slotted into
`RecoveryPolicy` as its fallback (replacing the weak fast/beam fallback). PC
chaining stays the primary engine, unchanged.

### In scope
- A new board evaluator with a Cold-Clear-style feature set retargeted to BLITZ
  score, including **T-slot setup detection** and a **PC-able/clean-board bias**.
- A deeper receding-horizon beam controller over the visible queue.
- Integration into `RecoveryPolicy` (fallback path) and the benchmark harness.
- Staged measurement against the replay band.

### Out of scope (later specs)
- Family-graph `sustain_value(hold, phase)` term (Spec 3).
- Weight optimization / auto-tuning beyond seeding-from-Cold-Clear + light manual
  tuning.
- Finesse / input-cost minimization beyond what `LegalLock.kappa/frames` give.
- Changes to the Rust PC/bridge solver itself.

## Architecture

```
RecoveryPolicy.choose(board, score_state):
  at empty boundary → try PC chain (Rust, choose_rust_pc_lock + commitment)   PRIMARY
      success → commit & execute chain (unchanged from Phase 1)
  otherwise / no PC → choose_value_lock(board, score_state, value_config)      FALLBACK (new)
      value-driven beam: survive + all-spin score + keep board PC-able
```

Two new modules, each one responsibility:

### 1. `ttr/agent/blitz/value_eval.py` — the board evaluator
Pure functions over a grid / `LegalLock`. No search, no I/O.

- **`ValueWeights`** (frozen dataclass): all feature weights, seeded from Cold
  Clear's published values (retargeted; tunable).
- **Board-quality features** (port/extend `heuristic.py`): tiered height
  penalties, `bumpiness` + `bumpiness_sq`, `row_transitions`, the **hole taxonomy**
  `cavity_cells` / `overhang_cells` / `covered_cells` (new — split the current
  single `hole_count`), `well_depth`, `back_to_back` present bonus.
- **Clear-reward features** retargeted to BLITZ: derive the clear type from the
  lock's `lines_cleared` + `spin_kind` + `all_clear`; reward `tetris`, `tsd`,
  `tst`, `pc` strongly; **penalize** single/double non-spin clears (protect B2B);
  penalize mini-spins and `wasted_t`. (The BLITZ-score delta from
  `score_lock_metadata` is available as a cross-check / optional direct term.)
- **T-slot setup detection** (`detect_tslots(grid, …) -> int/score`): hand-coded
  shape recognition for a ready T-slot (sky-tslot / tst / fin patterns), rewarded
  by `tslot[lines]`. Isolated and independently testable.
- **PC-able/clean-board bias** (`pc_proximity(grid) -> float`): reward low
  even residue (few rows, low max height, no cavities) so the fallback funnels
  back toward a PC. (Cold Clear's `perfect_clear` reward + cleanliness already
  bias this; we make it an explicit, tunable term.)
- **`eval_value(lock, score_state, weights) -> float`**: the linear combination
  of the above over the lock's resulting board.

### 2. `ttr/agent/blitz/value_policy.py` — the controller
- **`ValueConfig`** (frozen dataclass): `weights: ValueWeights`, `beam_depth`,
  `beam_width`, `dynamic_well: bool = True` (and a `well_col` override used only
  when `dynamic_well` is False), `allow_hold`, `handling`.
- **`choose_value_lock(board, *, score_state, config) -> LegalLock | None`**: a
  receding-horizon beam over current + preview (+ hold) reusing the `search.py`
  pattern and `cached_legal_locks`, scoring terminal boards with `eval_value`
  (accumulating transient clear rewards along the path), returning the first lock
  of the best line. Depth defaults deep enough to build then fill a slot
  (≈3–5 plies); width tuned for speed. Never returns None unless no legal lock
  exists (survival guarantee).

### 3. Integration — `ttr/agent/blitz/recovery.py`
- Add `value_config: ValueConfig | None` to `RecoveryConfig`.
- In `with_defaults`, the **fallback hook** becomes `choose_value_lock` (replacing
  `choose_fast_blitz_lock`/`beam_search_40l_any`). The bridge hook is **removed
  from the default precedence** — the value layer subsumes "play a non-clearing
  piece that keeps a PC reachable" via its `pc_proximity` term. (Keep the
  `bridge_hook` seam for experiments, default off.)
- PC primary path unchanged.

### 4. Harness — `ttr/agent/blitz/benchmark.py`
- `evaluate_recovery_seed` already drives `RecoveryPolicy`; with the value
  fallback wired, it works unchanged. Add the value-layer source buckets to the
  reported `source_counts` and (if cheap) a count of spins/tetrises by type for
  the staged measurement.

## Data flow

```
board ─► RecoveryPolicy.choose
          ├─ empty? → PC attempt (Rust)  ─► commit chain ─► lock
          └─ else  → choose_value_lock
                        beam over queue (cached_legal_locks)
                        each node scored by eval_value:
                          board_quality + clear_reward + tslot + pc_proximity
                        ─► first lock of best line
       ─► replay_inputs ─► score_lock_metadata ─► BlitzScoreState
       (loop to 7200 frames)
```

## Staged measurement (each vs the 1.73–2.42M replay band)

- **(a)** value layer alone, PC disabled → confirms it survives a full 2-minute
  game and scores via all-spin/tetris (target: ≫ 68K, no top-out). Validates the
  fallback in isolation.
- **(b)** + opportunistic PC at empty boundaries → measure PC rate, longest
  streak, and score lift; confirm per-piece cost is now feasible (Rust only at
  boundaries).
- **(c)** + `pc_proximity` weight tuning → measure whether funneling raises the
  PC rate / score.

Recorded via `run_recovery_benchmark` + `format_recovery_report` on 10–15 seeds.

## Error handling / edge cases

- **Survival guarantee:** `choose_value_lock` returns a legal lock whenever one
  exists; `RecoveryPolicy` returns None only when no legal placement remains
  (genuine top-out), already handled by the session loop.
- **Hold/empty queue:** the beam handles hold via `cached_legal_locks(allow_hold)`;
  near queue end, depth is clamped to available pieces.
- **Well column:** default is a **dynamic well** (shortest column per board,
  Cold-Clear-style) — `dynamic_well=True`. The per-board well is chosen before
  evaluating well-dependent features (`well_depth`, bumpiness over non-well
  columns, T-slot patterns). A fixed-well override (`dynamic_well=False`,
  `well_col`) is retained for A/B comparison and tests.
- **Spin detection trust:** spin *execution* uses the existing lock-time
  `spin_kind` (authoritative). T-slot *setup* detection is heuristic; false
  positives only mis-rank candidates, never produce illegal moves.

## Testing

`py -3 -m unittest` (no pytest).
- **`value_eval`:** unit tests per feature on constructed grids — hole taxonomy
  (cavity vs overhang vs covered), tiered height, bumpiness, T-slot detection
  (positive + negative shapes), clear-reward by type, `pc_proximity` ordering.
- **`value_policy`:** on constructed boards, assert it (a) clears a line when an
  obvious line is available rather than topping out, (b) prefers a tetris/TSD over
  an equivalent single when both exist, (c) returns a legal lock whenever one
  exists. Small beam budgets for speed.
- **Integration:** a fast smoke test that `RecoveryPolicy.with_defaults` now uses
  the value fallback and survives N pieces on a constructed near-top board without
  topping out.
- **Measurement** is manual (not a unit test), as in Phase 1.

## Phase-2 roadmap (this spec is Spec 1 of 3)

- **Spec 1 (this):** value-driven recovery/fallback layer.
- **Spec 2:** opportunistic-PC tuning + funnel weighting; full 10–15-seed sweep.
- **Spec 3:** family-graph `sustain_value(hold, phase)` term in `eval_value`
  (the original Phase-2 seam) + bridge/landing integration.
