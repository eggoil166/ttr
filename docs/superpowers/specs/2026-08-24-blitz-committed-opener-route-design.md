# Design: Committed Guaranteed Opener Route (BLITZ PC, sub-project B1)

**Status:** approved design, not yet implemented
**Branch:** `blitz-family-graph`
**Supersedes the "suggested first move" in:** `docs/superpowers/handoffs/2026-06-22-blitz-pc-recurrence-consolidated.md`

## Problem

The BLITZ agent completes essentially no committed Perfect Clears. `diag_opener.py`
pinned the cause on seed 255808013: the opener commits a *signature* (`'1+1+2'`,
`goal_locks=10`) and then re-derives the plan from 5-preview belief every piece via
`choose_rust_pc_continuation_lock`, which returns `None` after 2-3 locks and never
recovers. The "1 PC/game" baseline was incidental fallback all-clears, not the
committed opener.

The root cause is a counting fact, not a tuning failure:

- A four-line PC consumes **10 pieces** (40 cells / 4 cells per piece).
- At the empty board the agent sees **7**: current + hold + 5 preview.

A 10-lock plan is therefore **not determinable** at commit time. The current code
commits to one anyway, then attempts to re-derive all 10 locks each piece from
belief. That is the phantom commitment.

Four alternative approaches are recorded as conclusively refuted in the handoff
(parity/feasibility gate, live belief-ranker re-entry screen, recognition library of
PC-able residues, post-PC chaining via budget bump). This design does not revisit
them.

Cold Clear's PC Loop is not a usable reference here: it requires a large preview,
which is exactly the resource this agent does not have at a realistic preview of 5.

## Approach: split the opener into a determined stage and a looked-up stage

The stage boundary is defined by **what determines a lock**, not by a fixed index:

| Stage | Determined by | Mechanism |
|---|---|---|
| 1 — setup | bag 1 alone (7 pieces, all visible at the empty board) | Commit a concrete route outright |
| 2 — completion | the remaining locks, which need bag-2 pieces | Look up once those pieces are visible |

For the hold-I PCO specifically the boundary falls at **6 locks placed with I
retained in hold**: bag 1 supplies 7 pieces, I is held rather than placed, so 6 of
bag 1's pieces are placed in stage 1, and the PC completes with the held I plus 3
pieces from bag 2 (6 + 1 + 3 = 10). A variant that does not hold I across the bag
boundary places 7 in stage 1 and needs 3 from bag 2. The executor must therefore
read the boundary from the route itself — `len(route.targets)` — and never assume a
lock index.

Stage 1 requires no search at all: the pieces are known and the setup is a fixed
placement sequence. Stage 2 needs a lookup, and by the time it fires the pieces it
depends on are on screen. This removes belief re-derivation from the opener
entirely.

Expected ceiling is the published PCO rate: **84.64% with I on hold**, 61.19%
without. `patterns.py::STANDARD_PCO_HOLD_I` already encodes the hold-I variant.

## Components

### 1. Route library (data)

Reuses the existing vocabulary in `patterns.py` unchanged:

- `PcTarget(piece, rot, row, col, cleared, ...)` — one board-independent placement.
- `PcRoute(name, targets, start_observation)` — an ordered placement sequence.
- `PcRouteObservation(current, hold, preview, next_queue_bag_index)` — the key.
- `PcTransitionLibrary(routes)` with `routes_for_observation(...)` — the selector.
- `save_pc_routes_json` / `load_pc_routes_json` — persistence.

Two libraries are generated and committed as JSON under `data/blitz/`:

- `pco_setup_routes.json` — stage 1. Keyed on the bag-1 observation.
- `pco_completion_routes.json` — stage 2. Keyed on the observation at the stage boundary.

### 2. Route generator (offline)

A driver script `build_opener_routes.py`, run once, output committed to git. Never
invoked at play time.

**Primary solver: the existing `pc_core` Rust crate**, reached through
`rust_core.solve_rust_pc_boundary` — the same path `coverage.py::opener_pc_exact`
already uses. It is exact, already built (`target/release/blitz_pc_core.exe`, with
`lto = true`), and fast enough that the enumeration below is not a concern.

**Cross-check oracle: the pure-Python solvers** in `pc_solver.py`
(`solve_visible_four_line_pc`, `solve_visible_pc_completion`). These are *not* the
generator — they run over a sample of the generated routes and must agree with the
Rust result. Two independently written exact solvers agreeing is materially stronger
evidence against the coordinate-bridge risk than either one self-reporting success.

Procedure:

1. Enumerate the 5040 bag-1 orderings. For each, derive the stage-1 setup placement
   sequence for the hold-I PCO and record it as a `PcRoute`.
2. **Deduplicate to distinct residues** before solving completions. The PCO setup
   collapses many bag-1 orderings onto the same residue shape, and a completion
   depends only on the residue plus the bag-2 prefix — so the completion search is
   over `distinct residues x bag-2 prefixes`, not `5040 x 5040`. Solve each with
   `solve_rust_pc_boundary`, recorded as a stage-2 `PcRoute` keyed on the
   observation at the stage boundary.
3. Record the measured coverage (solved prefixes / total prefixes) in the library
   metadata, so the achieved rate is a checked-in fact rather than a claim.

**Performance note.** `rust_core` invokes `pc_core` as a **subprocess per call**,
which at this problem size costs more than the solve itself. The dedupe in step 2 is
the primary mitigation. If process spawn still dominates, add a batch subcommand to
`pc_core` that reads many states from stdin and emits one result stream — rather
than reaching for a different solver.

### 3. Route executor (the wiring)

`_default_pc_hook` in `recovery.py`, the `at_empty` branch, stops calling
`choose_rust_pc_lock` and instead selects a stage-1 route from the library.

**The executor cannot reuse `state.queued` as-is.** `state.queued` holds `LegalLock`
objects, and `_emit_queued` validates by replaying `lock.input_sequence` against the
live board — an input sequence is board-dependent, so pre-baking locks at commit
time would go stale as the board fills. `PcTarget` is board-independent, so:

- `_CommitmentState` gains `route: PcRoute | None` and `route_index: int`.
- A new `_emit_route(board, state, config)` resolves `route.targets[route_index]`
  against the **live** board each piece, via `cached_legal_locks`, matching on
  `(piece, rot, row, col)`. This is a lookup, not a search.
- If no legal lock matches the target, the route is abandoned immediately
  (`state.route = None`) and control falls through to the bridge/fallback hooks.
  This mirrors the zombie-commitment fix already made for `state.active`.

The existing `state.queued` / `_emit_queued` path is left intact for the (currently
disabled) re-entry feature.

## Data flow

```
empty board
  -> observation (current, hold, preview[5], bag_index)
  -> stage-1 library lookup            -> PcRoute (stage-1 targets; 6 for hold-I PCO)
  -> per piece: _emit_route resolves target -> LegalLock -> RecoveryDecision
  -> stage-1 route exhausted; residue on board
  -> observation now includes bag-2 pieces
  -> stage-2 library lookup            -> PcRoute (completion targets; held I + 3 from bag 2)
  -> per piece: _emit_route            -> PC, board empty
  (any lookup miss or unresolvable target -> abandon route, fall through to bridge/fallback)
```

## Error handling

- **Stage-1 miss** (no route for the observation): fall through to existing
  behaviour. Should not occur once all 5040 orderings are covered; counted anyway.
- **Stage-2 miss**: expected roughly 15% of the time — this is the PCO's real
  failure rate, not a bug. Abandon the route and fall through to the value layer.
  Recorded distinctly from stage-1 misses in `PcFunnel`.
- **Target unresolvable against the live board**: abandon immediately. This
  indicates a generator or coordinate bug and must be surfaced, not silently
  retried.

## Testing

- **Import gate (hard):** every route in both libraries is replayed through ttr's own
  `Board` at import and must reach a genuinely empty grid. A route that does not PC
  fails the import. This is the defence against a silent coordinate/orientation
  mismatch in the generator, which would otherwise produce routes that look valid
  and clear nothing.
- **Unit:** `_emit_route` target-to-lock resolution; route abandonment on
  unresolvable target; stage-1 to stage-2 handoff at the route boundary; `_CommitmentState`
  reset at board-empty.
- **Regression:** the value-layer default must not move. `benchmark.py`'s
  `evaluate_recovery_seed` on the existing seed set, asserting the ~845K/785K
  recovery-harness scores hold.
- Tests run with `py -3 -m unittest`, not pytest.

## Success criteria

1. The opener PC completes **deterministically** on ~85% of seeds (the hold-I PCO
   rate), measured over a seed sweep — versus 0 committed completions today.
2. `pc_count >= 1` is attributable to the committed route, not incidental fallback
   all-clears. The `PcFunnel` must show it.
3. Full-game score does not regress below the current ~866K baseline.

Below ~60% completion indicates the coordinate bridge or the hold discipline is
wrong rather than the concept, since 61.19% is the no-hold-I PCO rate.

## Out of scope

- **Chaining and PC loops.** The DPC loop (an 8-line PC then a 6-line, chosen so the
  line counts realign bag phase) is the natural follow-on and addresses the
  family-graph finding that no guaranteed pure-PC loop exists from OSILZ. Separate
  sub-project.
- **PC re-entry.** Stays off (`pc_reentry_min_coverage = 1.1`).
- **The refuted approaches.** Not revisited.

## Risks

- **Coordinate/orientation bridge** between the generator's placement reasoning and
  ttr's `Board`. Highest-likelihood failure. Mitigated twice: by the hard import
  gate, and by the pure-Python cross-check oracle disagreeing with the Rust solver
  if either side's conventions are off.
- **Hold discipline.** The 84.64% figure assumes I is held correctly throughout. If
  the executor's hold usage drifts from the route's assumption, the rate collapses
  toward 61.19%. Route targets must record hold usage explicitly.
- **Generator runtime.** Largely retired by using `pc_core` plus the residue dedupe;
  the residual cost is subprocess spawn, not search. Escalation path is a `pc_core`
  batch subcommand, not a change of solver.
