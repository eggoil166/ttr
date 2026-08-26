# Handoff: Committed Guaranteed Opener Route — Outcome

> **For the next agent.** This records what was built, what it measures, and the
> one cheap improvement left on the table. It supersedes the "suggested first
> move" in `2026-06-22-blitz-pc-recurrence-consolidated.md`, which asked for
> exactly this. Branch `blitz-family-graph`, 27 commits, local only.
> Spec: `docs/superpowers/specs/2026-08-24-blitz-committed-opener-route-design.md`.
> Plan: `docs/superpowers/plans/2026-08-24-blitz-committed-opener-route.md`.

## TL;DR

The opener no longer re-derives a 10-lock plan from 5-preview belief every piece.
It commits a pre-computed route at the empty board, drains it one target per
piece resolved against the live board, and hands off to a completion route once
bag 2 is visible.

**Measured: the opener PC completes on 32.79% of bags.** That is the exact
population rate, computable from the committed libraries. Before this work the
committed opener completed **zero** times — the "1 PC/game" baseline was
incidental fallback all-clears.

> **Updated 2026-08-26.** The headline was 32.09% when this handoff was written,
> against a library in which 41 setup routes stranded their own residue. That
> generator fix is now applied and the setup library regenerated, so the figure
> is 32.79%. The 400-seed live sweep below (31.50%, SE 2.32) was measured on the
> *old* library and has not been repeated; at n=400 it could not have resolved
> the 0.69-point difference anyway. It remains the runtime's confirmation that
> the agent realises whatever the library contains.

The feature is **off by default** and now has a production entry point:

```
py -3 main.py --blitz-recovery-benchmark 200 --blitz-recovery-max-pieces 12 --blitz-opener-routes
```

`--blitz-opener-routes` loads `data/blitz/pco_*_routes.json` through
`ttr.agent.blitz.opener_routes.load_opener_route_libraries`;
`--blitz-opener-route-json` / `--blitz-completion-route-json` override the
paths and imply the switch. Without the flag the config is
`RecoveryConfig()` field for field, which
`test_a_flagless_config_is_exactly_the_default_recovery_config` asserts.

## Why 32%, not the 84.64% the spec promised

That criterion was a design-time error and was revoked mid-plan. 84.64% is PCO
*as a strategy* — every solution, both mirrors, flexible cell assignment. What
is built is **two rigid cell assignments** (`STANDARD_PCO_HOLD_I` and its
mirror), which only cover bag-1 orderings whose pieces reach their assigned
cells in forced queue order. Once the `I` is held on piece 1 the hold buffer is
spent and the rest arrive in order.

| | rate | note |
|---|---|---|
| Stage 1, standard | 1064/5040 = 21.11% | one rigid assignment |
| Stage 1, mirrored | 1064/5040 = 21.11% | exact piece-swapped image |
| Stage 1, combined | 1936/5040 = 38.41% | 872 standard-only, 872 mirror-only, 192 both |
| Stage 1, *keyable* | 1936/5040 = 38.41% | 0 stranded since the generator fix |
| Stage 2 | 4302/5040 = 85.36% | **matches the literature's 84.64%** |
| **Product** | **32.79%** | live sweep 31.50%, measured pre-fix |

**Stage 2 matching the literature is the strongest correctness signal on this
branch.** It is an independent implementation solving against a board our own
generator built, landing within 0.7 points of a published figure. Every point of
the shortfall is stage-1 rigidity, not a coordinate or solver defect.

Enumerating with `include_soft_drop=True` is load-bearing: it is the difference
between 1064 and 504 covered orderings. The runtime resolves through
`patterns._target_locks`, which enumerates with soft drop on, so the generator
must match or it silently discards half its reachable routes.

## The cheap improvement, applied

**41 of 2128 setup routes used to strand their own residue.** They left it as
`(current='I', hold=None, next_queue_bag_index=0)` — the setup placed its six
pattern pieces and the `I` then arrived as *current* rather than being held —
while all 8604 completion routes are keyed `(hold='I', bag_index=1)`.
`_compatible_start_observation` rejected the mismatch, so those stage-1 hits
could never reach a completion.

`build_setup_route` now takes `require_hold`, defaulting to the piece both PCO
assignments withhold, and enforces it **at the DFS base case** — so `walk()`
backtracks to the hold-using realisation instead of returning the hold-free one
it happened to find first. All 41 orderings had such a realisation (41/41,
verified by exhausting the DFS), so the fix recovered every point without
solving anything new.

- `require_hold` is a **parameter**, not the hardcoded `'I'` this document
  originally proposed. The tuck fixture in the tests places the I itself and
  holds a J; hardcoding the letter makes
  `test_a_landing_reachable_only_by_tucking_is_still_found` fail.
- **The completion library did not change** — checked, not argued. The full
  generator was re-run (both stages, both patterns, 8895s) into a scratch
  working directory, and `pco_completion_routes.json` came out **byte for byte
  identical**, same MD5. Both residue masks were unmoved
  (`970545045379` / `970603765511`), which is why: they are stage 2's only
  board input.
- The other 2087 routes are untouched. The regenerated setup library has the
  same 2128 route names, and **exactly 41 have different targets — precisely
  the 41 that used to be hold-free**, not merely 41 of them. No
  `start_observation` changed.
- Coverage did not shrink: `orderings_solved` held at 1064 per pattern, so
  constraining the search cost no orderings, and cost 24s of the 2424s sweep.
- `HoldFreeSetupRouteDefectTest` became `NoStrandedSetupRouteTest` and now pins
  the absence of the defect and the coverage metadata that reports it.

## Load-bearing invariants — read before refactoring

**1. `require_all_clear` is the only thing separating the mirrors.**
`_route_observation` reads the queue and **never the board**, so the standard and
mirrored residues share a transition key and *every* completion lookup returns
both mirrors' routes. `_emit_route` validates only `targets[0]`, which the wrong
mirror routinely satisfies. Without the `route_reaches_empty` filter at the
stage-2 call site the runtime commits a `pco-completion-standard-*` route onto a
mirrored residue and emits from it. One test guards it. **The structural fix is a
board or mask key on `PcRoute`**, which removes the hazard instead of testing
around it, and would let the commit path stop replaying two four-lock routes on
every admitted board.

**2. Hold discipline is enforced in exactly one place.**
`route_exec.resolve_target` compares `lock.used_hold == target.used_hold`.
`patterns._matches_target` does **not** — it predates the field. So the obvious
cleanup "delegate to `_target_lock`" silently deletes hold discipline from the
opener. `test_hold_flag_discriminates` fails loudly if it happens.

**3. Regeneration depends on which ordering the sweep covers first.**
The stage-2 keying is taken from the first *keyable* covered ordering. That is
now asserted; before the assert, a hold-free first ordering would have keyed the
entire stage-2 library unreachably.

## How to read the funnel

`PcFunnel`'s route counters carry their own caveats in `recovery.py`; the short
version:

- `route_miss_completion` is a **rate**, latched one charge per residue. Safe to
  divide by.
- `route_miss_unresolvable`, `route_miss_defective`, `route_miss_gated` are
  **signals**, recharged per piece. A count of 40 may be one broken entry seen
  forty times. **Never divide by them.**
- **Assert `route_miss_defective == 0` before computing any rate.** Nonzero means
  the library is malformed and every coverage number is unreliable. This is a
  gate, not a caveat — `probe_pc_funnel.py` now enforces it in code.
- `route_miss_setup` is **not an opener metric**: it is charged at every empty
  board, so it fires on successful seeds too (the post-PC bag-2 lookup).
- The funnel does **not** close arithmetically. `route_commit != route_complete +
  route_bail` — a route exhausting on a non-empty board is dropped uncounted,
  which is the legitimate stage-1 → stage-2 handoff.
- `route_commit` is a stage-1 rate **only within an opener-scoped window**. Stage
  1 re-fires at every empty board, so over a full game it counts every
  bag-phase-1 all-clear commit. The measurement used `--max-pieces 12`.

**Seed-source trap:** sequential seeds `1..N` yield only 611 distinct first bags
of 5040 and over-report this opener by ~11 points (49.45% vs ~39.8%). Use
uniformly drawn seeds. `probe_pc_funnel.py`'s docstring carries the table.

## Regression posture

The default path is **structurally** unchanged, not merely observed to be:
across 27 commits `recovery.py` has five deleted lines, all in one
pure-predicate refactor; every new block is behind an `is not None` guard; and
`state.route` cannot become non-`None` without a library. Both historical
baseline seeds reproduce exactly — `255808013 → 845,188`, `686087737 → 785,786`.

`probe_default_regression.py` reproduces the stronger fingerprint: restore
`ec9645d`'s `patterns.py` / `recovery.py`, replay a fixed 80-piece prefix on
three seeds, and compare score, level, pieces, frames and the per-source lock
histogram. It is more valuable than the headline number — keep it.

> The `(845K, 785K)` baseline pair is `(255808013, 686087737)`. An earlier plan
> document cited `550069346`, which is from an unrelated Rust-fork plan and has
> no baseline. It scores 883,598; do not read that as a pass.

## Parked, pre-existing, not caused by this work

- **`patterns._matches_target` ignores `used_hold`**, so `_route_start_choice`
  and `runner.py`'s route-following can select a hold lock for a no-hold target.
  Fixing it changes route-following package-wide. Own ticket.
- **`_LEGAL_LOCKS_CACHE` reaches 6.3 GB** on a single default-config full game;
  `evaluate_recovery_seed` never clears it, only the probes do. Most likely thing
  to bite an unrelated reader. Own ticket.

## Open decisions for a human

1. **17.9 MB of JSON is committed.** ~6 MB is three fields nothing reads
   (`expected_hard_drop_cells`, `expected_soft_drop_cells`,
   `expected_score_delta`, all `null` on all 10,732 routes; `pc_target_from_data`
   reads them via `data.get`, so omitting them is load-compatible). Dropping
   those and `indent=2` cuts the artefact to roughly a third. The repo already
   gzips its `.ttrm` corpus.
2. ~~**Apply the 41-route generator fix?**~~ Done — see above.
3. ~~**Wire a production entry point**~~ Done —
   `--blitz-recovery-benchmark` / `--blitz-opener-routes`, off by default.
4. **`--arr/--das/...` do not reach the recovery agent.** This CLI defaults to
   `das=4.6` and `RecoveryConfig` to `DEFAULT_HANDLING` at `das=10`, so
   forwarding the handling flags would move every recovery number on a run that
   passed no flags and invalidate the 845K/785K baselines from the command
   line. Deliberately not wired; if the recovery agent should be tunable, it
   needs a handling flag of its own and a re-baseline.
