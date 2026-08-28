# Handoff: BLITZ PC Chaining — the Chain Library, and Why It Is Not Only a Library

> **For the next agent.** Branch `chain-library`, off `pco-tilings` at
> `df0148b` — **not** off `blitz-family-graph`, see *Where to branch from*
> below. Worktree `C:/Users/danie/ttr/.worktrees/chain-lib`. Tests
> `py -3 -m unittest`, NOT pytest. Never push, never merge.
>
> Nothing under `ttr/`, `data/` or the generators is touched. Everything here
> is measurement, in `scratch/`, plus this document. `py -3 -m unittest` runs
> 399 tests with **1 failure and 1 error, both pre-existing** — the sonic-tuck
> score assertion in `test_agent_package`, and `test_tui` failing to import
> `textual`. That is the stated baseline exactly; nothing new.

## TL;DR

The chain works. Every structural claim the prior investigation made about it
survives the four-combination opener library. What does not survive is the
**cost model**, and it fails in two independent places, each of which on its
own makes the recommended build impossible:

1. **Exact cover cannot enumerate a chain finish.** The recommended plan —
   "turn the completion into a cell assignment, not a solve… the single
   highest-leverage engineering decision in the plan" — rests on the residue's
   28-cell complement being tiled by tetrominoes. It is not. A finish clears
   lines, and a lock placed after a clear does not occupy a tetromino-shaped
   set of the *original* region. Measured against ground truth: **14 of 20
   committed, replay-verified PCO stage-2 routes** contain such a lock.

2. **A two-stage chain forces a seven-lock solve, and seven-lock solves cost
   47–130 s.** Measured on this machine. The finish's key space is
   `7 holds × 5040 bag-3 orderings = 35,280`, and no prefix collapses it
   because all seven pieces are consumed. **≈490 hours for one residue.**

The way out is a **three-stage chain** — bridge (3) + setup (3, no clears, so
cell assignment *is* valid there) + completion (4 locks, the opener's own
stage-2 shape, **0.1 s**). That is a 500× cost reduction, and it completes a
second perfect clear end to end through `_default_pc_hook`. **One predicate
stops it**: stage 2 commits through `_commit_library_route(...,
require_all_clear=True)`, which replays every candidate to an *empty* board
first, and a three-placement setup route leaves sixteen cells.

So the headline correction to the previous handoff is this: **chaining is not
purely a libraries problem.** It is a libraries problem *plus one runtime
predicate*, and without that predicate the libraries are unaffordable by two
and a half orders of magnitude.

Nothing here needed `recovery.py` edited. The mutation that proves the point is
a monkeypatch inside the probe, reverted in a `finally`.

## Where to branch from — a correction to the brief

The brief says to branch from `blitz-family-graph`. That branch is at `4d87dfb`
and carries `opener_pc_rate = 0.3279`, the two-combination hold-`I` library.
The four-combination library the brief describes (0.5430, 3452/5040) is on
**`pco-tilings` at `df0148b`**, a strict descendant of `blitz-family-graph`
(`git merge-base --is-ancestor` confirms; seven commits ahead, no merge
needed). Branching where the brief says measures the wrong library. This branch
is off `pco-tilings`.

## Measurement 1: the landing distribution

400 uniformly drawn bag-1 orderings, replaying the committed libraries the way
the runtime commits them — stage 1 takes the first keyed route that resolves
(the value order), stage 2 the first that replays to empty.
`scratch/probe_landing_dist.py`.

    samples=400  stage1=271 (0.6775)  pcs=219 (0.5475)
    combination used: standard 154, standardZ 65, mirroredS 29, mirrored 23
    landing phase: 5 on 219 of 219
    landing hold:  S 43  O 43  J 37  Z 33  I 24  L 23  T 16

Both rates match the committed coverage metadata (0.6849 / 0.5430) inside
sampling error, which is the check that the replay is faithful.

**The phase arithmetic did not move.** The brief's worry — that different
withheld pieces change it — is answered: they cannot. The phase advance across
an empty-to-empty stretch is `placements + Δ(hold occupied)`; the opener always
starts hold-empty and always ends hold-occupied (a swap against a full hold
never deals, and a swap always *puts* a piece in), so it advances 11 and lands
on phase 5 whatever it withheld. Only the *contents* of the hold changed, from
the prior investigation's `O7 J7 S6 Z5 I3 L3 T2` to the spread above.

One derived number the build needs: the bridge's four available pieces are
`{landing hold} ∪ bag2[4:7]`, and **T is among them on 107 of 219 landings
(48.9%)**. That matters for parity, below.

## Measurement 2: the tiling count — and why it is the wrong number

`scratch/screen_tilings.py` enumerates every twelve-cell residue three
tetrominoes can leave inside the bottom two rows without an overhang — **1008**
of them — and counts the tilings of each complement by every multiset a
seven-piece finish could supply.

    holds covered:  0:101  1:139  2:149  3:248  4:66  5:91  6:32  7:182
    the 182 residues that cover all seven holds carry 79–151 tilings each

So the answer to the question that was to decide "45-minute job or dead end" is
**not rigid**: 79–151 tilings, against the PCO residue's two. On its own that
reads as good news.

It is not usable, for the reason in the TL;DR. `scratch/probe_cell_model.py`
translates twenty committed, replay-verified PCO stage-2 routes back into
region coordinates with the clear-aware mapping (a model row is gone once its
ten cells are filled; survivors keep their order) and asks whether each lock
comes back as a tetromino:

    14/20 committed, replay-verified PC routes contain a lock whose region
    cells are not a tetromino.

A worked example, from `pco-completion-standard-IJLOSTZ`:

    I  [(0,2),(0,3),(0,4),(0,5)]
    I  [(1,3),(1,4),(1,5),(1,6)]
    J  [(0,6),(2,6),(3,5),(3,6)]     <-- model row 1 cleared underneath it
    S  [(2,4),(2,5),(3,3),(3,4)]

I built the cell-assignment DFS first (`scratch/chain_lib.py`, which carries the
clear-aware coordinate transform and is still the right machinery for a
*no-clear* stage) and ran it against three such routes before believing this.
It found none of them.

**Why stage 1 gets away with it.** `build_setup_route` rejects any lock with
`lines_cleared`, and six pieces into 24 cells never completes a row. The trick
is not "exact cover works for PC libraries"; it is "exact cover works for stages
that do not clear". A chain *setup* qualifies. A chain *finish* cannot:

> If no row clears before the last placement then every row still has an empty
> cell, there are exactly four empty cells left, so each row has exactly one —
> and the last piece must cover one cell in each of four rows, which only a
> vertical `I` does. The no-early-clear finishes are exactly the
> vertical-`I`-in-the-last-column family and nothing else.

**Parity, while it is in view.** A 4x10 region is checkerboard-balanced and only
`T` is unbalanced, so the ten placed pieces must contain an even number of `T`s.
This never blocks a landing: bag 3 supplies exactly one `T`, and if the bridge
cannot place a `T` the finish leaves bag 3's `T` in hold instead. Both branches
appear in the screen output as the one-of-each and the "two H', no T" multisets.
Read it as a constraint on which multiset the finish uses, not as a coverage
loss.

## Measurement 3: the finish is completable — 82%

`scratch/probe_finish_rust.py`, 28 `(bridge-end hold, bag 3)` pairs against
residue `1073138892800` (`#.....###.` over `###..#####` in the bottom two rows),
solved at seven locks and then **replay-validated on the Python board**:

    plans 23/28   replay-validated 23/28 = 0.821
    H'=I 2/4   J 4/4   L 4/4   O 3/4   S 4/4   T 4/4   Z 2/4

Every plan the solver found bridged — zero coordinate failures. **This is the
opener's own stage-2 number (0.854) at seven locks instead of four.** The
chain's completability is not in doubt. Only its price is.

## Measurement 4: bridge supply is ample; canonical-residue coverage is not

`scratch/probe_bridge_supply.py`, 20 real opener landings, no solver:

    bridges per landing: mean 508, overhang-free mean 79 (min 20, max 177)
    residue 1073138892800 reachable on  1/20 landings
    residue 995910221824 reachable on  4/20 landings

Two things follow, and they pull in opposite directions.

**Every landing offers an overhang-free bridge** — the worst of twenty offered
twenty of them. So `completion_trigger_max_covered` need never be raised for the
chain; generate overhang-free bridges and the gate admits them as they are. That
retires the one thing that blocked the prior investigation's prototype.

**A single canonical residue covers 5–20% of landings.** That is the arithmetic
the tiling screen already predicted: the bridge chooses three of four available
pieces, so it offers four of the 35 three-letter multisets, and a residue
admitting `n` distinct-letter tilings is reachable roughly `n x 4/35` of the
time. The second residue above admits two and measured 4/20 = 20%; the first
admits (in practice) one and measured 1/20 = 5%. **The chain's coverage is
bounded by residue count, not by completability**, which is the mirror image of
where the opener's shortfall sits.

## The cost, measured

| solve | budget | time |
|---|---|---|
| 7 locks, 12-cell residue, 4 lines | cand 16, states 20k | **47.1 s** (4 plans) |
| 7 locks, same | cand 16, states 20k | 55.6 s (0 plans) |
| 7 locks, same | cand 32, states 60k | **129.6 s** (9 plans) |
| 4 locks, 24-cell residue | cand 64, states 200k | **0.1 s** |

Key spaces, which is where the hours come from:

| library | keys | why |
|---|---|---|
| bridge, phase 5 | **308,700** | `(hold, bag2 tail)` = 1470, times 210 bag-3 prefixes |
| finish, two-stage | **35,280 per residue** | 7 holds × 5040 orderings, no prefix collapse |
| setup, three-stage | 1470 solves | `(H', bag3[0:3])`, cell assignment, free |
| completion, three-stage | ~5000 solves at 0.1–3 s | the opener's own stage-2 shape |

**The bridge key space is a second correction to the previous handoff**, which
says "the bridge is keyed on `(hold, tail of the current bag)` = 210 orderings".
It is not. `patterns.transition_key` keys on the **full five-deep preview**, and
a phase-5 landing's preview is `bag2[5], bag2[6], bag3[0], bag3[1], bag3[2]` —
three pieces the bridge never touches but which are in its key regardless. So
1470 bridges expand to 308,700 entries, a factor of 210. That is fixable — a
`preview_depth` field on `PcRoute` and a prefix index in `PcTransitionLibrary`,
purely additive, existing routes unaffected — but it is work that has to be
budgeted, and it is a `patterns.py` change, not a free one.

## The three-stage chain: it completes, and what blocks it

`scratch/probe_three_stage.py`. From a real opener landing, build three routes —
bridge (3 placements, phase 5 → 1, no clears, overhang-free), setup (3
placements, no clears, leaving a 24-cell residue), completion (4 locks, solved
by the Rust solver at the opener's own budget) — put the bridge in the stage-1
library and the other two in the stage-2 library, and drive `_default_pc_hook`
decision by decision:

    opener pco-setup-mirroredS-ZTISLOJ
    landing: current=T hold=L preview=ZOOTL phase=5
    736 flat three-placement bridges, 92 overhang-free
    bridge mask=136427077632 -> setup mask=686792110080
      four-lock solve HIT in 0.1s

    runtime as shipped
      3 decisions ['pc-route']  empty=False
      funnel: route_commit=1 route_pieces=3 route_miss_unresolvable=1

    require_all_clear MUTATED OFF
      10 decisions ['pc-route']  empty=True
      funnel: route_commit=3 route_pieces=10          (no bails, no misses)

Ten placements, every one `pc-route`, **three** library commits, a genuinely
empty board, and no solver at play time.

The single obstruction is at the stage-2 call site:

```python
emitted, coverage_gap = _commit_library_route(
    board, state, config, config.completion_route_library,
    require_all_clear=True,
)
```

`require_all_clear` replays each candidate to an empty board before committing
it. It exists because `PcRoute` carries no board key and
`routes_for_observation` matches on the queue alone, so without it the runtime
commits a route built for a different board. It is a *proxy for board identity*,
and it happens to also forbid any intermediate stage. **Both the previous
handoff and the outcome handoff already name the real fix: "the structural fix
is a board or mask key on `PcRoute`."** With a mask key, board identity is
checked directly, the all-clear proxy is no longer needed, an intermediate stage
becomes expressible, and the O(candidates)-replays-per-lookup cost goes away as
well. One change unlocks all three.

Note the funnel named the failure with no debugging, again: `route_miss_
unresolvable=1`, exactly as its docstring says it would.

## Value ordering: checked, not hoped

The brief asks that a chain route never displace a stronger opener route under a
shared start observation. Measured over the committed libraries rather than
argued:

    setup:      7560 routes, 3452 distinct keys, phases {1: 7560}, holds {None: 7560}
    completion: 15528 routes, 11330 distinct keys, phases {1: 15528},
                holds {I: 8604, Z: 3462, S: 3462}

`transition_key` includes `next_queue_bag_index`, so:

- **Stage 1 cannot collide.** Every opener setup route keys at phase 1 with
  `hold=None`; a chain bridge keys at phase 5 with a hold that is never None.
  Different key, always. The bridge cannot displace a setup route and cannot be
  displaced by one.
- **A two-stage chain finish does collide.** It keys at phase 1 with
  `H'` ranging over all seven pieces, and the opener's completions key at phase
  1 with `I`/`Z`/`S`. By the landing distribution that is `S 43 + Z 33 + I 24 =
  100` of 219 landings — 46% — sharing the stage-2 key space. Correctness
  survives (`require_all_clear` replays each candidate before committing), but
  every opener residue then pays replays against chain routes and the reverse,
  and the library is already sharing keys internally: 15528 routes over 11330
  keys.
- **A three-stage chain completion does not collide at all.** Its boundary is
  three bridge plus three setup placements past a phase-5 landing, so it keys at
  **phase 4**, and every route in both committed libraries keys at phase 1.

That is a third, independent reason to prefer the three-stage split: it is the
only one of the two structures that keeps the chain out of the opener's key
space entirely.

## What I would build, and what it costs

In order, and do not start at step 3:

1. **Mask key on `PcRoute`** (or an equivalent board key), replacing
   `require_all_clear` as the identity check at stage 2. Small, and it is the
   prerequisite for everything below. The test that must keep passing is the one
   currently standing in for it — the guard that a mirrored completion is not
   committed on a standard residue.
2. **`preview_depth` on `PcRoute` and a prefix index in
   `PcTransitionLibrary`.** Additive: routes without it index exactly as now.
   Turns the bridge library from 308,700 entries into 1470.
3. **Bridge generator**, phase 5, keyed on `(landing hold, bag2 tail)`, emitting
   overhang-free three-placement bridges only. `scratch/probe_three_stage.py`'s
   `flat_steps` is the enumerator; 92 of 736 bridges were overhang-free at the
   landing sampled, so the supply is ample. Choosing overhang-free at generation
   time is better than raising `completion_trigger_max_covered`, and costs
   nothing.
4. **Setup generator**, three no-clear placements onto a *chosen* 24-cell
   residue shape. This is `build_setup_route` almost unchanged — the same
   branching-factor-two DFS, the same tiling narrowing — and it does not even
   need `chain_lib`'s coordinate transform, since nothing clears. Pick the
   residue shape the way the opener picked PCO: one shape, measured stage-2
   rate, retiled for coverage.
5. **Completion generator**, four locks, at phase 4. The same code path as
   `build_completion_routes` with a different `bag_index` and a variable held
   piece. Budget it at the opener's 8895 s scale, not at 490 hours.

**Expected rate.** Chain rate = P(bridge reaches the chosen residue) × P(setup
reaches the chosen 24-cell shape) × P(completion solves). The third is ~0.85 by
analogy with the opener and the 0.82 measured here. The first is the weak one:
the best twelve-cell residues admit only one to five three-piece tilings (710 of
1008 admit exactly one), and the bridge picks three of four available pieces, so
a *single* residue covers roughly `nsets × 4/35` of landings — 11% for one
tiling multiset, 23% for two. **Plan for several residues, not one**, and note
that this is exactly why the opener needed four combinations to get from 0.33 to
0.54.

## Things that cost me time — read before repeating them

- **A seven-lock finish needs eight pieces on the board and a ninth behind
  them.** `_board_from_blitz_rust_boundary(current, hold, preview, ...)` builds
  `Board([current, *preview])`, so a five-deep preview gives six queue entries
  and the *seventh* placement finds no legal lock for a piece that is plainly
  the current one — the queue cannot spawn past it. Symptom: every Rust plan
  fails `_replay_rust_locks`, which reads exactly like a coordinate-bridge
  defect. Pass `bag3[1:7]` plus a filler bag.
- **`PYTHONPATH` separator on Windows is `;`, not `:`.** A `:` silently gives
  `ModuleNotFoundError: No module named 'ttr'` from `scratch/`.
- The `pc_core` binary is gitignored, so a fresh worktree has none. The one at
  `C:/Users/danie/ttr/ttr/agent/blitz/pc_core/target/release/` is built from
  byte-identical sources (`diff -r` clean) and can be copied.
- **The Write tool emits CRLF on this machine** and the repo is LF-only. Write
  scratch files with a bash heredoc, or rewrite the bytes afterwards. Long
  heredocs get truncated by the harness; split them.

## Parked

- `_LEGAL_LOCKS_CACHE` still has no production clear; the probes here clear it
  on an interval, as everything else does.
- `family_graph.advance_phase` still encodes the hold-free phase law and still
  has no production callers. The previous handoff asked for it to be deleted or
  given the hold term; it has not been.

## What is in this branch

`scratch/`, none of it wired into anything:

| file | what it measures |
|---|---|
| `probe_landing_dist.py` | the landing distribution over the current library |
| `screen_tilings.py`, `tiling_count.py` | the 1008-residue tiling screen |
| `probe_cell_model.py` | the exact-cover refutation, against ground truth |
| `chain_lib.py` | clear-aware region DFS; the transform is reusable, the model is not |
| `probe_finish_rust.py` | 82% finish coverage for one residue |
| `probe_three_stage.py` | the three-stage chain, and the `require_all_clear` isolation |
| `probe_finish.py` | the cell-assignment finish search — kept as the refuted approach |
| `probe_bridge_supply.py` | 508 bridges a landing, and how rarely one named residue is among them |
