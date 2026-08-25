# Handoff: BLITZ PC Chaining — Findings

> **For the next agent.** This is the follow-on to
> `2026-08-25-blitz-committed-opener-route-outcome.md` (one PC on 32% of bags,
> deterministically) and it answers the question that handoff left open: what it
> takes to make PCs *recur*. Branch `blitz-pc-chaining`, off `blitz-family-graph`.
> Tests: `py -3 -m unittest`, NOT pytest. Never push or merge.
>
> **Worktree note.** The harness provisioned a worktree of the wrong repository
> (`goodshit`, which is `ttrvs` — a different codebase). This work was done in a
> worktree of `ttr` created at `C:/Users/danie/ttr-wt-pcchain` on a new branch
> `blitz-pc-chaining`. The main checkout at `C:/Users/danie/ttr` was read only
> and its working tree is untouched.

## TL;DR

1. **Two of the three arithmetic claims in the brief are wrong**, and the
   correction changes what has to be built. The opener lands on **phase 5, not
   phase 4** (measured, 33/33), because the hold buffer is a one-piece phase
   offset and the opener spends it. And a repeated four-line PC **does** return
   to its starting phase — after seven of them, because 3 generates `Z/7`.
2. **The runtime carries over completely.** Confirmed by mutation-tested tests:
   nothing in the committed-route machinery is specialised to the opener's
   phase, and a second route commits at the empty board the first one leaves,
   with zero changes to `recovery.py`. **Chaining is a libraries-and-structure
   problem, not a runtime problem.**
3. **The real loop constraint is `total lines ≡ 0 (mod 14)`** — and it is a
   statement about *empty boards*, not about PCs, so non-PC bridge play cannot
   realign anything. Fourteen lines / thirty-five placements is the floor.
4. **New structural result, and the most useful thing here after (2):** every
   subsequent PC in a chain is **fully deterministic** — it needs no belief
   search and no unseen-tail handling. Playing out the rest of the current bag
   (`(1 - phase) mod 7` placements, all of them already visible) lands the board
   at phase 1 with a *complete* fresh bag in view. The opener is the hard case,
   not the chain.
5. **The two-line PC loop is refuted by measurement**: 2.4% solvable from an
   empty board (8/420). Do not spend time on it.

## What the brief got wrong, with evidence

### The opener lands on phase 5, not phase 4

`next_queue_bag_index` is `pieces_dealt % 7`, and

    pieces_dealt = placements + (1 if hold occupied) + 1   (the current piece)

so the phase advance across any empty-to-empty stretch is
`placements + Δ(hold occupied)`, **not** `placements`. The committed opener
starts `hold=None` and necessarily ends with the hold full — the PCO completion
has to swap the `I` out of hold to place it, which puts the then-current piece
in. So it advances **11**, not 10, and lands on phase 5.

Measured by replaying committed `(setup, completion)` route pairs on real
boards (`scratch/probe_landing.py`, 40 samples, 33 completions):

    33/33  phase=5  dealt=12  placed=10  hold occupied
           holds seen: O 7, J 7, S 6, Z 5, I 3, L 3, T 2

The existing family graph agrees and always did — `graph_run2.json` records the
transition `(None,1) → phase 5` six times and `(hold,1) → phase 4` forty-one
times, the difference being exactly whether the hold was already full. The
`(hold, phase)` landing distribution in that file is the independent
confirmation; nobody had read the hold term out of it.

`family_graph.advance_phase(phase, height)` encodes the *hold-neutral* version
(`phase + 2.5*height`) and is correct only for a PC that neither fills nor
empties the hold. It has no production callers — tests only — so it was left
alone, but do not build on it without the hold term.

### A repeated four-line PC does return to its own phase

The brief: *"since 10 is never ≡ 0 (mod 7), a repeated four-line PC can never
return to the phase it started from. It stops dead after one, by arithmetic."*

Ten placements advance the phase by 3 (hold unchanged), and 3 is a unit mod 7,
so the orbit is the whole cycle:

    1 → 4 → 0 → 3 → 6 → 2 → 5 → 1

Seven four-line PCs are 70 placements, 28 lines, and land exactly where they
started. What is true is the weaker claim: **no single four-line PC returns**,
so one library is not enough — you need one per phase you land on, or a shorter
loop. That is a cost statement, not an impossibility. Pinned by
`BagPhaseLawTest.test_a_repeated_four_line_pc_returns_to_its_phase_after_seven`.

### What the brief got right

The DPC 8+6 structure and its 35 pieces ≡ 0 (mod 7). And there is a cleaner way
to say it: a PC clearing `L` lines takes `2.5L` placements, `5` is invertible
mod 14, so

    Σ placements ≡ 0 (mod 7)   ⟺   Σ lines ≡ 0 (mod 14)

**Fourteen lines is the floor for any loop**, and it does not have to be split
across several PCs — a single 14-line PC is 35 placements and loops on its own.
Every partition works: `8+6`, `4+4+6`, `4+10`, `2+12`, seven `2`s, one `14`.
Pinned by `test_a_pure_pc_loop_must_clear_a_multiple_of_fourteen_lines`, brute
forced over every multiset rather than restated.

**The constraint is about empty boards, not about PCs.** Any stretch from one
empty board to another clears exactly `0.4 ×` its placements, whatever is played
in between, so interleaving ordinary non-PC play changes nothing. *There is no
such thing as a phase-realigning bridge that is not itself lines.* The June
handoff's "height-mixing (4/6-line realignment)" idea is subject to this: it can
only realign by clearing lines, and the totals still have to hit a multiple of
14.

### Why 8+6 specifically

Once the opener has filled the hold, every subsequent boundary carries a held
piece. Enumerating the two-stage partitions of 14 lines from `(None, 1)`:

| loop | placements | intermediate boundary |
|---|---|---|
| **8 then 6** | 20, 15 | **(hold, 1)** — full fresh bag visible |
| 2 then 12 | 5, 30 | (hold, 0) — bag-aligned, but see below |
| 4 then 10 | 10, 25 | (hold, 5) |
| 6 then 8 | 15, 20 | (hold, 3) |

`8 then 6` is the only two-stage loop whose intermediate boundary sits at phase
1, and `2 then 12` — the other bag-aligned one — dies on the two-line
measurement below. That is why the community landed there. It is not, however,
a reason the *other* structures are unreachable: see the next section.

## The finding that changes the plan: chaining needs no belief

At an empty board at phase `p` with the hold occupied, the pieces still in the
current bag are `current` plus slots `p..6` — at most six, and `current` plus a
five-deep preview covers six. **They are all already visible.** Playing them out
takes `(1 - p) mod 7` placements and leaves the board at phase 1 with the hold
untouched and a *complete* fresh bag in view (six visible, the seventh deducible
as the bag's missing letter).

For the opener's landing at phase 5 that bridge is **three placements**, and the
remaining seven placements of a four-line PC come out of that one fresh bag:

    (hold X, phase 5)  --3 placements, rest of bag 2-->  (hold, phase 1)
                       --7 placements, all of bag 3-->   perfect clear

Both halves are certain. Nothing in the chain ever has to commit before the
pieces it depends on are visible — which is precisely the thing that forced the
opener into two stages and cost it 67 of its 100 points. Pinned by
`BridgeToPhaseOneTest`.

Deficit check across all phases (placements needed, minus pieces certain at the
phase-1 boundary): every phase admits a zero-deficit split of a ten-placement
PC. Phase 1 itself is the awkward one, which is why the *opener* needs stage 2
and the chain does not.

This reframes the cost. The key space of a naive phase-5 library is
`hold(7) × ordered-3-of-bag2(210) × ordered-3-of-bag3(210) = 308,700` — a
non-starter. Split at the bridge and it collapses: the bridge is keyed on
`(hold, tail of the current bag)` = **210 orderings** (fewer if the bridge never
touches hold), and the completion is keyed on one residue mask × **5040** bag
orderings.

## What of the existing machinery carries over

**All of it. Confirmed, not assumed.** `tests/test_blitz_pc_chaining.py`
`RuntimeIsPhaseAgnosticTest`:

- `test_a_route_keyed_at_a_non_opener_phase_commits` — a library keyed at each
  of the seven phases commits at that phase.
- `test_a_second_route_commits_at_the_board_the_first_one_empties` — the
  chaining claim end to end: a committed route clears the board, the hook's
  empty-board branch charges `route_complete` and drops the commitment, stage 1
  re-runs against the *new* observation at a *different* bag phase, and a second
  route keyed there commits and emits. `route_bail == 0`,
  `route_miss_setup == 0`.
- `test_a_missing_second_phase_library_is_the_only_thing_that_stops_it` — the
  control. Same run, second route removed: `route_miss_setup == 1` and the hook
  returns `None`. The second commit came from the library, not from the runtime.

**Mutation tested.** Restricting stage 1 to `board.pieces_dealt % 7 == 1` — the
smallest possible way to make the runtime phase-specific — fails 8 of the 12
tests including both chaining tests. Reverted; the suite passes clean.

So: commit a route, drain it one target per piece resolved against the live
board, hand off between stages, abandon rather than drift, funnel that says why
— **all of it is phase-agnostic and all of it carries.** The one thing to know
is that "stage 1" is not an opener stage: `_commit_library_route` fires at
*every* empty board, which is exactly what makes chaining free at runtime. The
existing `route_miss_setup` comment already says this ("charged at every empty
board, so it fires on successful seeds too"); it is now load-bearing rather than
a caveat.

Two carried-over hazards to plan around:

- **`_route_observation` reads the queue and never the board.** For the opener
  this collides the two PCO mirrors and is worked around by
  `route_reaches_empty`. For a chain library it is worse: many *different*
  bridge residues will share a queue key, and the runtime will replay each
  candidate to empty until one works. That is O(candidates) board replays per
  lookup. **A board or mask key on `PcRoute` stops being a nice-to-have here.**
- **A bridge route and a completion route both key at phase 1** (the bridge's
  own start is phase 5, but its *residue* observation is phase 1, and so is the
  opener's stage-2 residue). Whatever library holds them must disambiguate on
  the board, not the queue. Same fix.

## Measured: the two-line PC loop is dead

Seven consecutive two-line PCs are 35 placements and 14 lines — a legal loop,
and an attractive one: five placements need only `hold + current + preview[0:4]`,
so *every* stage is certain at *every* phase with no handoff at all, and the
score rate is higher than a four-line chain's (3500·level all-clear + 400·level
double per five pieces, versus 3500 + 1600 + 800 b2b per ten).

It does not exist. `scratch/probe_2line.py`, 30 boundaries per (hold, phase)
cell, exact Rust solves with soft drop:

| | solved |
|---|---|
| hold occupied | 5/210 = **2.4%** |
| hold empty | 3/210 = **1.4%** |

Best single cell was 10% (hold, phase 0); four of the fourteen cells were 0/30.
A chain needs seven in a row. Refuted.

## Measured: solver cost, which is what gates the build

Timings on this machine, `blitz_pc_core.exe`, soft drop on:

| solve | budget | time |
|---|---|---|
| 10 locks, empty board, 4 lines | cand 64, states 200k | **>120 s** (killed) |
| 10 locks, empty board, 4 lines | cand 20, states 12k | 1.7 s (exhausts early) |
| 7 locks, 12-cell residue, 4 lines | cand 20, states 12k | **37.7 s**, 5/6 solved |
| 7 locks, 12-cell residue, 4 lines | cand 64, states 200k | ~22 s (a failure) |
| 4 locks, 24-cell residue (the opener's stage 2) | cand 64, states 200k | ~2.6 s |

`max_states` does not bound wall time usefully at seven locks. **The 5/6 is the
important number**: a flat twelve-cell residue in the bottom two rows is
finished by a whole fresh bag most of the time, which is what makes the
bridge-then-bag structure worth building.

**The cost consequence.** A completion library for one residue is 5040 bag
orderings. Through the Rust solver at ~30 s that is **42 hours**. Through a
rigid cell assignment it is a branching-factor-two DFS at ~0.5 s — the same
walk `build_opener_routes.build_setup_route` already does — and it is **~45
minutes**. The recommended build below turns the first into the second.

## Prototype

`scratch/probe_chain2.py` measures the thing the whole design rests on: from a
real opener landing, is there a three-placement bridge whose twelve-cell
residue the next bag clears? It replays the committed opener to its post-PC
empty board, enumerates flat three-placement bridges (deduplicated by
`(mask, hold)` at every level — without that it is a 200³ walk that does not
finish), ranks them by bumpiness, and puts the flattest few to a seven-lock
solve against the *actual* bag 3.

RESULT_PLACEHOLDER

## Recommended next step, with cost

**Build the phase-5 chain library as bridge + one-bag completion.** In order:

1. **Pick the residue.** Enumerate flat twelve-cell masks in the bottom two rows
   that three placements can reach, and measure each one's *universal*
   completability — the fraction of the 5040 bag orderings a whole fresh bag
   finishes it. Screen on ~60 orderings each (≈30 min per mask at 30 s/solve;
   run 8–12 masks detached overnight), then full-sweep the winner. **Cost: one
   overnight.** The 5/6 above says a good mask exists; this finds the best one.

2. **Turn the completion into a cell assignment, not a solve.** For the chosen
   residue, enumerate the tilings of its 28-cell complement by exactly one of
   each tetromino, once, by exact cover — seconds, not hours. Each tiling is a
   `Pattern` in `patterns.py`'s existing sense. Then the per-ordering work is
   `build_setup_route`'s branching-factor-two DFS, and the 5040-ordering sweep
   drops from 42 hours to **~45 minutes**. This is the single highest-leverage
   engineering decision in the plan.
   *Watch the T-parity constraint:* a 4×10 region is checkerboard-balanced and
   only `T` is unbalanced, so the ten pieces must contain an even number of
   `T`s. One bag supplies exactly one, so the bridge must place a `T` — or the
   chain must keep the bag's `T` in hold. Enumeration will show this
   automatically; know it before you read the output as a bug.

3. **Bridge library.** Keyed at the phase-5 empty board on
   `(hold, tail of bag 2)` — 210 orderings, expanded to full five-deep preview
   keys the way `build_completion_routes` already expands 840 prefixes into
   5040 entries. Cheap.

4. **Measure with `probe_pc_funnel.py --routes`** on uniformly drawn seeds (not
   `range(N)` — the docstring's table is right and the trap is real), reading
   `pc_count >= 2`. Expect the chain rate to be
   `P(bridge reaches the residue) × P(the bag finishes it)`.

5. **Only then** consider the other phases. The bridge generalises unchanged —
   `(1 - p) mod 7` placements at any phase — so phases 4, 0, 3, 6, 2 are the
   same generator with a different bridge length, and each is another
   45-minute sweep plus its own residue choice. Seven phases closes the
   four-line cycle and gives an unbounded chain.

**Do not** build a phase-5 library without the bridge split. The key space is
308,700 and the rigid-pattern trick that made the opener cheap does not apply:
at a mid-bag phase the visible pieces are not a permutation of the seven
tetrominoes, so a one-piece-per-letter pattern almost never matches.

## Also worth knowing

- **The family graph's θ-closed-set emptiness above 0.5 is a coarse-node
  result and does not bind committed routes.** `graph_run2.json` has all 49
  `(hold, phase)` nodes surviving at θ=0.5 and none at θ=0.6, but the removal
  cascade is driven by three weak nodes — `(O,2)` 0.53, `(O,5)` 0.50, `(S,5)`
  0.50 — and by the fact that the *landing hold* is uncontrolled. A committed
  route keys on the fine node and chooses its own landing hold. Read the
  closed set as "no guaranteed loop under a live belief solver at coarse
  granularity", which is what the June handoff meant, not as a bound on this.
- The graph's per-node best coverage at phase-5 sources is 0.50–1.00 (mean
  ≈0.82) with `preview_pieces=16`, i.e. an oracle measure of *whether a second
  PC exists*. That is the ceiling for PC #2 and it is high.
- `scratch/` in this branch holds the probes: `probe_landing.py`,
  `probe_2line.py`, `probe_residue.py`, `time_solve.py`, `probe_chain2.py`,
  `read_graph.py`. None of them are wired into anything.
- The `pc_core` Rust binary is gitignored, so a fresh worktree has none. The
  one at `C:/Users/danie/ttr/ttr/agent/blitz/pc_core/target/release/` is built
  from byte-identical sources (`diff -r` clean) and can be copied rather than
  rebuilt.
