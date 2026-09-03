# Handoff: The Mask Key, and the Chain It Unblocks

> **For the next agent.** Branch `chain-library`, off `pco-tilings` at
> `b3ec8f5`. Worktree `C:/Users/danie/ttr/.worktrees/chain-lib`. Tests
> `py -3 -m unittest`, NOT pytest. Never push, never merge.
>
> Reads on from `2026-08-28-blitz-chain-library-findings.md`, which measured
> the chain and refuted the plan for building it. This is what was built once
> the runtime change that plan asked for was authorised.

## Chaining is closed — read this before reopening it

**Do not build a chain library. Do not sweep further landing phases.** The
negative result below is the deliverable and it should not have to be
rediscovered.

- **The PCO shape is a local optimum with a parity ceiling on chaining.** A
  setup route never clears a line, so its six placements are six real
  tetrominoes tiling the residue's 24 cells; only the `T` is
  checkerboard-unbalanced; the PCO residue is unbalanced by two, so the six
  need an **odd** number of `T`s and one bag supplies one. **The `T` is always
  placed and can never be withheld** — which is why the second PC starts with a
  `T` in hold on 3 of 240 landings, and the `T` is the piece it most wants.
- **The duality:** an unbalanced residue can withhold only non-`T` pieces; a
  balanced one can withhold **only** the `T`. The committed combination list
  (`I`/`O`/`Z` standard, `I`/`O`/`S` mirrored) is not a design decision — it is
  *exactly* the set of pieces the shape can spare.
- **The anchor lineage:** 0.32788 rigid PCO, 0.37124 once stage 1 searched the
  residue *shape*, 0.54296 with the `Z`/`S` combinations, 0.61995 with the `O`
  pair, **0.690618858654573 with the 4x6 block** — the first balanced residue,
  and so the first combination able to withhold a `T`.
- **The escape is real but narrow.** Balanced residues are abundant (295,360 of
  587,400 flat ones) but ones tileable by *one of each* of the six non-`T`
  pieces are rare — of the top six by freedom, only the 4x6 block. Its stage 2
  holding a `T` converts at 89.0%, the best on this branch. But a withheld `T`
  survives stage 2 only 30.9% of the time.
- **And the lever was never as long as it looked.** The `T` gap is 39.0%
  against 15.2% — 24 points — but it is *conditional*. Moving the marginal
  `T`-availability by eight points moves the second-PC rate by one to three.

**Reopened once, on the 4x6 block's `T` rate, and closed again on measurement:**
block landings chain at 0.661 against PCO landings' 0.690 over 140 landings
(z = -0.37, no difference). The block does carry a `T` far more often, but two
`T`s are worth no more than none and half its extra ones arrive on top of one
that was already there — see Part 7.

What shipped: a chain that completes on **1.67%** of bags, and the measurement
that says the two losses (70.8% → 23.3% from forcing one residue, 23.3% → 2.5%
from the connected-half split) are both ours rather than the engine's.

The one thing this opened that *is* worth having was an **opener** change, not
a chain one, and it landed: **`opener_pc_rate` 0.61995 → 0.69062**, see Part 6.

## Part 1 — the mask key

### What it is

`PcRoute.start_mask` is the board a route was built for, in
`rust_core._bottom_region_mask`'s layout so an offline residue mask and an
online one compare directly. `PcTransitionLibrary.routes_for_board` narrows on
it; `_commit_library_route` looks a board up rather than an observation, and
skips the all-clear replay for a candidate whose mask already matched.

Optional throughout. `None` means "any board", which is exactly how every route
behaved before the field existed, so a library that has not been backfilled
selects as it always did — pinned by a test rather than asserted.

### Why it was worth a runtime change

`start_observation` comes from `_route_observation`, which reads the queue and
never the grid. The two PCO mirrors therefore share **every field** of their
stage-2 key and differ only in cells. Until now the only thing choosing between
them was `require_all_clear`: replay each candidate to an empty board and
commit whichever gets there.

That works, and it is a **proxy**. It answers "does this route clear this
board", not "is this route for this board", and it costs a board replay per
candidate per lookup. It is also wrong in one direction that matters: a route
that is *not supposed* to empty the board on its own — an intermediate stage —
fails it while being exactly the right route.

Both of those are now fixed by the same field.

### Proved, not asserted

`MaskSeparatesTheMirrorsTest` stubs `recovery.route_reaches_empty` to `True`,
so the all-clear filter admits everything and cannot be doing the choosing.
Under that stub, committing against each hold-`I` residue on a bag both mirrors
complete picks the right mirror every time — and the right one in the sense
that matters, since it empties the board when checked outside the stub.

The positive control strips the masks from the same routes under the same stub:
the wrong mirror commits, and then fails to clear. The hazard reproduced on
demand rather than argued about.

`IntermediateStageRouteTest` is the other half. A mask-keyed partial route now
commits at stage 2; the same route without a mask is still refused as
`route_miss_unresolvable`; a mask that does not match is a coverage gap rather
than a commit.

### What it retires, and what it does not

Over 40 sampled residues the queue lookup returns **1.53 candidates on average
and the board lookup returns 1.00** — in a wider sample, 27 of 51 residues were
ambiguous by queue and unambiguous by board. That is the O(candidates) replay
saving, counted rather than claimed.

It is not all of the ambiguity. `_normalized_current_hold` sorts the pair, so a
route for `(current=I, hold=Z)` and one for `(current=Z, hold=I)` share a key —
and they share a *board* too, so **no board key could separate them**. That
ambiguity is about the queue, not the cells, and it is the cross-hold aliasing
already known on this branch.

The runtime settles it on the first target rather than on a replay: a swapped
candidate's targets carry `used_hold` flags for the other orientation, so
`targets[0]` cannot resolve and `_emit_route` drops it with the bail restored.
That is why skipping the all-clear replay for a mask-keyed route is safe — the
residual cost is one lock enumeration, not a whole board. Pinned as "exactly
one candidate resolves, and it is the one that clears".

### Backfilled, not regenerated

`backfill_route_masks.py` gives the 11,340 setup and 20,184 completion routes
their masks without running a solver. A route's targets are absolute landings,
so the cells they fill and the rows they clear are an arithmetic question about
the starting board, and the script replays that arithmetic in mask space: four
ten-bit rows, a clear removing a full row and pushing an empty one in at the
top — which is what the board does, because the rows above the region are empty
and stay that way.

A residue is accepted only when it is the **unique** candidate surviving the
route's own recorded `cleared` counts, so the assignment is a derivation with a
check inside it.

    residues derived from the setup library: 970545045379, 970603765511
    completion routes per residue:           10092 and 10092
    masks added:                             31,524
    no name, target or observation changed   (checked field by field)

Eighty setup and eighty completion routes were then put through the real
`route_reaches_empty`, and the eighty **wrong**-residue replays were all
refused — which is the half that matters, since "clears the assigned residue"
alone would not rule out "clears both".

### The rate did not move

`scratch/measure_opener_rate.py` recomputes `opener_pc_rate` from the committed
libraries through `PcTransitionLibrary`'s own index — stage-1 attribution by
which route is first under each empty-board key, stage-2 coverage by which
bag-2 keys each `(residue, withheld piece)` answers — rather than reading the
coverage file:

    stage 1: 4292/5040 keyed (0.8515873016)
      residue 970545045379 hold I: 1890 orderings, stage-2 4302/5040
      residue 970603765511 hold I:  302 orderings, stage-2 4302/5040
      residue 970545045379 hold Z:  898 orderings, stage-2 3462/5040
      residue 970603765511 hold S:  362 orderings, stage-2 3462/5040
      residue 970545045379 hold O:  768 orderings, stage-2 2328/5040
      residue 970603765511 hold O:   72 orderings, stage-2 2328/5040
    opener_pc_rate = 0.6199461451247166   exact 218717/352800
    coverage file  = 0.6199461451247166   identical: True

Every per-combination attribution matches the metadata exactly, and
`_commit_library_route` agrees with "first in file order" on a sample.

> **A float caveat worth carrying.** The same quantity summed over the 4292
> individual orderings comes out `0.61994614512475` — the same number and a
> different float, because addition is not associative. The bit-for-bit
> comparison has to sum per combination, in the coverage file's own order. The
> exact value is `218717/352800`, which is the order-independent statement.

### The other index change: `preview_depth`

`transition_key` keys on all five preview slots because that is what the board
shows. A route consuming fewer pieces is then keyed to one arbitrary completion
of the slots it never reads, and covering the rest costs a copy per completion
— **210 of them** for a three-placement route at bag phase 5. That factor is
not a property of the chain; it is a property of the index.

`PcRoute.preview_depth` indexes such a route under the prefix *instead of* the
exact key. Lookups return exact matches first, then prefix matches, then the
unkeyed, so a route that named the whole preview outranks one that named a
prefix — and a library with no prefix routes selects exactly as before, pinned
by asserting both committed libraries declare no depth at all.

The depth is a claim the generator must prove. For a three-lock stage it is
structural: three targets advance the queue three times, so the stage can only
read the current piece and two preview slots whatever it does with hold. The
generator spot-checks it anyway, against boards whose unread slots differ.

### Conditions

| condition | result |
|---|---|
| `opener_pc_rate` exactly `0.6199461451247166` | **yes**, recomputed from the libraries |
| default path inert | **fingerprinted**: `probe_default_regression.py` at HEAD vs the same run with `patterns.py` and `recovery.py` reverted to `b3ec8f5` is identical on all three baseline seeds, field for field — score, level, pieces, frames, PC count, streak, per-source lock histogram |
| value-ordering tests | pass (1904 contested orderings; reversed library still flips) |
| cross-hold aliasing check | passes |
| full suite | **471 tests, 1 failure + 1 error, both pre-existing** and identical to the baseline run |

## Part 2 — the chain

### The structure, and why it is this one

The opener lands on an empty board at **bag phase 5** with a piece in hold, on
every completion it makes. From there a four-line PC is ten placements and the
pieces are not all visible at once, so the chain is staged — the same way the
opener is, and for the same reason.

It rebuilds **the opener's own residue**. Nothing else was worth building:

- the four-lock completion for that residue is already solved for 85.4% of
  piece orderings withholding the `I`, and the committed routes for it clear at
  bag phase 4 exactly as they do at phase 1;
- so the chain's third stage is a **re-keying** of the opener's completion
  library, and no solver runs for it at all.

The residue is two disconnected parts — a staircase and a 4×3 rectangle, three
empty columns apart, so no tetromino can span them. That is what makes 3 + 3
the natural split: one stage fills one part. The parts are found by connected
component rather than hardcoded, and the tiling counts multiply out
(9 × 23 = 207), which is the arithmetic checking that the parts really are
independent.

    landing              phase 5, empty, hold H, current bag2[4]
      bridge    3 locks    {H, bag2[4:7]}      -> half the residue
    boundary 1           phase 1, current bag3[0], a full fresh bag in view
      setup     3 locks    {H', bag3[0:3]}     -> the whole residue
    boundary 2           phase 4, current bag3[3]
      completion 4 locks   {H'', bag3[3:7]}    -> empty

Every stage reads only pieces visible when it commits, and declares how much of
the preview it reads, so each library is keyed on ~1470 prefixes rather than on
308,700 five-deep previews.

### Three things checked before being relied on

**The completion is phase-independent.** A completion route's targets are
absolute landings, so what it needs is the residue, the held piece and the next
four pieces — not the bag phase, which only ever entered through the solver's
belief about unseen pieces, and at four locks from five seen ones there are
none. Sixteen sampled committed routes clear at phase 4 exactly as at phase 1,
and all 48 probes with the last two preview slots randomised still cleared.

**Repeats matter, and the opener's tiler cannot express them.** The opener's
six pieces are a bag minus one, so one of each, and `enumerate_tilings` returns
a `Pattern` — a dict keyed by piece — which silently collapses a letter used
twice. The chain's six come from the tail of one bag and the head of the next
with a hold buffer on each side, so a letter can repeat: the 4×3 rectangle is
three vertical `I`s, which the opener's tiler returns nothing for.

**The runtime hands off twice, unmutated.**

    landing hold=I tail=IJT mirrored half=963080225536 held=S
      10 decisions ['pc-route'] empty=True
      funnel: {'route_commit': 3, 'route_pieces': 10}

Stage 2 firing a *second* time, on a board the first stage-2 route left, is the
thing nothing could express before the mask key. The prior investigation could
only show it by mutating `require_all_clear` away; it now happens against the
shipped runtime.

### One fix worth naming

The setup stage chooses which of its four pieces to leave behind, and that
piece becomes the completion's hold. Requiring it to be one of the four letters
the opener withheld (`I`, `Z`, `S`, `O`) threw away every setup that could only
leave a `J`, `L` or `T` — but **a completion that never swaps is a completion
for any hold**, and 479 of the 3364 distinct ones qualify, so those setups had
partial cover all along. A preference over all seven, keyed letters first,
finds strictly more: 11 of 42 sampled keys against 5, with all 5 of the
keyed-hold solutions still found and still keyed.

That is the difference between "prefer an `I`" and "refuse a `J`", and it more
than doubled the setup stage.

### What it measures

The libraries, from one run (`--landing-phases 5`, 4h13m):

| library | routes | keys covered | size |
|---|---|---|---|
| bridge | 1568 | 720/1470 per shape (**49.0%**) | 0.7 MB |
| setup | 1568 | 784/2940 per shape (**26.7%**) | — |
| completion | 6238 | re-keyed, no solver | 4.4 MB |

Mirror symmetry is exact — identical counts and mirrored value tables per shape
— which is the internal check that the two sweeps agree.

**Measured chain rate, 300 uniformly drawn bags, live solver turned off so
every placement comes from a library:**

    >=1 PC: 201/300 = 0.6700          (the opener, matching 0.61995)
    >=2 PC:   5/300 = 0.0167
    chain rate given an opener PC:  0.0249

    commits: 38 no opener setup, 61 no opener completion,
             127 no bridge, 62 no chain setup, 7 no chain completion,
               5 full chain

**That is at the bottom of the 2–9%-of-games range projected in the previous
handoff, and it should be read as 1.7%, not as "about 2–9%".** The stage
conversions behind it, from the same run:

| step | conversion |
|---|---|
| landing → bridge | 74/201 = **37%** |
| bridge → chain setup | 12/74 = **16%** |
| setup → chain completion | 5/12 = **42%** |

The third agrees with an exact count over the libraries — 14484 of 37632
(setup, bag-3 tail) pairs, **38.5%** — which is hold-dependent to an extreme
degree: `I` 80.5%, `S`/`Z`/`O` ~43%, `J`/`L`/`T` ~10%.

### Where it goes, and what I would try next

The opener builds this residue from **one seven-piece bag** and converts 85%.
The chain builds the same residue from **two four-piece pools** and converts
0.37 × 0.16 ≈ 6%. That is the whole story: the split, not the residue's
difficulty, is what costs the rate.

**A thing I tried that did not work, so the next agent need not.** The bridge
library's value order was originally by setup count. Reordering it by measured
*conversion* — which is the correct objective, and which moved all 1568 bridges
— changed the rate from 6/300 to 5/300, i.e. not at all. The ordering is
principled and worth keeping, but **it is not where this rate is decided**; the
bridge and setup coverages are.

The lever that is left is the residue. The PCO residue's halves are a
nine-tiling staircase (every one of whose tilings contains a `T`, so the stage
filling it needs one) and a twenty-three-tiling rectangle. A residue chosen
*for the chain* — both halves rich, neither carrying a parity constraint —
should do markedly better on both the bridge and the setup. The cost is that
its completion stops being free: ~11,760 four-lock solves at ~2.6 s, call it
eight hours, against the zero this one paid. `screen_tilings.py` from the
previous branch already ranks 1008 candidate residues; the missing piece is
ranking them by *half* quality rather than by whole-complement tilings.

### And a third PC

The chain lands at **bag phase 1** — ten placements advance the phase by three
— so `--landing-phases 1` is a third PC, `4` a fourth, and the orbit
`5 → 1 → 4 → 0 → 3 → 6 → 2 → 5` closes after seven. The generator takes the
phase as a parameter for exactly this reason and each run is another four
hours. At a 1.7% chain rate that is not yet worth running; at a better residue
it would be.

## What is in this branch

**Play path** — three code changes, all additive and all optional-by-default:

| file | change |
|---|---|
| `patterns.py` | `PcRoute.start_mask`, `PcRoute.preview_depth`, `route_board_mask`, the prefix index, `routes_for_board` filtering |
| `recovery.py` | three lines: look up by board; skip the all-clear replay for a mask-keyed candidate |
| `opener_routes.py` | `load_chained_route_libraries` — opener and chain in the two slots the runtime has |

**Generators**

- `backfill_route_masks.py` — masks for the committed opener libraries, by
  arithmetic, no solver.
- `build_chain_routes.py` — the three chain stages. `--landing-phases` takes a
  list; `--bag-limit` / `--smoke` write to `.smoke.json` and never touch the
  committed paths.

**Data** — `pco_chain_bridge_routes.json` (0.7 MB),
`pco_chain_finish_routes.json` (4.4 MB), `pco_chain_coverage.json`.

**Tests** — `tests/test_blitz_chain_routes.py` (36) and eight new classes in
`tests/test_blitz_opener_routes.py`. Suite: **471 tests, 1 failure + 1 error,
both pre-existing** (the sonic-tuck score assertion, `textual` missing).

## Things that cost me time

- **`residue_board` returns a shared `Board`.** It ends at a `LegalLock` from
  `cached_legal_locks`, and that cache hands out the *same object* every call,
  so a test that writes into the result of a second call corrupts the first
  one's fixture. Clone before mutating.
- **A float comparison needs the right summation order.** `opener_pc_rate`
  summed over 4292 orderings is `0.61994614512475`; summed per combination in
  the coverage file's order it is `0.6199461451247166`. Same quantity, two
  floats. The exact value is `218717/352800`.
- **The harness truncates long heredocs** and turns `\n` inside a command into
  a real newline. Write long files in chunks, and build newlines with
  `bytes([10])` rather than an escape.
- **`PYTHONPATH` separator on Windows is `;`.** A `:` gives
  `ModuleNotFoundError: No module named 'ttr'` from `scratch/`.

## Part 3 — the published 4+6 framing, checked

The community tables describe the second PC as **four pieces left over from the
opener plus six from bag 3**, one decision point, with the target shape keyed on
*which* four are left. Checked against our own arithmetic and our own engine.

### The framings agree about the pieces

The opener places ten and lands with `pieces_dealt = 12`, so two of the twelve
are unplaced: the held piece and the current one. What remains of bag 2 is
`{landing hold} ∪ bag2[4:7]` — **four pieces, and exactly the set our bridge
stage already draws from.** The published framing and ours describe the same
pool.

One difference worth recording: their four are four *distinct* bag-2 pieces,
whereas our held piece can be the withheld bag-1 letter, so our leftover
multiset can repeat (`IIJO` occurs). On 212 of 219 landings the hold was a
bag-1 letter, not a bag-2 one.

### They disagree about the split, and that is where our rate went

Three structures, same engine, same opener, measured on real landings:

| structure | landings | second PC |
|---|---|---|
| any residue, full knowledge (ceiling) | 24 | **70.8%** |
| PCO residue forced, six-then-four, **any** intermediate | 120 | **23.3%** |
| what we shipped: PCO residue, 3+3+4 through a **connected half** | 300 bags | **2.5%** |

**48 of 54 successful builds straddled the two halves** — that is, 89% of the
builds that exist are ones our chain library cannot express. The residue is not
what costs the rate; the intermediate we forced on it is. The chain aims its
first three placements at one connected component, and the components are four
columns apart, so no tetromino spans them and no build that straddles is
reachable.

Ordering the two costs: forcing one residue instead of a per-leftover shape is
70.8% → 23.3%, and the connected-half split is 23.3% → 2.5%. **The split is the
larger factor and both are ours, not the engine's.**

> The ceiling is a **lower** bound twice over: five of its seven misses returned
> no plan at all at `candidate_limit=12, max_states=12000`, which is a budget,
> not a proof; and only the plans the solver returned were replayed. It is also
> 24 landings, so ±9 points. Read it as "our engine agrees with the published
> tables' order of magnitude", not as a rate.
>
> One trap it cost me first: a ten-lock plan needs eleven pieces and a six-deep
> preview shows eight, so the solver infers the last three from the bag
> structure — and infers an *order* that is not the one on the board. Its plans
> then fail to replay, which reads exactly like "no PC exists". Give it the
> queue that is actually there.

### The T lever is real, and we are working against it

Our own numbers, split on whether a `T` is among the four leftovers:

| | with a `T` | without |
|---|---|---|
| ceiling, any residue (24 landings) | **87.5%** | 62.5% |
| PCO residue forced (120 landings) | **39.0%** | 15.2% |

A 24–25 point gap in both, the same direction and roughly the magnitude the
published tables report (99.76–100% against 80–95%). **Confirmed in our data.**

And the opener is reducing the thing the chain most needs, in two ways:

1. **It almost never holds a `T`.** 3 of 240 landings; the committed completion
   library's own arithmetic says 744 of 20184 = **3.7%**, four times below
   uniform. The completion places four of its five available pieces and the
   leftover *is* the landing hold — and which piece that is was decided by
   taking the solver's **first plan**. The `T` is among those five whenever it
   sits in `bag2[0:4]`, which is 4/7 of the time.
2. **Its stage-2 selection is mildly biased against leaving a `T` in the
   tail**: `T ∈ bag2[4:7]` on 0.3625 of landings against 3/7 = 0.4286 for an
   unconditioned bag, two standard errors low — because the bag-2 orderings the
   completion converts are the ones that consume the `T` early.

Net: a `T` is available on **37.5%** of landings, down from 48.9% under the
four-combination library. The `O` pair made it worse.

**The cheapest lever on this whole problem is free.** Have
`build_completion_routes` prefer, among the plans that clear, one that leaves a
`T` in hold. Same coverage, same keys, same `opener_pc_rate` — only a different
piece in the buffer. Its ceiling is bounded by 4/7 (how often the `T` is even
available to the completion) and its floor is today's 3.7%.

Withholding a `T` in a new opener combination is the other half, and it is not
free: it is a stage-1 sweep plus a held-`T` completion sweep, and it *moves*
`opener_pc_rate`, so it needs authorisation before it is built.

### What I would do next, in order

1. **Free, and does not move the anchor:** make the completion generator prefer
   a plan that leaves a `T`. Measure the landing-hold distribution before and
   after; the chain rate follows from the table above.
2. **The restructure:** replace "aim at a connected half" with "aim at one of a
   small curated set of twelve-cell intermediates, chosen by measured
   coverage". `scratch/probe_mask_cover.py` is the set-cover measurement —
   correct but slow (~2 min a landing), and the two halves cover 6 of 54 builds,
   so the curated set has to be mostly straddling masks. Expected: 23.3% of
   landings, ≈14% of games, against today's 1.7%.
3. **Per-leftover shapes**, which is what the published tables actually do and
   what the remaining 70.8% → 23.3% gap is. This is the expensive one: a
   completion library per target shape.

## Part 4 — steps 1 and 2, and a piece that cannot be withheld

### Step 1: the completion now chooses its leftover, and it buys 3.7 points

`_completion_targets` prefers, among plans that already clear, one that leaves
a `T` in the buffer. Coverage cannot move — the preference only reorders
bridging plans and falls back to the first — which is pinned rather than
argued, since a preference that turned a solved prefix into an unsolved one
would move the anchor.

**My own ceiling for this was wrong and the correction is the useful part.** I
derived 4/7 = 57% from how often a `T` is *available* to the completion.
Measured over 272 solved prefixes:

| | rate |
|---|---|
| `T` among the five available | 67.6% |
| first plan leaves a `T` (what we shipped) | 1.8% |
| **some plan leaves a `T`** (what preferring buys) | **7.4%** |

4/7 bounded availability, not feasibility. The library's own arithmetic says
3.7% today, so the lever is 3.7 → 7.4 points of landing-hold-`T`, which moves
`T`-availability from 37.5% to about 41% and the second-PC rate by roughly half
a point in the restructured design. Real, free, and small.

**The committed library is not regenerated here, so the anchor is untested against a regenerated one.** `opener_pc_rate` still measures `0.6199461451247166` because the data on disk is untouched; whether the preference preserves it *through a sweep* is checked by the sweep, not by this. `PreferredLandingHoldTest` argues it cannot move — the preference only reorders plans that already bridge — but the next person to regenerate should verify the anchor rather than assume it.

**The committed library is not regenerated here.** Realising the 3.7 points
means re-sweeping stage 2 — 5040 solves plus 30,240 route validations, about
three and a half hours — for about +0.5 points. That is poor value on its own
and good value folded into the next regeneration something else forces. The
code change is in; the sweep is a separate decision.

### Step 2: the curated set does not compress — cost warning before building

Set cover over 40 real landings, requiring the whole chain:

    chainable with SOME intermediate   11/40 = 0.275
    reachable via a connected half      2/40 = 0.050   <- what we ship
    distinct masks that work               43
    best single mask covers                 3 of the 11
    masks to cover all 11                   9, every one straddling

After the first mask it is **one landing per mask**. A set of four buys about
55% of what is achievable; nine buys all of it *on this sample* and will buy
less on a fresh one, because 43 masks across 11 landings is almost no sharing.

Each mask costs roughly 54 minutes of setup sweeping across both shapes
(`|S| × 7 holds × 210 heads × 1.1 s × 2`), plus bridge attempts. So:

| curated set | build | delivers (landings) | of games |
|---|---|---|---|
| 4 masks | ~4.6 h | ~13% | ~8% |
| 9 masks | ~9.6 h | ~23% | ~14% |
| enough to generalise | 20–40 masks, **18–36 h** | — | — |

Against today's 1.7%. **I stopped here rather than start**, per the standing
instruction. The two alternatives I costed and rejected: keying the bridge on
the full five-deep preview is 308,700 keys at ~1 s of DFS each (86 h), and a
single six-lock stage-1 route is 308,700 keys at ~8.75 s (750 h).

### The `T`-withholding combination is impossible, not expensive

Asked to cost it; the answer is that it cannot be built on this shape.

A setup route never clears a line, so its six placements are six real
tetrominoes tiling the residue's 24 cells. The residue is checkerboard
**unbalanced by two**, and every tetromino covers two of each colour except the
`T`, which covers three and one — so the six must contain an **odd** number of
`T`s. One bag supplies one. **The `T` is always placed, and can never be the
withheld piece.**

    six-piece tilings withholding I 2, O 2, Z 2, and J 0, L 0, S 0, T 0
    stage 1 withholding T: 0/150 sampled orderings
    stage 1 withholding I: 56/150 = 0.373   (library says 0.375 — the control)

So the combination list was never a design choice: `I`, `O`, `Z` for the
standard shape and `I`, `O`, `S` for its mirror are *exactly* the pieces the
shape can spare. `WithholdablePiecesTest` pins that both ways.

And it is not that the `T` is a poor piece to hold — measured, it is the best:

    stage 2 withholding T: 175/200 = 0.875
    stage 2 withholding I: 177/200 = 0.885   (library 0.854 over all 840)

A `T` combination would convert about as well as the `I` and would put a `T` in
hold on every ordering it covered. It is unreachable for one reason: the shape.
**That makes step 3 — a residue chosen per leftover class — the only route to
the `T` lever, not merely the most expensive one.** A shape with even
checkerboard balance can spare its `T`.

## Part 5 — step 3, measured: balanced shapes exist, and the lever is still weak

Three questions were asked before any build. All three are answered and the
answer is **do not build**.

> **A correction first.** The question was posed about "twelve-cell residues".
> Parity binds *stage 1*, which places **six** pieces into a **24-cell**
> residue; the twelve-cell masks in the earlier screen are the chain's
> intermediate, a different object. Everything below is about the 24-cell
> opener residue.

### Q1 — how many residues can spare their `T`? Abundant.

Enumerated by **height profile**, not by unions of placements: a union walk
revisits every mask through every order that reaches it and reached 28 million
masks at four pieces of six, whereas a residue with no covered cells is exactly
a column-height profile summing to 24.

    flat 24-cell residues                    587,400
    checkerboard balanced                    295,360   (50.3%)
    and T-free tileable by SOME multiset     118,702
    PCO standard / mirrored                  imbalance -2 / +2, zero T-free tilings

But the generator needs **one of each** of the six non-`T` pieces, not any
`T`-free multiset, and that is far stricter: of the top six by multiset freedom
only the **4x6 solid block** admits a one-of-each tiling, and it admits exactly
**2** — the same count the PCO shape has for each piece it *can* spare.

A duality worth carrying: **an unbalanced residue can withhold only non-`T`
pieces; a balanced one can withhold only the `T`.** Withholding a non-`T` piece
leaves a six-set containing exactly one `T`, which is odd, which a balanced
region refuses. Confirmed empirically — stage 1 withholding `I` on the balanced
block is 0/250.

### Q2 — the ceiling on a balanced shape

Measured on the 4x6 block (mask `67711859775`):

| | 4x6 block | PCO |
|---|---|---|
| stage 2 with a `T` in hold | **89.0%** (178/200) | 87.5% |
| stage 2 with an `I` in hold | 47.0% | 85.4% |
| stage 1 withholding `T` | **22.4%** (56/250) | impossible |
| stage 1 withholding `I` | 0% (parity) | 37.5% |

Stage 2 on a balanced shape holding a `T` is the **best conversion measured on
this project** — better than the `I`'s 85.4%. The shape is not the problem.

**The problem is that a withheld `T` usually does not survive stage 2.** The
completion places four of `{T} ∪ bag2[0:4]`, and the `T` is left only if it
never swaps:

    first plan keeps the T:  9/55 = 0.164
    SOME plan keeps the T:  17/55 = 0.309   (SE +-6.2)

So a balanced-shape landing has a `T` available on `3/7 + (4/7 × 0.309)` =
**60.5%** of landings, against 37.5% today — not the 100% the framing suggests.

Feeding that through the measured second-PC table (39.0% with a `T`, 15.2%
without):

| balanced combinations commit on | `T` availability | second PC (of landings) |
|---|---|---|
| today | 37.5% | 24.1% |
| 22% of orderings | 42.7% | 25.4% (**+1.2**) |
| 35% | 45.6% | 26.0% (**+1.9**) |
| 50% | 49.0% | 26.9% (**+2.7**) |

**The 24-point conditional gap buys one to three points of marginal rate**,
because moving the *mix* by eight points is not the same as moving the
*condition*. That is the whole result.

### Q3 — what the opener would cost

Only the `T` is withholdable on a balanced shape, so such a shape yields **one
combination per mirror, not three**. Two ways to use it:

- **Replace PCO.** Two combinations at 22.4% stage-1 each, times 89% stage 2,
  is an opener around **34%** against today's **62%**. A much worse bot, for
  +2 points of chain. Rejected outright — exactly the failure you named.
- **Add alongside.** Value order is by stage-2 rate and 89.0% > 85.4%, so a
  balanced combination would sort **first** and commit wherever it can. On the
  orderings it covers, conversion rises from a mix of 85.4/68.7/46.2 to 89.0,
  so **`opener_pc_rate` would go up** — and it moves the anchor, which is the
  reason it needs a decision rather than a commit.

That second option is worth more as an **opener** change than as a chain
change: +1 to +3 points of second PC, against a plausible several points of
opener rate. The overlap with the existing combinations is unmeasured, so the
opener gain is a projection and not a number I will quote.

### Verdict

The PCO shape is a **local optimum with a parity ceiling on chaining**, and the
escape from that ceiling is real but narrow: balanced shapes are abundant,
one-of-each-tileable ones are rare, the best of them converts better than
anything we have, and the `T` it withholds survives to the landing under a
third of the time. Nothing here justifies a library.

What it does justify, if anything, is a **cheap opener experiment**: sweep the
4x6 block as a seventh and eighth combination, placed first in value order, and
see what `opener_pc_rate` does. That is a stage-1 and stage-2 sweep, three to
four hours, and its payoff is opener rate rather than chaining.

## Part 6 — the 4x6 block: the opener goes 0.61995 → 0.69062

The one thing the chaining work opened that was worth building, and it is an
**opener** change rather than a chain one.

    old anchor  0.6199461451247166   =  218717/352800
    new anchor  0.690618858654573    =  730951/1058400      +7.07 points

Recomputed from the libraries through `PcTransitionLibrary`'s own index, not
read from the coverage file, and identical to it.

### What was swept

| | stage 1 | stage 2 |
|---|---|---|
| `block` (4x6, withholds `T`) | 1160/5040 = **23.02%** | 744/840 = **88.57%** |
| the six PCO families | carried, byte-identical | carried, byte-identical |

Stage 1 combined **4292/5040 → 4508/5040** (85.16% → 89.44%). 88.57% is the
best stage-2 conversion measured on this project, which is why the block sorts
first.

Two predictions survived: a 200-prefix sample called stage 2 at 89.0% against
the full sweep's 88.57%, and a 250-ordering sample called stage 1 at 22.4%
against 23.02%.

### Condition 3, discharged by construction rather than by comparison

`--only` sweeps the named combinations and carries the rest straight out of the
committed libraries, so the six PCO families are **the same route objects**, not
equal ones: **0 dropped, 0 changed, 0 added** on both stages. It also cut the
job from eight hours to three, which mattered — this sweep was interrupted
seven times.

### Where the +7.07 points came from

Overlap does not mean no gain: the block sorts first, so it *displaces*
whatever served an ordering before, and a displaced `O` route at 46.19% becomes
88.57%.

| orderings | previously served by | contribution |
|---|---|---|
| 216 | **nothing** | **+3.80** |
| 446 | `standardZ` at 68.69% | +1.76 |
| 112 | `standardO` at 46.19% | +0.94 |
| 98 | `mirroredS` at 68.69% | +0.39 |
| 244 | `standard` at 85.36% | +0.16 |
| 44 | `mirrored` at 85.36% | +0.03 |
| **1160** | | **+7.07** |

New coverage is 54% of the gain and upgrades are 46%. The sum reproduces the
anchor movement exactly, which is the arithmetic checking itself.

**What this says about sweeping another balanced shape:** the upgrade half is
now largely spent — a second shape would face a field where 1160 orderings
already convert at 88.57% — so its value would rest on *new coverage*, of which
this one found 216. Worth measuring before assuming.

### The mirror was redundant, and that is a property of rectangles

`blockMirror` swept identically (1160/5040, 744/840) and was attributed **zero
orderings**: its covered set is *identical* to `block`'s, because a rectangle's
mirror is the same shape translated and the block's covered set turned out
closed under the piece swap. It could never win a stage-1 lookup, so its 1160
setup and 4464 completion routes were dead weight — dropped, 26.3 MB → 22.9 MB,
anchor unchanged.

The PCO mirrors are **not** like this (1646 and 258 attributed separately): a
staircase is not its own reflection. Do not generalise from one to the other.

So the combination list is now **seven, not eight** — `block` appears once. That
is a general point about shape choice rather than an accident: a residue with a
vertical mirror symmetry needs one family where an asymmetric one needs two, and
it shows in what a family costs per ordering it wins.

    block       1160 attributed for 1160 setup + 4464 completion routes
    mirroredO     72 attributed for 1160 setup + 3058 completion routes

`mirroredO` is the weakest thing in the library by that measure and `block` the
strongest.

### A note on the `O` pair, which was nearly declined

112 of the upgraded orderings came from `standardO` — meaning **no** hold-`I` or
chiral family covered them, and without the `O` pair they would have been in the
"nothing covered it" bucket at 0%. They are now worth 88.57% each, +0.94 points.

The `O` pair converts at 46.19% and was the weakest addition on this branch. Its
real contribution turns out to be **holding coverage open for a better route to
arrive later** — which is not an argument that could have been made when it was
added, and is a reason to be slower about pruning a low-converting family than
its own rate suggests.

### Value ordering and aliasing

    stage-2 rates in emission order: 0.8857, 0.8536, 0.8536, 0.6869, 0.6869, 0.4619, 0.4619
    descending: True
    contested orderings: 3692   (was 1904)
    stake:  112 x 42.38 pts,  88 x 22.50,  544 x 19.88,
            500 x 16.67,     288 x 3.21,  2160 x 0.00
    mean stake 7.26 points, max 42.38 (was 39.17)

Contested orderings nearly doubled and the worst-case stake rose from 39.17 to
**42.38** points, because the top and bottom of the order moved further apart.
The 2160 zero-stake orderings are contested between families on equal rates,
where the order cannot cost anything.

`ValueOrderedLibraryTest` and `WithholdablePiecesTest` both had to be
generalised, and **they failed correctly first**: they asserted "hold-`I` wins",
which was only ever a coincidence of hold-`I` being the best rate. The invariant
is "the best-converting family that covers this ordering commits", and the
`T` guard is now the dual — a `T` is withheld by exactly the balanced-residue
combinations and by no other. The aliasing guards pass unchanged.

### The `T` preference: survived where it was swept, still deferred elsewhere

    block family:  1362/4464 = 0.3051 of completions leave a T
    PCO families:   744/20184 = 0.0369 -- carried, so unchanged

The block's 30.51% matches the 30.9% measured in Part 5 before it was built.
It is far above the **7.4% ceiling** measured for the PCO residue because the
mechanism is different: the PCO shape must *place* its `T`, whereas the block
withholds one and stage 2 sometimes keeps it.

**The deferred regeneration is still deferred.** Carrying the six families is
what made this sweep affordable, and the cost of that is that their completions
never saw the preference. Its value there was measured at 3.7 → 7.4 points of
landing-hold-`T`, worth about +0.06 points of second-PC rate — still poor value
on its own, and still good value folded into whatever regeneration comes next.

## Part 7 — do block landings chain better? Measured: no.

Chaining was reopened on the block's `T` rate: it withholds a `T` and leaves one
in the buffer on 30.51% of landings against the PCO families' 3.69%, so a block
landing should carry a `T` far more often, and the conditional table says a `T`
is worth 24 points. **The premise about `T` availability holds. The conclusion
drawn from it does not.**

140 landings through the full-knowledge 4+6 ceiling probe — one ten-lock solve
from the landing with the real queue, shape chosen freely, which is the
published structure with a per-leftover target:

    block landings   37/56 = 0.661
    PCO landings     58/84 = 0.690
    difference       -0.030, SE 0.081, z -0.37          -- no difference
    blended, weighted by how often each family lands (block 29.5%): 0.682

An earlier read of 3/6 looked like a large effect and regressed to nothing as
the sample grew: -0.175 at n=59, -0.100 at n=98, -0.030 at n=140. Worth
recording as a caution, not just a result.

### Why the `T` advantage does not arrive

The second PC splits on **how many** `T`s the four leftovers carry, not on
whether they carry one:

| | 0 `T` | 1 `T` | 2 `T` |
|---|---|---|---|
| block | 10/20 = 0.500 | **24/29 = 0.828** | **3/7 = 0.429** |
| PCO | 33/52 = 0.635 | **25/32 = 0.781** | (never occurs) |

**Two `T`s are worth no more than none.** And a block landing is the only kind
that can carry two — the PCO residue must *place* its `T`, so a PCO landing
draws at most bag 2's.

So the advantage that matters is not "has a `T`" (block 0.62 against 0.38) but
"has **exactly** one":

    block  exactly one T on 0.52 of landings, converting 0.828
    PCO    exactly one T on 0.38 of landings, converting 0.781

Fifteen points of the useful case, not twenty-three of the raw case — and it is
cancelled by the other side of the ledger. **Block landings without a usable
`T` are worse than PCO's**: 0.481 against 0.635. The reason is in the buffer.

    what the landing holds
      block   T 0.30  Z 0.27  O 0.27  I 0.07  ...
      PCO     S 0.24  O 0.21  I 0.19  Z 0.11  ...

The PCO families withhold an `I`, `Z`, `S` or `O` and often still have it; the
block withholds a `T` and mostly spends it, so what it holds instead is a
leftover bag-2 piece — and it holds an `I` on 0.07 of landings against PCO's
0.19. It trades an `I` in hand for a `T`, and when the `T` is redundant that
trade is a loss.

### What this changes

**Nothing about whether to build a chain library.** The ceiling is ~0.68
whichever family lands, our shipped chain is 1.7%, and the whole of that gap is
still the per-leftover shape work — 70.8% → 23.3% — exactly where Part 3 left
it. The block neither helps nor hurts that case.

**Something about what a future combination should be selected for.** Not
"withholds a `T`", but "supplies a `T` *when the bag-2 tail does not*". Those
are different objectives and only the second is worth anything. A combination
that could choose its withheld piece against the tail — hold the `T` when bag 2
spends it early, hold the `I` otherwise — is the shape of the idea that would
actually move this, and it is not something the current one-piece-per-shape
structure can express.

## Part 8 — costing the per-leftover shape library

Everything cheaper is measured and exhausted. This is the cost of the thing
that closes the 1.7% → ~0.68 gap, and it is **not** started.

### The structure, and why the commitment point is not the problem

The 4+6 split has its second decision point in exactly the right place, which I
had not checked before:

    landing        dealt 12, phase 5   hold H, current bag2[4],
                                       preview bag2[5..6] + bag3[0..2]
      stage A  4 locks   the four leftovers -> a 16-cell residue
    boundary       dealt 16, phase 2   hold bag3[0], current bag3[1],
                                       preview bag3[2..6]      <- ALL of bag 3
      stage B  6 locks   six of bag 3 -> empty

At the boundary the hold plus current plus a five-deep preview is **all seven
pieces of bag 3**. So stage B commits with nothing hidden, and stage A only
ever places the four leftovers, which are visible at the landing. **A library
loses nothing to hidden information.** That is why the published tables can key
on the leftover multiset.

The one thing a library gives up is that stage A picks the *shape* knowing the
leftovers and `bag3[0..2]`, not the bag-3 order stage B will face — the same
trade the opener makes between its stages, where it costs 100% → 85.36%.

### Q1 — how much of the ceiling is capturable

    P(stage A reaches a curated shape)   ~0.95   (5 shapes, 18/19 landings)
    P(stage B converts on that shape)     0.567  (34/60, SE 0.064, one shape)
    capturable                           ~0.54 of landings
    ceiling                              ~0.68
    fraction of the ceiling              ~0.79

Both inputs are soft and in opposite directions: the 0.95 is **optimistic** (a
capped frontier, 19 landings) and the 0.567 is one arbitrary shape, so a
well-chosen one should do better. Read it as "most of the ceiling, not a
fraction of it" rather than as 79%.

Even at the low end that is **~0.54 × 0.69 = 37% of games** getting a second
perfect clear, against today's 1.7%.

### Q2 — how many shapes, and do they share

**They share.** Greedy cover over 19 landings, re-ranked each round:

    reachable 16-cell residues per landing: median 130, max 222
    best single shape reaches                7/19
    5 shapes reach                          18/19
    1 landing reached no supported residue at all

This is the **opposite** of the twelve-cell intermediate, where 43 masks served
11 landings almost one apiece. A handful of shapes is a library; a mask per
landing is an enumeration. This one is a library.

### Q3 — machine hours and artefact

Stage B cannot collapse by prefix: its six placements consume six of the seven
bag-3 pieces, so all seven are in the key. **5040 keys per shape.**

| budget | solve | 5 shapes | converts |
|---|---|---|---|
| cand 12, 12k states | mean **16.2 s**, max 29 s | **113 h** | **0.550** (22/40) |
| cand 32, 60k states | mean **41.6 s**, max 434 s | **291 h** | **0.567** (34/60) |

**The cheap budget is the one to use.** It converts the same to within noise
(0.550 against 0.567, on samples of 40 and 60) at 2.6x the speed, and its worst
case is 29 s where the generous budget's is 434 — which matters more than the
mean when a sweep has to survive being interrupted.

Stage A is cheap: 1470 keys at `preview_depth` 2, a four-lock no-clear DFS,
well under an hour.

    artefact   5 x 5040 x 6 targets  ~=  18 MB on top of today's 22 MB

**The hours are the whole problem**, and they are worse than they look on a
machine that suspends between sessions — this project's last sweep took three
CPU-hours across nine interruptions and several days of wall clock.

### Q4 — does it need a runtime change? No.

- Stage A commits at an empty board, so it goes in the **stage-1** slot, where
  `require_all_clear` does not apply — and it is not supposed to clear.
- Stage B commits at a residue and *does* clear to empty, so the **stage-2**
  slot takes it unchanged.
- Different shapes under one key are separated by `start_mask`, which already
  exists.
- Stage A's prefix key needs `preview_depth`, which already exists.

**The mask key paid for this in advance.** Nothing new is required.

### The recommendation

The honest summary is that this is **buildable, worth building, and expensive
in exactly one dimension**. It is not the "expensive" of the twelve-cell
enumeration, which would not have compressed at any price; it is 42–266 machine
hours of stage-B solving for something like a 36%-of-games second PC.

Before committing those hours I would want two cheap things measured first,
because both could move the estimate by a factor:

1. **Stage-B conversion on the best shape rather than the most-reachable one.**
   0.55 is one arbitrary shape. The opener's equivalent varies from 46.19% to
   88.57% across shapes, and picking well is what turned the block from
   marginal to the best family in the library.
2. ~~Conversion at the cheap solver budget.~~ **Measured: 0.550 against 0.567,
   at 16.2 s against 41.6.** The cheap budget is free — the bill is 113 h, not
   291.

## Part 9 — shape selection, measured before the sweep

The costing said this measurement should come first and might be worth as much
as the budget question. It is worth more.

| residue | six-piece tilings of the free region | stage-B conversion | solve |
|---|---|---|---|
| `136431291392` | 51 | **0.550** (22/40) | ~16 s |
| `1083372864256` | ≥200 (cap) | **0.775** (31/40) | ~10 s |
| `1083372929536` | ≥200 (cap) | **0.950** (38/40) | ~12 s |

The 0.567/0.550 the whole costing rested on was **one of the least free
residues in the set** — the greedy cover picked it for reachability and nothing
else. A shape screened on how freely its 24 free cells tile converts at
**0.950, above the opener's own stage 2 (0.8536)**, and solves no slower.

The tiling count separates the poor shape from the good ones but does not rank
within them (both ≥200 shapes gave 0.775 and 0.950), so it is a screen and not
a substitute for measuring.

> **A measurement hazard this turned up.** Solve times here are wall clock, and
> this machine suspends between sessions: shape B reported a mean of 131 s and a
> max of 4867 s, and excluding that single outlier the mean is **10.0 s**. An
> 81-minute "solve" is a suspend. Use a trimmed mean or CPU time; do not cost a
> sweep off a wall-clock mean taken on this machine.

### What it does to the projection

    P(stage A reaches a curated shape)   ~0.95   (5 shapes, 18/19 landings)
    P(stage B converts), well-chosen      0.775-0.950
    capturable                           ~0.74-0.90 of landings
    of games                             ~51%-62%

against the **37%** the sweep was authorised on, and against today's **1.7%**.
The ceiling measured earlier was ~0.68 of landings — the capturable figure now
exceeds it, which is not a contradiction but a warning: that ceiling was a
*lower* bound (5 of its 7 misses were budget-limited, n=24, ±9 points), so the
two should be re-reconciled rather than stacked.

    cost at ~12 s a solve: 5040 keys x 5 shapes = 84 machine hours

### One thing to redo before sweeping

**The cover was computed on reachability and the shapes should be chosen on
conversion.** Those are different axes — the most reachable shape converts
0.550 and a less reachable one converts 0.950 — so the five-shape set needs
re-picking as a joint optimisation: cover the landings using shapes weighted by
measured conversion, not by how many landings can reach them.

That is a cheap measurement (a conversion sample per candidate, ~10 minutes
each) and it decides which five shapes get 84 hours spent on them. Spending the
hours on a reachability-picked set would buy 0.55 where 0.95 was available.

## Part 10 — the conversion screen, and the projection that survives reconciliation

Thirteen candidate shapes, shortlisted by tiling freedom and then **measured**,
25 bag-3 orderings each at the cheap budget:

| residue | conversion | median solve | max | reach |
|---|---|---|---|---|
| `1083389575680` | **1.000** (25/25) | 5.1 s | 14.8 | 4/19 |
| `1083372929536` | 0.920 | 6.8 s | 12.4 | 6/19 |
| `1035024073216` | 0.880 | 10.0 s | 17.6 | 4/19 |
| `1083372864256` | 0.800 | 6.4 s | 14.8 | 5/19 |
| `1083389641216` | 0.800 | 8.1 s | 17.7 | 4/19 |
| `33318517763` | 0.800 | 6.8 s | 13.8 | 4/19 |
| `1083388837904` | 0.800 | 3.9 s | 11.3 | 3/19 |
| `1083389444608` | 0.760 | 7.1 s | 16.9 | 3/19 |
| `1066192568416` | 0.600 | 2.3 s | 9.2 | 4/19 |
| `1083372961792` | 0.480 | 9.3 s | 15.7 | 3/19 |
| `136431291392` | **0.440** | — | — | **7/19** |

**Conversion spans 0.440 to 1.000 across shapes the tiling screen rated
equally**, and the most *reachable* shape is the worst converter in the set.
Tiling count shortlists; only measurement ranks.

### The joint cover

Greedy on (landings newly covered) × (measured conversion):

    +1083372929536:  6 landings at 0.920
    +1083372864256:  5 landings at 0.800
    +1035024073216:  1 at 0.880
    +33318517763:    1 at 0.800
    +1083388837904:  1 at 0.800
    +136431291392:   1 at 0.440
    6 shapes cover 15/19 landings, mean conversion 0.773

### Reconciled

    conversion-weighted capture      0.655 of landings
    ceiling, same cheap budget       0.682 of landings (140 landings)
    fraction of the ceiling          0.96
    of games                         0.655 x 0.6906 = 45%

**The projection now sits just under the ceiling instead of above it**, which
is what the reconciliation was for. My earlier 0.74–0.90 was wrong: it
multiplied a 0.95 reach by a 0.95 conversion, when the joint cover actually
gives 0.79 reach at a 0.773 mean. **45% of games, not 51–62%** — and against
the 37% the sweep was authorised on.

    sweep cost at a 7 s median: 9.8 h per shape, 59 h for six

### The general finding, stated once

**On this problem, shape selection dominates solver budget.** The budget
question was worth halving the bill (0.550 against 0.567 at 2.6x the speed).
The shape question is worth 0.440 against 1.000 on the same budget. It is the
same lesson that turned the 4x6 block from a marginal combination into the best
family in the opener library, and it has now appeared twice.

> **And never cost a sweep off a wall-clock mean on this machine.** It suspends
> between sessions. One shape reported a 131 s mean and a 4867 s max; excluding
> that single outlier the mean is 10.0 s. An 81-minute solve is a suspend, it is
> invisible unless the max is inspected, and it is why an earlier pair of means
> (41.6 s and 16.2 s) differed far more than their conversions justified. Use
> the median, and print the max next to it.

## Part 11 — the 4+6 library, measured: 30% of games, short of 45%

Weighted by real landings rather than by the key space — the landing hold is
far from uniform, so how often a *real* landing builds a shape is not how many
of the 1470 keys do. 80 landings drawn the way the runtime produces them:

    stage A covers               38/80 = 0.475
    x measured stage-B rate              0.435 of landings
    second PC, of games                  0.300

**Against the 45% projected and the 37% the sweep was authorised on — short of
both. And 18x the 1.7% we ship.**

Conversion is not the constraint: the covered landings convert at
0.435/0.475 = **0.916**, because the shape ranking works — the 1.000 shape is
chosen 17 times of 38, and the four best account for 34 of them.

### Why it came in short, and it is my error not the design's

The 0.79 reach in Part 10 was measured on the **unconstrained** frontier, before
I found that stage A must end on a swap to leave `bag3[0]` in the buffer. A walk
allowed to spend `bag3[0]` reaches far more shapes than one that is not — and
one that spends it destroys the property the whole structure rests on, since
the boundary then no longer holds all seven pieces of bag 3.

So the honest reach is **0.475, not 0.79**, and the projection follows it down.
That is the fourth projection on this branch revised downward with a reason
attached; the correction arrived from the validator, not from re-reading the
argument.

### Where the remaining gap is

    stage A coverage    0.475   <- the binding constraint
    stage B conversion  0.916   <- effectively solved

The lever is **more shapes**, not better ones. Thirteen candidates were
screened and seven emitted; the coverage curve was never measured against the
*constrained* stage A, so the next thing worth doing is exactly what Part 10
did wrongly — a cover on the constrained walk, which is now cheap because
`probe_leftover_rate.py` measures coverage per landing directly.

| family | stage A covers |
|---|---|
| block | 12/22 |
| standard | 16/35 |
| others | 10/23 |

Block landings cover slightly better, which is consistent with their leftovers
carrying a `T` more often, but the sample per family is too small to separate.
