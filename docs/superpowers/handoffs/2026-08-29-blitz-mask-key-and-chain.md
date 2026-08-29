# Handoff: The Mask Key, and the Chain It Unblocks

> **For the next agent.** Branch `chain-library`, off `pco-tilings` at
> `b3ec8f5`. Worktree `C:/Users/danie/ttr/.worktrees/chain-lib`. Tests
> `py -3 -m unittest`, NOT pytest. Never push, never merge.
>
> Reads on from `2026-08-28-blitz-chain-library-findings.md`, which measured
> the chain and refuted the plan for building it. This is what was built once
> the runtime change that plan asked for was authorised.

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
| full suite | **426 tests, 1 failure + 1 error, both pre-existing** and identical to the baseline run |
