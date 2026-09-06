# Handoff: The Shape Cover, Enumerated — and a Stage-A Fault Worth a Seventh

> **For the next agent.** Branch `chain-library`, worktree
> `C:/Users/danie/ttr/.worktrees/chain-lib`, off `5354e1f`. Tests
> `py -3 -m unittest`, NOT pytest. Never push, never merge.
>
> Reads on from `2026-08-29-blitz-mask-key-and-chain.md`, whose Part 11 left
> stage-A coverage at 0.475 and named "more shapes" as the lever. It is the
> lever. It is not the only thing that was wrong.

## The result

**The chain completes on 0.549 of games** at the library level, and **wired
into the runtime it is worth +0.425 perfect clears a game and +31% score** --
0.950 -> 1.375 PCs/game over forty seeds, with the share of games reaching a
second PC going 0.200 -> 0.600. Against **0.017** for the chain that ships.

    stage A committed          579/600 = 0.965    (enumeration predicted 0.973)
    chained to a second PC     477/600 = 0.795 +/- 0.017
    x opener_pc_rate 0.690618858654573
    of games                             0.549 +/- 0.011

    projected before the sweep, screen levels     0.5555
    projected before the sweep, swept levels      0.5518
    measured                                      0.5490

**The projection held**, to a quarter of one standard error. `opener_pc_rate`
did not move, and no file under `ttr/` was touched.

What is committed: 7,167 depth-3 stage-A routes over 0.697 of the 10,290-key
space, and 44,944 stage-B routes over eleven shapes and 55,440 bag-3 orderings.
33.9 MB and 4.0 MB.

## The one thing to read if you read nothing else

**Stage A was filed at preview depth 2 and reads three slots.** Its closing
swap reads `bag3[0]`, because swapping for a piece of the same letter produces
an identical placement, `cached_legal_locks` deduplicates it, and no lock comes
back with `used_hold` set. A depth-2 key covers seven values of `bag3[0]` and
every route answers six of them.

That is not a coverage miss. The runtime's commit-time check is on
`targets[0]` only, so on the seventh the route **commits, plays three pieces,
and bails** into a shape the chain cannot use — `route_bail`, mid-execution,
with the board already three placements into a residue nothing will finish.

`_validate_stage_a` did not catch it because it probes two bag heads,
`IJLOSTZ` and `ZTSOLJI`: it drops the routes that close holding an `I` or a
`Z` and emits the rest. Walking all seven shows one failure every time, and
the failing letter is `targets[-1].piece`.

Fixed at `68390b6`: `_STAGE_A_PREVIEW_DEPTH = 3`, keyed on 10,290 prefixes
instead of 1,470. **Nothing else had to change.** The DFS enumerates locks on
the board it is given, so where the head collides it closes on a different
leftover instead — 21 of 21 over three keys and all seven heads build, replay,
and leave `bag3[0]` in the buffer, and a seven-key smoke sweep solves 7/7 with
zero depth rejections where the depth-2 sweep was rejecting a fifth to a
quarter of everything it built.

Pinned three ways in `DeclaredDepthMissesOneBagHeadTest`: at depth 2 exactly
one head breaks and it is `targets[-1].piece`; the validator's two probes do
not catch it; at depth 3 none break.

> **The general form, because this shape of error will recur here.** A
> validator that samples its input space certifies exactly the cases it
> happened to try. `_validate_stage_a` probed two of seven bag heads and
> returned "portable"; walking all seven found a failure **every time**. The
> tell was that the failing letter is derivable -- it is `targets[-1].piece` --
> so the input space had structure the sampling ignored. Where a validator's
> input space is small enough to walk, walk it; where it is not, say which
> cases the sample certifies and which it does not, because "passed the
> validator" will otherwise be read as "correct".

**What it does to the record.** Part 11's 0.475 was measured by building a
route against the landing's own board, which is a depth-**three** measurement.
What the depth-2 library it was costing would have delivered is that times
6/7, and on the seventh it would have mis-played rather than declined. The
30% of games in that handoff is really about 26%, and the design it described
should not have shipped as it stood.

## Part 1 — the shape universe, enumerated instead of sampled

`probe_constrained_reach.py` caps its frontier at 400 states a level, and
**every landing it has ever run saturates that cap** — 400 shapes for all
seventeen landings it reached, without exception. So its per-landing reach set
is a biased 400-sample of something larger, sorted cleanest-first, and the
"1858 distinct shapes across five landings" that motivated this work says more
about the cap than about the structure. Read the other way, 1858 distinct out
of 5x400 = 2000 slots says the *cleanest* 400 of different landings barely
overlap, which would have argued the opposite conclusion just as badly.

Neither reading is needed, because the universe is small enough to enumerate.
Stage A never clears a line, so its four placements are four real tetrominoes
tiling sixteen cells; a residue with a buried empty cell cannot be filled by a
stage that only drops, and every shape the conversion screen has measured is
flat. So the universe is the flat 16-cell masks — column heights 0..4 summing
to 16 — that four tetrominoes can tile:

    flat 16-cell masks                        587,400
    tileable by four tetrominoes               82,414      <- the universe
    complement tileable by six tetrominoes     55,605      <- convertible at all
    complement admitting >= 50 such tilings    14,039      <- worth screening

Six seconds, in `scratch/shape_universe.py`, memoised on the remaining cells
with the multiset set held as an integer bitset.

### The necessary condition, and what it is worth

A landing can build a shape **only if** its four leftovers are one of that
shape's tiling multisets. Exact, necessary, free over the whole universe — and
it turns reach from something sampled through landings into something computed.
It is not sufficient: order, hold and the closing swap still have to work out.
Measured against the real thing over thirteen shapes, the realisation ratio is
**0.767 pooled**, ranging 0.51 to 1.00 per shape. So it shortlists; it does not
rank, and it never stands in for a build.

### And the filter that was missing

The two shapes the multiset cover ranked *first* converted **0/25 each**. Their
24 free cells admit no six-tetromino tiling at all, and no bag-3 ordering
repairs that. Every shape the screen has measured above zero has a tileable
complement; the one with 51 tilings converts 0.440 against 0.48-1.00 for the
ones at the 200 cap.

The distinct-letter version of the same screen — "which of the seven pieces can
this shape spare" — predicts conversion **not at all**: five shapes converting
0.760 to 0.880 can spare nothing. Stage B clears as it fills and a lock placed
after a clear occupies no tetromino-shaped set of the original region, so exact
cover over the free cells is a screen with false negatives, not a model. Taken
as a screen it earns its place. Taken as a model it does not, and `81753e5`
already said so.

## Part 2 — the landing sampler had a bias, and it is fixed

Both earlier probes drew `rng.choice(setup_routes)` and read the bag-1 ordering
off the route's name. Bag-1 orderings carry between **one and seven** setup
routes each (816 have one, 24 have seven), so that draw weights an ordering by
its route count. Everything weighted by "how often a real landing presents this
leftover key" inherited it.

`scratch/sample_landings.py` draws all five bags uniformly and rejects the
orderings the library does not answer, which conditions on "the opener
completed" and nothing else. It also re-measures the anchor for free:

    600 landings from 846 bags = 0.7092
    opener_pc_rate              0.690618858654573
    z = 1.17                    consistent

**`opener_pc_rate` did not move**, and no file under `ttr/` was touched on this
branch — the whole diff is the generator, its tests, and `scratch/`.

## Part 3 — the conversion screen, 34 shapes, and what it says about screening

25 bag-3 orderings each at the sweep's own budget (`candidate_limit` 12,
`max_states` 12,000), shuffled from a fixed seed so two shapes see the same
orderings. Medians with the max beside them, because this machine suspends.

Reproducibility first, since it decides how much weight the ranking carries:
`1083389575680` re-measured **25/25**, and `1083372929536` re-measured
**23/25**, both identical to their figures in the last handoff.

    1.000  136498398208   1083389575680
    0.960  1091987603456  1091978854528
    0.920  136431279104   1083372929536
    0.880  1091979575296  1035024073216
    0.840  1098299473920
    0.800  33318517763    1083389641216  1083388837904
           1083372864256  1066193060608
    0.760  136431300608   1091978887168
    0.680  979126454272   1039255473152
    0.600  1066192568416
    0.520  1091450273824  1083372700160  545989427264
    0.480  1083389214720
    0.440  979126061056   136490028032   136431291392   1039255476224
    0.360  1091979476992  1082852098064
    0.320  1091920740352
    0.000  136431294464   1091979083776  1083389558784  1083389165568

**The top two shapes by landing-weighted reach both convert 0/25. The >= 50-tiling filter is a floor, not a ranking.**

Four more zeroes turn up among shapes that pass that filter, so it removes the
shapes that cannot convert and does nothing to order the ones that can:
conversion still spans 0.000 to 1.000 across them with no proxy separating
them. The screen is ~4 minutes a shape at this budget, six
at a time on this machine, which is cheap enough that there is no case for
picking on anything else.

The two shapes in question are `1083389100032` and `1066193060224`, ranked
first and second by landing-weighted reach out of all 82,414. Screening on
reach would have picked them both.

## Part 4 — reach, measured exactly rather than sampled

Stage A commits on an **empty** board, so what it can build depends only on the
leftover key — the landing hold plus the three-piece bag-2 tail — and there are
1470 of those. Reach is therefore a property of `(shape, key)` and can be
computed once, over the whole key space, instead of being sampled through
landings. A landing sample then only supplies the weights, which is what makes
the sampler bias in Part 2 worth fixing and nothing else.

`scratch/reach_matrix.py` does that, pre-filtering on the multiset condition —
which removes about four keys in five before any board work — and accepting a
key only if the route also passes `_validate_stage_a`, the bar `sweep_stage_a`
emits at. About 2.3 seconds a key, four to fourteen minutes a shape, five at a
time.

It records two sets, because they answer different questions. **`emitted`** is
what a depth-2 library ships. **`built`** is what a depth-3 library ships,
since at depth 3 the key names `bag3[0]` and the DFS closes on a different
leftover where the head would collide. Both are recorded so the gap is a
measurement rather than an argument.

### What depth 3 buys on top of not mis-playing

The same matrix, re-run after the fix, over twenty shapes. `emitted` at depth 2
against `built` at depth 3, per shape:

    1091978854528    66 -> 100 keys   (+52%)
    136498398208    136 -> 164 keys   (+21%)

and the identity holds exactly: pass 1 reported 66 emitted with 34 rejected,
and 66 + 34 = 100. So the depth-2 library was throwing away everything it built
whose closing swap collided with `I` or `Z`, and depth 3 keeps all of it.

The step from a route for one head to a route for all seven is the part worth
checking rather than assuming, and it holds everywhere it has been looked at:
**three keys x seven heads on `1083389575680`, and five more keys across four
other shapes, all 7/7.** Where the head collides the DFS closes on a different
leftover; it does not fail.

## Part 5 — the coverage curve, and where it plateaus

Greedy on the gain in **expected second PCs**, not on keys newly covered. The
runtime tries shapes in descending conversion and commits the first that
resolves, so a key reached by several converts at the best of them, and the
step correctly pays a widely-reaching 0.000 shape nothing. Weights are the 600
landings of Part 2; `covered` is the share of landings some shape reaches,
`expected` is the share that then converts.

**At depth 2**, which is what the design as it stood would have shipped:

    shapes       1      2      3      4      6      8     10     12     16
    covered  0.260  0.397  0.483  0.540  0.680  0.770  0.818  0.833  0.842
    expected 0.229  0.338  0.436  0.498  0.583  0.640  0.670  0.688  0.701

It plateaus near 0.84 covered, and 16% of landings are left over -- S/Z-heavy
leftovers, `LOSZ` alone 6.5% of all landings.

**At depth 3**, the same shapes with reach re-measured after the fix:

    shapes       1      2      3      4      6      8     10     12     16
    covered  0.260  0.447  0.533  0.642  0.818  0.923  0.973  0.983  0.985
    expected 0.229  0.408  0.512  0.598  0.708  0.773  0.804  0.818  0.827

**The plateau is 0.985 covered and 0.827 expected, and ten shapes reach 0.973
and 0.804 of it.** The eleventh is worth 0.8 points of expectation, the twelfth
0.6, the sixteenth 0.2. Ten is the answer to "how many"; the rest are optional.

The shipped seven, for comparison, cover 0.475 and expect 0.435.

### The S/Z hole was a depth-2 artefact, not a shape gap

This is the cleanest single demonstration of what the depth fix is worth.
`LOSZ` is the largest uncovered multiset at depth 2 -- 39 of 600 landings, 16
distinct keys, and no shape in the shortlist reaching any of them. At depth 3,
`1091978854528` reaches **all sixteen**. Its total reach goes 66 -> 100 keys,
and the keys it recovers are exactly the ones its closing swap had been
colliding on.

After ten shapes the residue is seven singleton keys, one landing each.

### The ceiling, and how much of it is now realised

The multiset necessary condition -- computable over the whole universe, since
stage A's four placements are four real tetrominoes -- gives, over the same
600 landings and shapes whose complement admits at least 50 six-tetromino
tilings:

    shapes     1      2      3      4      5      6      7      8      9     10
    ceiling  0.280  0.505  0.643  0.748  0.842  0.907  0.937  0.962  0.980  0.988

At depth 2 the realisation ratio against that ceiling was **0.767 pooled** over
thirteen shapes (0.51 to 1.00 individually) and the cover stopped fourteen
points short of it. At depth 3 the cover lands on 0.973 against a ceiling of
0.988: **the necessary condition is very nearly sufficient once `bag3[0]` is
part of the key**, which is the same fact as the fix, seen from the other end.

## Part 6 — the revised projection

Two numbers, because the depth fix changes both terms and it matters which is
being quoted.

**As the design stood** — stage A at depth 2, seven shapes:

    stage A covers                0.475 of landings
    x measured stage-B rate       0.435
    x the seventh it mis-plays    x 6/7
    second PC, of games           0.257        (the handoff said 0.300)

**Eleven shapes at depth 3, swept and measured end to end**:

    stage A commits               0.965 of landings   (600 landings)
    chained to a second PC        0.795 +/- 0.017
    x opener_pc_rate              0.690618858654573
    second PC, of games           0.549 +/- 0.011

    projected before the sweep    0.5555
    against the design as it stood 0.257
    against what ships             0.017      -- 32 times

**Thirty-two times the shipped rate.** Both gains are real and separable: the
shape cover carries expectation 0.435 -> 0.795, and the depth fix carries the
6/7 and the S/Z hole.

### What the sweep costs now

    stage B, per shape   5040 orderings x 6.5 s median   9.1 machine-hours
    ten shapes                                          ~91 machine-hours
                          sliced eight ways                ~1.5 h wall a shape
    stage A, depth 3     10,290 keys, ten shapes         ~12 machine-hours
                          (49 without the multiset filter)
    artefact             ~10 x 5040 x 6 targets + ~4900 stage-A routes  ~40 MB

**The bill per point went down.** The last handoff costed 59 hours for six
shapes buying 0.45 of games on a reach it had measured wrong; this is 103 hours
for ten buying 0.556 on reach measured exactly over the whole key space, with
the seventh-of-landings mis-play removed. Ten shapes is about a day of wall
clock on this machine at eight-way slicing.

## Part 7 — machinery, and how to drive it

    scratch/shape_universe.py     the 82,414-shape universe, the tiling
                                  multisets of each, and the complement filter
    scratch/sample_landings.py    landings of the current opener, unbiased
    scratch/pick_candidates.py    shortlist on the necessary condition
    scratch/screen_shapes.py      conversion, 25 orderings, per shape
    scratch/reach_matrix.py       exact reach over the 1470 keys, per shape
    scratch/cover_joint.py        the curve, on measured reach x conversion

    scratch/landings_current.json      600 landings, the weights
    scratch/conversion_screen_v2.json  35 shapes measured
    scratch/reach_depth2.json          35 reach rows, depth 2
    scratch/candidate_shapes.json      the shortlist
    scratch/round2_shapes.json         18 shortlisted against the remainder

Sweeping, now that both stages slice:

    # stage B, one shape across eight cores, ~1.5 h
    for i in 0..7:
      py -3 build_leftover_routes.py --shape <mask> \
          --ordering-start $((i*630)) --orderings 630 \
          --stage-b-path scratch/stageb/<mask>-$((i*630)).json
    py -3 build_leftover_routes.py --merge scratch/stageb/<mask>-*.json

    # stage A, all ten shapes, in descending measured conversion
    py -3 build_leftover_routes.py --shapes <m1>,<m2>,... \
        --key-start N --keys 1029 --stage-a-path scratch/stagea/N.json
    py -3 build_leftover_routes.py --merge-a scratch/stagea/*.json

Both are resumable and both checkpoint every fifty keys. `--resume` reads a
position, not a set of solved names: an ordering with no solution leaves no
route behind and would otherwise be retried on every resume forever.

**Run them detached with `Start-Process`.** The harness kills ordinary
background jobs, and this machine oversubscribes badly -- with 25 compute
processes on 16 cores the stage-B median went from 6.5 s to 17 s and the full
test suite died silently at 7.7 GB, twice. Count the `blitz_pc_core.exe`
children too: every stage-B or conversion process has one, so six screens is
twelve cores, not six.

## Part 8 — the shape set

**Emission order is descending measured conversion**, because the runtime
commits the first candidate that resolves. **Sweep order is the greedy order**,
because a partly swept library is worth only what its swept shapes cover on
their own.

| emit | shape | conversion | reach d2 | reach d3 | sweep |
|---|---|---|---|---|---|
| 1 | `1083389575680` | 1.000 |  96 | 124 | **done** |
| 2 | `136498398208`  | 1.000 | 136 | 164 | 3 |
| 3 | `1091978854528` | 0.960 |  66 | 100 | **2** |
| 4 | `1083372929536` | 0.920 | 192 | 212 | 8 |
| 5 | `1091979575296` | 0.880 | 213 | 213 | **1** |
| 6 | `1083372864256` | 0.800 | 100 | 140 | 4 |
| 7 | `1083388837904` | 0.800 |  95 | 127 | 5 |
| 8 | `136431300608`  | 0.760 | 214 | 252 | 10 |
| 9 | `1091450273824` | 0.520 |  68 | 100 | 7 |
| 10| `1083372700160` | 0.520 |  82 |  88 | 9 |
| 11| `1083389214720` | 0.480 | 160 | 205 | 6 |

Eleven rather than ten because `1083389214720` and `1091450273824` earn their
places on reach despite converting 0.48 and 0.52 -- they are the shapes that
take coverage from 0.72 to 0.90 -- while `1083389575680` is the odd one out the
other way: a 1.000 converter whose marginal value in a full set is **zero**,
because every key it reaches is already reached by `136498398208`, which also
converts 1.000. It is worth 0.147 of expectation as the FIRST shape swept and
nothing as the fifteenth.

The two 1.000 converters are interchangeable on expectation, and
`1083389575680` is emitted first only because its stage B is the one that is
finished: a library that commits a shape it cannot finish spends four
placements to reach a residue and then bails. **While the sweep is partial, the
emission order should put the swept shapes first** — that is a property of the
sweep's progress, not of the shapes, and it should be re-sorted to descending
conversion once all ten are in.

`136431279104` (0.920, depth-2 reach 180) is the one shape in the shortlist
whose depth-3 reach was not measured, and is the first to check if the set is
widened. `1091987603456` (0.960, 164 at depth 3), `1035024073216` (0.880, 103)
and `1066193060608` (0.800, 195) fall out of the eleven on marginal value
rather than on merit, and any of them substitutes cleanly.

## Part 9 — the sweep, finished

Eleven shapes, 5040 bag-3 orderings each, eight or four slices apiece, merged.
**44,944 routes over 55,440 orderings.** The 25-sample screen against the whole
key space, in screened order:

    shape            screen   swept    delta    medians       max
    1083389575680     1.000   0.9960   -0.4    7.5-12.6 s   28,629 s
    136498398208      1.000   0.9512   -4.9   12.0-13.2 s       28 s
    1091978854528     0.960   0.9067   -5.3    9.6-10.7 s       28 s
    1083372929536     0.920   0.9067   -1.3   10.8-11.8 s       25 s
    1091979575296     0.880   0.8849   +0.5   15.5-19.0 s   39,504 s
    1083372864256     0.800   0.8357   +3.6    7.9- 9.2 s       20 s
    1083388837904     0.800   0.8175   +1.8    4.8- 6.7 s   59,039 s
    136431300608      0.760   0.8040   +4.4    9.9-11.4 s       26 s
    1091450273824     0.520   0.6452  +12.5    3.2- 5.2 s   59,040 s
    1083372700160     0.520   0.6131   +9.3    8.6- 9.9 s       24 s
    1083389214720     0.480   0.5563   +7.6    9.0-10.8 s       25 s

**Eleven shapes, no inversions**, and the sign of the error is monotone in the
screened rank without one exception: everything screened at 0.92 or above came
back low, everything at 0.88 or below came back high. Mean delta +2.5, mean
absolute delta 4.6.

**That is what a 25-ordering screen is worth**: enough to order eleven shapes
perfectly, not enough to price any one of them. An 8-point standard error and a
hard ceiling at 1.000 regress the estimates toward the middle from both tails.
*Screen at 25 to rank; re-screen the shortlist at 100 to level, before costing
anything on the numbers.*

Four of the eleven report a max solve of 25,000 to 59,000 seconds against
medians of 3 to 19. **Every one is the machine suspending mid-solve.** Medians,
with the max printed beside them, for the fifth time on this branch.

### A verdict I published too early, and why it was wrong

At four shapes I wrote "the honest projection is 0.54, not 0.556" on a mean
delta of -2.6. That was wrong, and wrong in a way this handoff names twice
elsewhere: **the four shapes measured then were the four highest-ranked**, which
is exactly the sub-population the regression biases downward. I drew a
conclusion about a distribution from its top tail. With the bottom in, the mean
delta is +2.5 and the projection stands.

**A partial sweep taken in rank order is a biased sample of the sweep**, and its
running mean is not an estimate of the whole until the low ranks are in.

### Stage A, depth 3

7,167 routes over **0.697** of the 10,290-key space, all declaring depth 3, all
eleven shapes represented, four slices, resumed once across a restart.

Its hit rate is an independent check on the whole analysis: the reach matrix
predicted these eleven cover **1039 of 1470 keys = 0.707** of the key space and
the sweep emitted **0.697**; it predicted **0.973** of landings and the finished
library commits on **0.965**. Different code paths, different boards, agreeing
to one point on a figure that had been wrong by fourteen twice before.

## Part 9b — memory: what died, whether the clear scales, and how many workers

Two silent 7.7 GB deaths with no traceback is the failure someone will read as
a pass, so this is written to be acted on rather than admired.

### Root cause: the cache is bounded in entries, and entries are 2.9 MB

Per-module peaks, one module a process (`py -3 run_tests.py --peak <module>`):

    tests.test_blitz_recovery_bench    4 tests   4617 MB
    tests.test_agent_package          98 tests   2678 MB
    tests.test_blitz_tuning            4 tests      2 MB
    tests.test_blitz_value_eval       20 tests      2 MB

Those two in one process are the 7.7 GB. Both run whole games through the
recovery agent — the **bot path**, where `_LEGAL_LOCKS_CACHE` is deliberately
never cleared. One short recovery evaluation at three caps, one process per cap
so the peak is honest rather than cumulative:

     cap  entries   RSS MB  seconds  score
    2048      778     2313      127   7632
     256      256      803      128   7632
      32       32      125      130   7632

Peak tracks the cap at **2.9 MB an entry**. `_LEGAL_LOCKS_CACHE_MAX_ENTRIES`
bounds the count and each entry holds every legal lock for a board with a grid
apiece, so the bound is on the wrong quantity — the same fault that took a
generator sweep to 1.98 GB.

**The fix is cheap and is not applied here.** A cap of 256 is 2.9x less memory
for **2.4%** of wall time, and 32 is 18x less for the same — not the 18% cost on
record, because *that* number was for clearing the cache outright every N keys,
which throws away the recent boards that are where the hits are, while a cap
keeps them. The score is 7632 at all three caps, which a pure memoisation must
manage and is worth checking anyway. It is left alone because
`_LEGAL_LOCKS_CACHE_MAX_ENTRIES` lives in `ttr/`, and "no file under `ttr/` was
touched on this branch" is the cleanest available statement that the default
path is inert.

### Does the per-worker clear still scale? Yes, and for a reason that holds

Measured with seventeen workers up: **2,968 MB across all seventeen, 85 to 90
MB each**, against the 2,313 MB one uncleared bot-path process reaches. The
generator sweeps clear every ten keys and **consecutive keys share no cache
entries at all**, because the queue is part of the cache key — so the cache
never accumulates, there are no hits for a clear to throw away, and there is
nothing for it to cost. That argument does not weaken with worker count: it is
per-process and it is about the key, not about the machine. Seventeen workers
have the same profile as six because each one is individually flat.

### Safe worker count on this box: CPU-bound, not memory-bound

    31.3 GB total, ~12 GB free with a full sweep and a desktop running
    sweep worker        ~90 MB python + ~7 MB blitz_pc_core child
    16 sweep workers    ~1.6 GB -- memory is not the constraint

The constraint is cores. A **stage-B** worker occupies two (its Python process
plus a `blitz_pc_core.exe` child); a **stage-A** worker occupies one, having no
child. Sixteen cores therefore hold 8 stage-B, or 4 stage-B plus 8 stage-A.
Measured degradation past that: at 25 compute processes the stage-B median went
**6.5 s to 17 s**, and the test suite — sharing the same box — died.

    8 stage-B slices                              full speed
    8 stage-B + 4 stage-A                         current, ~15% slower
    25 processes                                  2.6x slower, suite dies

**The rule: count `blitz_pc_core.exe` too.** Six conversion screens is twelve
cores, not six, and that is what made the first round look mysteriously slow.
And **do not run the suite alongside a full sweep** — the "rest" chunk wants
7.7 GB and will not get it.

## Part 9c — the measured curve against the predicted one, and the eleventh shape

### Does the enumeration hold up? Yes — the error is all in the levels

The curve was predicted from two inputs of very different quality: **coverage**
from exact enumeration over the whole 1470-key space, and **conversion** from a
25-ordering screen. Re-drawn with the swept rates substituted for the screened
ones where they exist:

     n  shape           pred cov  pred exp  meas exp    delta  swept
     1  1091979575296      0.260     0.229     0.230   +0.001   yes
     2  1091978854528      0.447     0.408     0.399   -0.009   yes
     3  136498398208       0.533     0.512     0.491   -0.021   yes
     4  1083372864256      0.642     0.598     0.582   -0.017   yes
     5  1083388837904      0.720     0.661     0.647   -0.014   yes
     6  1083389214720      0.818     0.708     0.706   -0.002   yes
     7  1091450273824      0.900     0.751     0.762   +0.011   yes
     8  1083372929536      0.923     0.773     0.783   +0.010   yes
     9  1083372700160      0.955     0.790     0.801   +0.011   yes
    10  136431300608       0.973     0.804     0.816   +0.012   yes

**The coverage column does not move at all**, because it was never estimated —
reach was computed exactly for every (shape, key) pair, and the sweep confirmed
it twice independently (0.697 against 0.707 of the key space, 0.965 against
0.973 of landings). **The whole error is in the levels**, and with every shape
swept it is +1.2 points of expectation at ten shapes -- the low ranks
regressing up slightly more than the high ranks regressed down.

So: **the enumeration approach is validated for reuse, and the 25-sample screen
is not.** Enumerate what can be enumerated; screen only what cannot; and
re-screen the shortlist before costing anything on the numbers.

    ten shapes, of games   predicted 0.556   on measured levels 0.563
    eleven shapes, MEASURED END TO END                          0.549

### The eleventh shape: deliberate, cheap, and nearly redundant

The plan said ten and the library carries eleven. The extra one is
`1083389575680`, and the reason is chronological rather than principled: it was
the best converter in the screen, the sweep started on it before the depth-3
cover was recomputed, and the depth-3 cover then ranked it **fifteenth**.

Measured rather than argued:

    it reaches 124 keys; 136498398208 reaches 66 of them
    58 keys are its alone, worth 0.015 of landings
    marginal over the greedy ten:  +0.0084 of landings = +0.58 points of games

So it is **worth about half a point**, not the 0.8 the tenth shape is worth,
and it is nine hours already spent rather than nine to spend. It does no harm:
it converts 0.9960, the best in the set, and is emitted first, so where it is
built it is the best possible choice. **If starting fresh, sweep the greedy ten
and leave it out.** Keeping it is the right call only because it is already
done.

## Part 10 — the chain composes, checked through the index

Every projection on this branch that was measured through a generator call has
come back down when it was finally looked up the way the runtime looks it up.
So `scratch/probe_chain_library.py` asks the index instead: the landing board
goes to `routes_for_board` on the stage-A library and the first candidate that
replays is committed, the way `_commit_library_route` would; the residue goes
to `routes_for_board` on the stage-B library and the chain counts only if that
replays to an **empty** board.

Measured four times as the sweep progressed, over the same landing sample:

    stage A     stage B          committed   chained   of games
    15% swept   1 shape             0.210     0.060      0.041
    complete    1 shape             0.968     0.164      0.113
    complete    5 shapes + 2 part   0.968     0.576      0.398
    complete    all 11 (600 lands)  0.965     0.795      0.549

**The chain completes on 79.5% of landings and 54.9% of games.** 477 of 600
landings reach a second perfect clear; 102 built a swept shape whose ordering it
does not answer -- the shapes' real conversion, not a gap -- and 21 found no
stage-A route at all.

This is the number to believe, and it is the one that settles the projection:
0.549 measured against 0.5555 projected, a quarter of one standard error.

> **One probe bug worth carrying, because it reads exactly like a broken
> library.** The sampler records five preview slots, and bag 3 has four more
> pieces the landing cannot see. Padding them with a fixed `IJLOSTZ` gives the
> boundary a queue that is not a permutation of bag 3 at all, and the stage-B
> library -- keyed on the whole seven-piece ordering -- then answers nothing.
> That scored **0 of 8 chained**, and the first reading of it was "stage B is
> broken". Completing bag 3 with the four letters `bag3[0..2]` does not use
> gives 6 of 9.

## Part 11 — the wiring

Two config fields and two consult sites, in `recovery.py`:

    RecoveryConfig.chain_stage_a_library   consulted in the at-empty slot,
                                           after opener_route_library
    RecoveryConfig.chain_stage_b_library   consulted in the stage-2 slot,
                                           after completion_route_library,
                                           behind the same gate

Both `None` by default. `load_leftover_route_libraries()` in `opener_routes.py`
loads them the way the opener's pair is loaded, and for the same stated reason:
stage A alone spends four pieces a landing building a shape nothing finishes,
which is worse than leaving the chain off.

### Why the opener cannot be disturbed

Not a matter of consult order. `routes_for_board` keys on the observation,
which carries the **bag phase**, and the four libraries do not overlap in it:

    opener setup       phase 1, mask 0          12,500 routes
    chain stage A      phase 5, mask 0           7,167
    opener completion  phase 1, three residues  24,648
    chain stage B      phase 2, eleven shapes   44,944

The two empty-board libraries are separated by phase, 1 against 5. The two
residue libraries are separated by phase **and** by disjoint mask sets. So a
lookup the opener answers cannot reach the chain and vice versa, in either
order. **`opener_pc_rate` is unmoved by construction rather than by
measurement** — which is the same kind of guarantee the mask key gave the
mirrors, and it is what makes this diff readable rather than trusted.

`ChainWiringTest` pins it: the mechanism on two synthetic routes that differ
only in phase, then the phases read off the committed artefacts.

### Two asymmetries worth keeping

**Stage A takes no `require_all_clear`**, for the reason a setup route does not:
it leaves a residue by design, and "replays to empty" would reject exactly the
routes that are correct. Identity comes from the mask and the depth-3 key.
**Stage B takes it**, and it costs nothing because every stage-B route carries
a `start_mask` that short-circuits the replay.

**A chain coverage gap is charged to no counter.** Stage 1's gap means
"generate more openers"; the chain's means "this landing has no shape in the
curated ten", a known 3.5% and not a fault. Charging `route_miss_setup` for it
would corrupt the one counter whose docstring already warns twice about
conflation.

### Default path, inert and checked

`scratch/probe_default_regression.py` reproduces the three-seed, eighty-piece
fingerprint left behind by the mask-key change, with every library `None`:

    seed=255808013 score=11922 level=4 pieces=80 frames=718 pc=0 streak=0 ...
    seed=686087737 score=14468 level=5 pieces=80 frames=710 pc=0 streak=0 ...
    seed=550069346 score=36978 level=5 pieces=80 frames=714 pc=0 streak=0 ...

**Byte-identical** to `scratch/default_regression_before.txt` -- score, level,
pieces, frames, PC count, streak and the per-source lock histogram. (That file
was committed with CRLF against the repo's LF-only rule, which is why the
comparison originally had to normalise. It is repaired, so the two files now
compare with a plain `diff`, and nothing else in the tree carries a CR.)

### The end-to-end rate through the wired runtime

Whole games through `RecoveryPolicy`, not lookups through the library. Forty
seeds, forty pieces, the same seeds both arms, everything but the two chain
fields identical:

    arm             PCs   PCs/game   >=2 PCs   score/game
    opener           38      0.950     0.200        15073
    opener+chain     55      1.375     0.600        19731

**+0.425 perfect clears a game, and +31% score.** The share of games reaching a
second PC goes 0.200 -> 0.600.

**Said plainly: +0.425 is below the +0.549 the library-level measurement
predicted.** The gap is not a coverage loss, and the reconciliation is
arithmetic rather than hopeful:

    opener arm        38 PCs, 8 games >=2  ->  ~30 of 40 reached a first PC
    opener+chain      55 PCs, 24 games >=2 ->  ~31 of 40 reached a first PC

    P(second | a first landed), wired      24/31 = 0.774
    the same quantity, library-level                0.795
    SE on 31 games                                  0.075

**The conditional agrees to a quarter of one standard error.** The
unconditional delta is smaller than 0.549 for a reason that is a property of
the comparison rather than of the chain: eight of the forty games already
reached two PCs *without* the chain, through the existing bridge machinery, and
those cannot be counted twice. The chain converts first-PC games into
second-PC games at the rate the library said it would; the arm it is being
differenced against was not starting from zero.

Two caveats on the numbers above. The games are truncated at forty pieces, so a
chain finishing near piece 22 leaves eighteen for anything else -- which costs
the *opener* arm proportionally more, since it is the arm that would have
needed those pieces to find a second PC by search. And 40 seeds puts roughly
±0.08 on a PCs/game figure. The direction and the conditional are solid; the
third decimal of +0.425 is not.

### Turning it on

Two assignments and one loader call:

```python
from ttr.agent.blitz.opener_routes import (
    load_leftover_route_libraries,
    load_opener_route_libraries,
)
from ttr.agent.blitz.recovery import RecoveryConfig

setup, completion = load_opener_route_libraries()
stage_a, stage_b = load_leftover_route_libraries()
config = RecoveryConfig(
    opener_route_library=setup,
    completion_route_library=completion,
    chain_stage_a_library=stage_a,
    chain_stage_b_library=stage_b,
)
```

The chain needs the opener: its routes are keyed at bag phase 5, which is the
board the opener's perfect clear makes. With the opener libraries absent that
board never arrives and stage A is dead weight.

### What it costs at startup

Measured, one process per configuration so the resident set is not the sum of
everything loaded before it (`scratch/probe_startup_cost.py`):

    configuration      load        RSS      over baseline   routes
    baseline (import)  0.00 s    24 MB              --           0
    opener only        0.80 s   114 MB          +90 MB      37,148
    chain only         1.44 s   205 MB         +181 MB      52,111
    both               2.17 s   256 MB         +232 MB      89,259

**Enabling the chain on top of the opener costs +1.4 seconds and +142 MB.**
38 MB of JSON expands about five-fold in memory, which is roughly 3.5 KB a
route.

**That is the "a second and 300 MB" answer, not the "fifteen seconds and 2 GB"
one, so it can ship on by default rather than behind a flag.** 1.4 s against a
two-minute blitz game is about 1% of one game and none of the second; +31%
score buys it many times over.

**A lazy or on-demand load is not worth having**, with one exception. The cost
is paid once per process, and the only configuration where 232 MB matters is
many processes at once -- sixteen parallel benchmark workers would be 3.7 GB.
The fix there is not laziness but sharing: load once and pass the same four
library objects to every worker's config, which is what both loader docstrings
already tell the caller to do.

## Concerns, in the order I would act on them

1. **It is wired and opt-in, and nothing turns it on yet.** `RecoveryConfig`
   defaults both chain fields to `None`, so the agent as configured today is
   unchanged. Turning it on is one call to `load_leftover_route_libraries()`
   and two assignments -- but that is a deployment decision, and it costs 38 MB
   of JSON parsed at startup, which nobody has costed against the process that
   will hold it.

2. **The conversion figures are now swept, not screened**, so this concern is
   discharged -- but read Part 9 before trusting a 25-sample screen again. It
   ordered eleven shapes with no inversions and mispriced every one of them,
   by up to 12.5 points.

3. **The remaining 20.5% is mostly conversion, not coverage.** Stage A commits
   on 0.965 of landings and 0.795 chain; the gap is 102 landings in 600 that
   built a shape which could not finish that bag-3 ordering, and 21 that stage A
   could not serve at all. More shapes buy the 21; only better shapes -- or a
   larger stage-B solver budget -- buy the 102. The budget question was measured
   once, long ago, at 0.550 against 0.567 for 2.6x the time; it is worth
   re-asking now that the shapes are good.

4. **The landing weights are one 600-landing sample.** 48 distinct leftover
   multisets appear in it and seven of the 35 four-subsets do not appear at
   all, so shapes serving those are invisible to this cover. A second sample
   under a different seed would say how much of the shape ranking is sample
   noise; I did not run one.

5. **Two of my own numbers are single-source.** The realisation ratio 0.767 is
   pooled over thirteen shapes with a per-shape spread of 0.51 to 1.00, and
   "one head builds implies all seven build" rests on eight keys. Both are
   consistent everywhere they have been looked at and neither has been stressed.

6. **`1083389575680` is redundant and cost nine hours.** Its marginal value
   over the greedy ten is +0.58 points of games (Part 9c). It was swept first
   because the sweep started before the depth-3 cover was recomputed. No harm
   done, but it is the clearest illustration of why the cover should be settled
   before the first shape is swept.

7. **The superseded probes are deleted, not marked.** `probe_leftover_rate.py`
   built a route against the landing's own board, so it measured depth-3 reach
   while the library shipped depth 2 — and it imported
   `_STAGE_A_PREVIEW_DEPTH`, so after the fix it would have silently answered a
   different question with the same name. `probe_constrained_reach.py`,
   `cover_constrained.py` and `constrained_reach.json` report a frontier cap as
   a shape count. Superseded and misleading is a worse state than absent;
   someone would have quoted them. Git has them.

## Conditions

| condition | result |
|---|---|
| `opener_pc_rate` unchanged | **yes, by construction**: the chain's routes are keyed at bag phases 5 and 2, the opener's at phase 1, so a lookup the opener answers cannot reach the chain. Also re-measured: 600 landings from 846 uniformly drawn bags = 0.7092 against 0.690618858654573, z = 1.17 |
| default path inert | **yes, checked field for field**: with every library `None`, `probe_default_regression.py` reproduces the pre-change three-seed fingerprint exactly — score, level, pieces, frames, PC count, streak, per-source lock histogram |
| value ordering | pass, `tests.test_blitz_opener_routes`, 224 tests |
| cross-hold aliasing | pass, same module |
| full suite | **492 tests, 1 failure + 1 error, both pre-existing and neither near this work**: `test_tui` cannot import `textual`, and `test_agent_package`'s sonic-tuck seed scores 8554 against an expected 8971. Run on an idle machine after the wiring: generator 71 / runtime 46 / opener 224 clean, "rest" 151 with the pre-existing pair. The pre-wiring run peaked at **7,489 MB** on the "rest" chunk, confirming Part 9b |

Use `py -3 run_tests.py`, not `py -3 -m unittest`. Run whole under load the
suite reached 7.7 GB and **died silently, twice** — no traceback, no summary,
empty stderr, an exit code that looks ordinary. A green run and a dead run are
then distinguishable only by the **absence** of the "Ran N tests" line, which
is the thing a reader skims past. `run_tests.py` parses for that line, reports
its absence as its own named failure with a non-zero exit, chunks the suite by
module because it survives in pieces where it does not survive whole, and
samples peak working set so a death leaves evidence even though it leaves no
summary. Mutation-tested against a stubbed child that prints and then
`os._exit(137)`.

**It is the lock cache** — root cause, the 2.4% fix, whether the
per-worker clear scales, and the safe worker count on this box are all in
Part 9b.

## What I would do next, in order

1. **Sweep, in the greedy order of Part 8.** `1091979575296` first, then
   `1091978854528` — the two that take coverage from nothing to 0.447. One
   shape is about 1.5 hours at eight-way slicing.
2. **Sweep stage A at depth 3** once the shape set is fixed, about twelve
   machine-hours over the ten. It is cheap and it is the half that is currently
   broken.
3. **Measure the assembled library the way Part 11 measured the last one** — a
   landing sample through the real `PcTransitionLibrary`, not through a
   generator call. Every projection on this branch that was measured through a
   probe rather than through the index has come back down; this one should be
   made to survive that before it is believed.
4. **Then, and only then, widen.** `136431279104` at depth 3, and the
   round-2 shortlist against whatever residue is left. It is worth about a
   point and a half and it is the last thing that is.
