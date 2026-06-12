# BLITZ `(hold, bag-phase)` Family Graph — Design

Date: 2026-06-11
Status: Approved (user waived spec-review gate)

## Goal

Decide whether a **sustainable, belief-playable perfect-clear loop exists** from the
BLITZ boundary `T,-,OSILZ,1`, and if so characterize it. Concretely: build the
`(hold, bag-phase)` family graph whose closed recurrent set is a loop the bot can
play forever using only the live information it has (5 preview + hold), then find
that closed set.

This is the structural payoff of the chaining work: we have shown the promoted
opener is chain-neutral and that height-mixing rescues ~45% of 4-row dead-ends.
The open question is whether those pieces compose into a *provably closed* loop.

## Background / established facts (inputs to this design)

- PC piece math: an `L`-line PC consumes `n = 2.5·L` pieces, so the bag phase
  advances by `n mod 7`. 4-line → +3, 6-line → +1, 8-line → +6.
- The 7-bag loop closes at period 7 (Full Loop = 7×4-line = 70 pieces = 10 bags).
- The relevant carryover between PCs is exactly `(hold piece, bag phase)`; the
  board is empty at every PC boundary.
- Tooling already built and validated:
  - `coverage.py` — exact PC-coverage labeler over hidden tails (sound positives;
    negatives exact only when the search budget is not exhausted).
  - `solve_rust_pc_chain` with `root_initial_mask` — chain from a non-empty
    post-opener board.
  - `solve_rust_pc_chain_escalating` — on-demand 4→6 height escalation; ~1.7x
    faster, identical depth, and it fixes the budget-dilution soundness bug.

## Edge model (decisions)

**Belief-guaranteed edges.** An edge `A→B` must be playable from partial info: at
node `A`, seeing only 5 preview + hold, the engine commits placements and is
guaranteed that **within a bounded number of pieces `n` a PC opportunity arises**
that empties the board and lands in node `B`, for *every* consistent hidden
continuation. The engine's obligation is to place any intermediate ("bridge")
pieces so the PC stays reachable.

**Variable height = variable `n`.** Waiting for / engineering a PC and clearing at
height 4/6/8 is exactly choosing `n ∈ {10,15,20}` (since `4n = 10·L`). This is the
height-mixing already validated; it is the mechanism that lifts coverage toward
100% (a tail that fails an immediate 4-line PC may get a guaranteed PC a few
bridge pieces later at height 6).

**Horizon bound: "see data first."** Start with the height ≤ 8 cap (bridge only
within the bottom 8-row region, so the stack stays low and cannot top out, and we
reuse the height-mix engine directly). Measure how often this guarantees a PC;
only widen the horizon if the residual fail-set is meaningfully large.

**Landing is a set.** Under belief you cannot always control which piece ends in
hold, so a guaranteed PC from `A` can land in different `(hold,phase)` depending on
the tail. An edge therefore points to a **set** of coarse nodes — the `A→{B}` map.

## What we prove vs. what the first build measures (honesty caveat)

The exact coverage labeler measures "for each concrete hidden tail, does a PC
completion exist." That is an **upper bound** on true belief-guarantee: 100%
per-tail solvability does not strictly prove a single adaptive policy solves all
tails, because the policy must commit moves before later pieces are revealed.

Therefore:
- The **mapping phase** uses this fast exact upper bound to find *candidate* loops.
- A later **hardening pass** re-verifies the edges inside the surviving closed set
  with the adaptive belief solver (`rank_rust_belief_pc_locks` / belief policy),
  which is the true belief-guarantee but is slower and historically undercounts at
  low budget. Hardening is out of scope for the first build but the design leaves
  room for it (fail-tails are retained per edge).

## Approach (chosen: Approach 2 — fine, lazy, exact-upper-bound, projected)

Explore concrete boundaries reachable from OSILZ, compute exact-upper-bound edges,
project to `(hold,phase)`, and run the closed-set fixpoint on the projection.
Chosen over the strict coarse 56-node fixpoint (too heavy: `∀preview ∀tail` per
node, iterated) and over pure sampling (not a proof). Goal-directed: only touches
what OSILZ actually reaches.

## Data model

- **Fine node** (explored): `(current, hold, preview[5], phase)` — the full visible
  boundary.
- **Coarse node** (loop state / projection target): `(hold, phase)`. 56 possible.
- **Edge** (out of a fine node, *one* committed strategy — a node has several,
  one per viable first move / height; the fixpoint needs alternatives so a node
  can survive on whichever strategy keeps its landings inside `S`):
  - `height` — lines cleared this segment (4/6/8); determines `phase' = (phase +
    2.5·height) mod 7`.
  - `coverage` — fraction of consistent hidden tails reaching a guaranteed PC.
  - `tested` — tails tested.
  - `landing: dict[CoarseNode, int]` — landing `(hold,phase)` per covered tail.
  - `fail_tails: tuple[str,...]` — uncovered tails (kept for hardening/recovery).
- **FamilyGraph** — fine nodes, their edges, and the coarse projection.

## Edge computation (per fine node)

Reuse the validated stack:
1. Enumerate the node's consistent hidden tails (`coverage.boundary_tails`).
2. Take the **top-k committed first moves** from the coverage ranker (not just the
   single best) — each becomes one candidate `Edge`, so the fixpoint has
   alternatives to fall back on.
3. For each candidate strategy, run the **escalating height-mix solver** over each
   tail; a tail is covered if a PC (height ≤ 8) completes.
4. For each covered tail, read the PC's `final_board` → project to landing
   `(hold,phase)`; accumulate into `landing`.
5. Record `coverage`, `tested`, `landing`, `fail_tails` per candidate strategy.

Budget is tunable. Exploration is **shallow-first** (a few PCs deep, modest budget)
for a cheap first map, deepening only into the region that looks like it closes.

## Exploration algorithm (lazy BFS from OSILZ)

1. Seed the frontier with `(T, -, OSILZ, 1)`.
2. Pop a fine node; compute its edge bundle(s); record projected coarse edges.
3. Enqueue each distinct, unseen landing fine node. Dedup fine nodes (many tails
   collapse to one boundary).
4. **Termination caps** (so it halts): stop expanding when the set of touched
   *coarse* nodes stops growing across a few rounds, or a fine-node budget is hit.

## Closed-set fixpoint (analysis)

On the coarse projection: `S = all touched (hold,phase) nodes`. Repeatedly drop any
node that has **no** strategy whose `coverage ≥ θ` *and* whose `landing ⊆ S`, until
stable. Surviving `S` is the provable loop at threshold `θ` (tunable post-hoc).

Report: `S`, its period structure, the per-edge coverage within `S`, the weakest
edges, and whether `θ = 1.0` is achievable or how close.

Note: in the first build `S` is *optimistic* — it rests on the explored fine
instances and the exact-upper-bound coverage. Strict guarantee requires (a) the
belief-solver hardening pass and (b) `∀preview` coverage of coarse nodes in `S`.

## Components / files

New module `ttr/agent/blitz/family_graph.py`:
- data model: `FineNode`, `CoarseNode`, `Edge`, `FamilyGraph`
- `compute_edges(fine_node, *, budget) -> list[Edge]`
- `explore(seed, *, caps) -> FamilyGraph`
- `closed_set(graph, *, theta) -> set[CoarseNode]`
- (de)serialization to/from `graph.json`

Driver `build_family_graph.py` (writes `graph.json` + a human-readable report).
Tests `tests/test_family_graph.py`.

## Testing strategy

- Unit: projection arithmetic (`phase' = (phase + 2.5·height) mod 7` for L=4/6/8).
- Unit: `closed_set` on a hand-built toy graph with a known recurrent set
  (including a node that must be dropped because a landing leaves `S`).
- Unit: landing-node extraction on the OSILZ → first-PC case we already know
  (committed hold→O col0).
- Integration: a small, budget-capped live `explore` from OSILZ that returns a
  non-empty graph and a well-formed (possibly empty) closed set.

## Out of scope (first build)

- Belief-solver hardening pass (kept possible via retained `fail_tails`).
- `∀preview` strict coarse-node verification.
- Horizon beyond height 8 (revisit only if data shows a large residual).
- Wiring the loop into the live bot.

## Success criteria

1. `explore` produces a finite, deduped `(hold,phase)` transition map from OSILZ
   within a stated compute budget.
2. `closed_set` returns the maximal recurrent set at a given `θ`, with per-edge
   coverage, and a clear verdict: does a closed loop exist, and how close to
   `θ = 1.0` is it?
3. All unit tests pass; the integration run completes and is reproducible from
   `graph.json`.
