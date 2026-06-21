# Design: Canonical PC-able Setup Library (Offline) — Oracle Sub-project 1

> Branch `blitz-family-graph`. Untracked-WIP module, committed locally per task.
> Tests: `py -3 -m unittest`. First of three sub-projects of the offline
> guarantee-oracle effort (construction/steering framing). Background: memory
> `blitz-recovery-setup` (Spec 2d negative result) and `blitz-family-graph`.

## Why this exists

The live belief-ranker re-entry screen is a proven dead end: it measures
PC-guarantee by solving a PC per sampled tail at runtime, which is either
inaccurate (cheap budget under-measures coverage ~6x — a belief-GUARANTEED residue
read 0.17 instead of 1.00) or unaffordable (~10 min/call → 3.4 h games). The commit/
lead/bail state machine from Spec 2d is correct but dormant: it needs a *cheap*
runtime answer to "is a guaranteed PC available from this residue, and what is the
plan?".

The chosen path (construction/steering) needs a small set of **canonical PC-able
setup templates**: residue shapes that admit a belief-guaranteed PC, which the value
layer can be steered to build toward and which a runtime oracle can recognize in
O(1). This sub-project builds and verifies that library **offline**, as a data
artifact. It makes no change to live play.

## Scope

In scope: harvest residues from real value-layer play, verify which are
belief-guaranteed PC-able at full solver budget, canonicalize and store them as a
JSON library with their committed plans, and analyze how much the canonical keys
recur (the built-in feasibility check). Out of scope (later sub-projects): runtime
recognition/commit wiring (sub-project 2) and value-layer steering (sub-project 3).
No live-play or `RecoveryConfig` default changes here.

## Template representation

A **template** is keyed by `(mask, hold, phase)`:
- `mask: int` — `_bottom_region_mask(board, region_lines)` (rust_core), the filled-
  cell bitmask of the bottom `region_lines` rows; `None` if anything sits above the
  region (such boards are not template candidates). `region_lines` is **fixed**
  across the whole library (default = `RecoveryConfig.pc_max_lines`, 6) so keys are
  comparable.
- `hold: str | None`, `phase: int` — from `visible_blitz_state(board)`:
  `state.hold` and `state.next_queue_bag_index`. This `(hold, phase)` is exactly the
  family graph's `CoarseNode` (see `family_graph.coarse_of_board`), so the library
  keys align with that work.

Each template additionally records:
- `witness_plan: tuple[tuple[str, ...], ...]` — a verified executable sequence
  (bridge + PC locks) as per-lock input-sequence tuples that **replays to an
  all-clear**, proving the residue is genuinely PC-able. It is a *witness*, computed
  offline with EXTENDED lookahead (see below), **not** a verbatim runtime script —
  runtime re-derivation under the real 5-preview is sub-project 2's concern.
- `coverage: float` — best observed belief coverage at realistic 5-preview (the
  guarantee signal).
- `occurrences: int` — how many harvested residues mapped to this key (the
  recurrence signal).
- `visible_sample: tuple[str | None, str, tuple[str, ...]]` — one representative
  `(hold, current, preview)` the plan was verified under (for debugging / sub-project
  2 sanity checks).

### The key risk (made explicit)

Belief coverage is conditioned on the *full* visible state (current + 5 preview),
not just `(mask, hold, phase)`. A template is genuinely reusable only if the same
`(mask, hold, phase)` recurs across games under *different* visible pieces and stays
≈1.0. If keys rarely recur, the library is closer to a memo of specific residues —
still a valid artifact, but it tells us steering must target masks more generically.
**The recurrence analysis below is therefore a first-class deliverable, not an
afterthought**; it is the feasibility check for sub-projects 2–3.

## Architecture

### New module `ttr/agent/blitz/pc_setup_library.py`

```python
@dataclass(frozen=True)
class TemplateKey:
    mask: int
    hold: str | None
    phase: int

@dataclass
class SetupTemplate:
    key: TemplateKey
    witness_plan: tuple[tuple[str, ...], ...]
    coverage: float
    occurrences: int
    visible_sample: tuple[str | None, str, tuple[str, ...]]

def canonical_key(board, config, *, region_lines) -> TemplateKey | None
    # _bottom_region_mask(board, region_lines) -> None ⇒ return None;
    # else (mask, visible.hold, visible.next_queue_bag_index).

def harvest_templates(seeds, config, *, region_lines, coverage_threshold,
                      rank_kwargs, witness_preview, max_pieces) -> list[SetupTemplate]
    # value-only play (the diag harvest pattern); on each gate-passing,
    # canonical_key-able residue:
    #   1. GUARANTEE: belief coverage at realistic 5 preview via
    #      rank_rust_pc_bridge_locks(**rank_kwargs); require best >= coverage_threshold.
    #   2. WITNESS: solve_rust_pc_bridge(preview_pieces=witness_preview) using the
    #      offline-known upcoming queue (witness_preview >> 5, e.g. 11) to obtain a
    #      CONCRETE bridge+pc plan; require it replays to an all-clear.
    #   3. aggregate by key (keep max coverage, sum occurrences).

def save_library(templates, path) -> None        # JSON
def load_library(path) -> dict[TemplateKey, SetupTemplate]

@dataclass(frozen=True)
class RecurrenceStats:
    total_residues_kept: int
    distinct_keys: int
    max_occurrences: int
    mean_occurrences: float
    coverage_min: float
    coverage_mean: float

def analyze_recurrence(templates) -> RecurrenceStats
```

Two solver budgets serve two distinct roles. The **guarantee** is belief coverage at
realistic 5 preview (`rank_rust_pc_bridge_locks`) — it must hold over sampled unseen
tails, the property that transfers to real play. The **witness** is a concrete plan
from `solve_rust_pc_bridge(preview_pieces=witness_preview)`, which exploits the
offline-known upcoming queue (deeper than the live 5 preview) to actually find and
verify an executable bridge+PC sequence for the long-horizon PCs that the strict
5-preview solver cannot reach (e.g. board 1's ~7-piece PC). A template is kept only
if (a) coverage ≥ threshold AND (b) the witness **replays to an all-clear** — so
every stored template is both belief-guaranteed and provably PC-completable. The
witness is an existence proof; it is not assumed to be replayable verbatim at runtime
(the runtime sees only 5 preview — sub-project 2 re-derives via the lead machinery).

### Driver `build_pc_setup_library.py` (repo root)

Runs `harvest_templates` over N seeds (background), saves
`data/blitz/pc_setup_library.json`, and prints `analyze_recurrence`. CLI:
`py -3 build_pc_setup_library.py <seed> [<seed> ...]`. A `--pilot` style small-budget
default for the first validation run.

### Artifact `data/blitz/pc_setup_library.json`

A list of serialized `SetupTemplate`s (mask as a decimal string for JSON safety).

## Data flow

```
seeds -> value-layer play (no PC re-entry; disable_pc or min_coverage=1.1)
  per piece:
    residue gate-passing AND canonical_key not None?
      -> GUARANTEE: rank_rust_pc_bridge_locks(5-preview)  [the ~10min/call cost]
      -> best coverage >= threshold?
           -> WITNESS: solve_rust_pc_bridge(preview=witness_preview, offline lookahead)
           -> witness replays to all-clear?  -> SetupTemplate, aggregate by key
  advance board via value fallback lock
-> dedupe/aggregate -> save_library + analyze_recurrence
```

## Cost discipline

Full-budget coverage is ~10 min/residue, so a multi-game harvest is multi-hour
(offline, one-time — acceptable, cf. the 17.8 h family-graph build). Mandatory:
**run a 1–2 game pilot first** (in the background) to validate the pipeline and read
the recurrence signal before committing to a large run. `harvest_templates` caps
residues considered per game (`max_pieces`) and takes `rank_kwargs` so the budget is
explicit and tunable.

## Error handling / edge cases

- `_bottom_region_mask` returns `None` (stack above the region) ⇒ residue skipped
  (not a template candidate).
- Ranker returns no candidate or coverage below threshold ⇒ residue skipped.
- Witness solve fails to produce a plan, or the witness does not replay to all-clear
  ⇒ residue skipped (never store an unexecutable witness).
- Empty harvest ⇒ `save_library` writes an empty list; `analyze_recurrence` returns
  zeros (degenerate but valid). The pilot will reveal if the harvest is empty.
- JSON round-trip: `mask` serialized as `str(int)`, restored via `int(...)`.

## Testing (TDD)

`tests/test_pc_setup_library.py`:
- `canonical_key` determinism + `None` on an above-region stack; same board ⇒ same
  key; differing hold/phase/mask ⇒ differing keys.
- `save_library`/`load_library` round-trip preserves keys, witness_plans, coverage,
  occurrences (including large `mask` ints).
- `analyze_recurrence` math on a hand-built list (distinct keys, occurrence
  aggregation, coverage min/mean).
- Aggregation: two residues with the same key collapse to one template with summed
  occurrences and max coverage.
- A small end-to-end harvest smoke test at tiny budget on a fixed seed (mirrors the
  existing slow bench tests; asserts it runs and any produced template's witness_plan
  replays to an all-clear). Marked/structured as the slow test.

Run via `py -3 -m unittest`.

## Success criteria

A committed `pc_setup_library.json` (even if small) plus a recurrence report that
answers: how many distinct `(mask, hold, phase)` templates exist, and do keys recur
across games (occurrences > 1) or are they mostly unique? That answer steers
sub-project 2 (recognition granularity) and sub-project 3 (whether mask-generic
steering is needed). Every stored witness_plan is verified executable to an all-clear.

## Non-goals

- Runtime recognition/commit (sub-project 2).
- Value-layer steering terms (sub-project 3).
- Any live-play, `RecoveryConfig` default, or scoring change.
- Mask canonicalization beyond the raw bottom-region bitmask (no reflection/symmetry
  folding in this increment — revisit if recurrence is too low).

## Constraints

- Realistic 5 preview for the belief coverage (the templates must transfer to real
  play).
- Offline only; no regression risk to the ~845K/785K value baseline (no live change).
- Reuse existing primitives: `_bottom_region_mask`, `visible_blitz_state`,
  `rank_rust_pc_bridge_locks`, `solve_rust_pc_bridge`, the diag harvest pattern.
