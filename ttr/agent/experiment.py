from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from ttr.prng import generate_sequence

from .heuristic import HeuristicWeights, OPTIMIZED_40L_WEIGHTS
from .sprint import SprintResult, SprintSession


@dataclass(frozen=True)
class Variant:
    name: str
    well_col: int
    weights: HeuristicWeights
    mode: str = "any"
    beam_depth: int = 3
    beam_width: int = 100
    astar_budget: int = 1
    allow_hold: bool = True


@dataclass(frozen=True)
class TrialResult:
    variant: str
    seed: int
    completed: bool
    lines: int
    pieces: int
    kappa: int
    frames: int
    quads: int


@dataclass(frozen=True)
class VariantSummary:
    variant: str
    completed: int
    trials: int
    avg_lines: float
    avg_pieces: float
    avg_kappa: float
    avg_frames: float
    avg_quads: float
    completed_avg_pieces: float | None
    completed_avg_kappa: float | None
    completed_avg_frames: float | None

    @property
    def sort_key(self) -> tuple[int, float, float, float, float]:
        completed_penalty = self.trials - self.completed
        return (
            completed_penalty,
            self.completed_avg_kappa if self.completed_avg_kappa is not None else 10**9,
            self.completed_avg_pieces if self.completed_avg_pieces is not None else 10**9,
            self.completed_avg_frames if self.completed_avg_frames is not None else 10**9,
            -self.avg_lines,
        )


def run_trial(
    variant: Variant,
    seed: int,
    *,
    queue_len: int = 260,
    max_pieces: int = 180,
) -> TrialResult:
    session = SprintSession(
        generate_sequence(seed, queue_len),
        well_col=variant.well_col,
        weights=variant.weights,
        mode=variant.mode,
        beam_depth=variant.beam_depth,
        beam_width=variant.beam_width,
        allow_hold=variant.allow_hold,
    )
    result: SprintResult = session.run(max_pieces=max_pieces, astar_budget=variant.astar_budget)
    return TrialResult(
        variant=variant.name,
        seed=seed,
        completed=result.completed,
        lines=result.lines_cleared,
        pieces=result.pieces_placed,
        kappa=result.total_kappa,
        frames=result.total_frames,
        quads=sum(1 for record in result.records if record.lines_cleared == 4),
    )


def summarize(variant: str, trials: list[TrialResult]) -> VariantSummary:
    completed = [trial for trial in trials if trial.completed]
    return VariantSummary(
        variant=variant,
        completed=len(completed),
        trials=len(trials),
        avg_lines=mean(trial.lines for trial in trials),
        avg_pieces=mean(trial.pieces for trial in trials),
        avg_kappa=mean(trial.kappa for trial in trials),
        avg_frames=mean(trial.frames for trial in trials),
        avg_quads=mean(trial.quads for trial in trials),
        completed_avg_pieces=mean(trial.pieces for trial in completed) if completed else None,
        completed_avg_kappa=mean(trial.kappa for trial in completed) if completed else None,
        completed_avg_frames=mean(trial.frames for trial in completed) if completed else None,
    )


def run_variants(
    variants: list[Variant],
    seeds: list[int],
    *,
    queue_len: int = 260,
    max_pieces: int = 180,
) -> tuple[list[TrialResult], list[VariantSummary]]:
    trials: list[TrialResult] = []
    for variant in variants:
        for seed in seeds:
            trials.append(run_trial(variant, seed, queue_len=queue_len, max_pieces=max_pieces))
    summaries = [
        summarize(variant.name, [trial for trial in trials if trial.variant == variant.name])
        for variant in variants
    ]
    summaries.sort(key=lambda summary: summary.sort_key)
    return trials, summaries


def default_variants() -> list[Variant]:
    return [
        Variant(
            "any-survival",
            9,
            OPTIMIZED_40L_WEIGHTS,
            mode="any",
            beam_depth=1,
            beam_width=40,
        ),
        Variant(
            "any-survival-nohold",
            9,
            OPTIMIZED_40L_WEIGHTS,
            mode="any",
            beam_depth=1,
            beam_width=40,
            allow_hold=False,
        ),
        Variant(
            "right-balanced",
            9,
            HeuristicWeights(),
            mode="quad",
        ),
        Variant(
            "right-build",
            9,
            HeuristicWeights(
                ready=10,
                dirty_well=18,
                holes=16,
                bumpiness=0.5,
                cells=0.05,
                well_depth=1.5,
                row_progress=18,
            ),
            mode="quad",
        ),
        Variant(
            "right-progress",
            9,
            HeuristicWeights(
                ready=14,
                dirty_well=25,
                holes=22,
                bumpiness=1.0,
                height=1.5,
                progress_height=6.0,
                row_progress=30,
                well_depth=2.0,
            ),
            mode="quad",
        ),
        Variant(
            "right-flat",
            9,
            HeuristicWeights(ready=12, dirty_well=20, holes=18, bumpiness=2.5, height=1.0, progress_height=5.0),
            mode="quad",
        ),
        Variant(
            "right-holes",
            9,
            OPTIMIZED_40L_WEIGHTS,
            mode="quad",
        ),
        Variant(
            "right-holes-nohold",
            9,
            OPTIMIZED_40L_WEIGHTS,
            mode="quad",
            allow_hold=False,
        ),
        Variant(
            "left-balanced",
            0,
            HeuristicWeights(),
            mode="quad",
        ),
        Variant(
            "left-build",
            0,
            HeuristicWeights(
                ready=10,
                dirty_well=18,
                holes=16,
                bumpiness=0.5,
                cells=0.05,
                well_depth=1.5,
                row_progress=18,
            ),
            mode="quad",
        ),
        Variant(
            "left-progress",
            0,
            HeuristicWeights(
                ready=14,
                dirty_well=25,
                holes=22,
                bumpiness=1.0,
                height=1.5,
                progress_height=6.0,
                row_progress=30,
                well_depth=2.0,
            ),
            mode="quad",
        ),
    ]
