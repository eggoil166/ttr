from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
import random
from statistics import mean, median, pstdev
from time import perf_counter

from pathlib import Path

from ttr.board import Board
from ttr.prng import generate_sequence
from ttr.replay import load_ttr

from ..cost import replay_inputs
from ..blitz_score import BlitzScoreState, score_lock_metadata
from .patterns import PcRoute
from .policy import BlitzPolicy
from .recovery import RecoveryConfig, RecoveryPolicy
from .runner import BLITZ_FRAMES, BlitzBotConfig, BlitzResult, BlitzSession


_TETR_IO_SEED_MODULUS = 2_147_483_647


@dataclass(frozen=True)
class BlitzSeedEvaluation:
    seed: int
    result: BlitzResult
    wall_seconds: float
    step_seconds: tuple[float, ...]
    source_counts: tuple[tuple[str, int], ...]

    @property
    def score(self) -> int:
        return self.result.score

    @property
    def all_clears(self) -> int:
        return self.result.all_clears

    @property
    def max_step_ms(self) -> float:
        return _milliseconds(max(self.step_seconds, default=0.0))

    @property
    def mean_step_ms(self) -> float:
        if not self.step_seconds:
            return 0.0
        return _milliseconds(mean(self.step_seconds))

    @property
    def p95_step_ms(self) -> float:
        return _milliseconds(_percentile(self.step_seconds, 0.95))


@dataclass(frozen=True)
class BlitzBenchmarkSummary:
    evaluations: tuple[BlitzSeedEvaluation, ...]

    @property
    def seed_count(self) -> int:
        return len(self.evaluations)

    @property
    def scores(self) -> tuple[int, ...]:
        return tuple(evaluation.score for evaluation in self.evaluations)

    @property
    def average_score(self) -> float:
        return mean(self.scores) if self.scores else 0.0

    @property
    def median_score(self) -> float:
        return median(self.scores) if self.scores else 0.0

    @property
    def min_score(self) -> int:
        return min(self.scores, default=0)

    @property
    def max_score(self) -> int:
        return max(self.scores, default=0)

    @property
    def average_all_clears(self) -> float:
        values = tuple(evaluation.all_clears for evaluation in self.evaluations)
        return mean(values) if values else 0.0

    @property
    def max_all_clears(self) -> int:
        return max((evaluation.all_clears for evaluation in self.evaluations), default=0)

    @property
    def average_pieces(self) -> float:
        values = tuple(evaluation.result.pieces_placed for evaluation in self.evaluations)
        return mean(values) if values else 0.0

    @property
    def average_lines(self) -> float:
        values = tuple(evaluation.result.lines_cleared for evaluation in self.evaluations)
        return mean(values) if values else 0.0

    @property
    def total_wall_seconds(self) -> float:
        return sum(evaluation.wall_seconds for evaluation in self.evaluations)

    @property
    def mean_step_ms(self) -> float:
        values = _all_step_seconds(self.evaluations)
        return _milliseconds(mean(values)) if values else 0.0

    @property
    def p50_step_ms(self) -> float:
        values = _all_step_seconds(self.evaluations)
        return _milliseconds(_percentile(values, 0.50))

    @property
    def p95_step_ms(self) -> float:
        values = _all_step_seconds(self.evaluations)
        return _milliseconds(_percentile(values, 0.95))

    @property
    def max_step_ms(self) -> float:
        values = _all_step_seconds(self.evaluations)
        return _milliseconds(max(values, default=0.0))

    @property
    def source_counts(self) -> tuple[tuple[str, int], ...]:
        counts: Counter[str] = Counter()
        for evaluation in self.evaluations:
            counts.update(dict(evaluation.source_counts))
        return tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    def count_scores_at_least(self, threshold: int) -> int:
        return sum(1 for score in self.scores if score >= threshold)


@dataclass(frozen=True)
class ReplayBaselineEntry:
    seed: int
    score: int
    level: int
    path: str


@dataclass(frozen=True)
class ReplayBaseline:
    entries: tuple[ReplayBaselineEntry, ...]

    @property
    def count(self) -> int:
        return len(self.entries)

    @property
    def scores(self) -> tuple[int, ...]:
        return tuple(entry.score for entry in self.entries)

    @property
    def mean_score(self) -> float:
        return mean(self.scores) if self.scores else 0.0

    @property
    def median_score(self) -> float:
        return median(self.scores) if self.scores else 0.0

    @property
    def min_score(self) -> int:
        return min(self.scores, default=0)

    @property
    def max_score(self) -> int:
        return max(self.scores, default=0)

    @property
    def stdev_score(self) -> float:
        return pstdev(self.scores) if len(self.scores) > 1 else 0.0


def load_replay_baseline(directory: str | Path = "data/blitz") -> ReplayBaseline:
    """Load every *.ttr replay under ``directory`` as a score distribution."""
    entries: list[ReplayBaselineEntry] = []
    for path in sorted(Path(directory).glob("*.ttr")):
        replay = load_ttr(path)
        entries.append(
            ReplayBaselineEntry(
                seed=replay.seed,
                score=replay.score,
                level=replay.level,
                path=str(path),
            )
        )
    return ReplayBaseline(tuple(entries))


def random_blitz_seeds(
    count: int,
    *,
    rng_seed: int = 1,
) -> tuple[int, ...]:
    if count < 0:
        raise ValueError("count must be non-negative")
    rng = random.Random(rng_seed)
    return tuple(rng.randrange(1, _TETR_IO_SEED_MODULUS) for _ in range(count))


def evaluate_blitz_seed(
    seed: int,
    *,
    config: BlitzBotConfig | None = None,
    pc_routes: tuple[PcRoute, ...] = (),
    policy: BlitzPolicy | None = None,
    queue_len: int = 1_800,
    no_szo: bool = False,
    max_pieces: int = 1_600,
    frame_limit: int = BLITZ_FRAMES,
) -> BlitzSeedEvaluation:
    config = config or BlitzBotConfig()
    session = BlitzSession(
        generate_sequence(seed, queue_len, no_szo=no_szo),
        preview_pieces=config.preview_pieces,
        pc_nodes=config.pc_nodes,
        pc_routes=pc_routes,
        policy=policy,
        pc_family_prefix_locks=config.pc_family_prefix_locks,
        macro_pc=config.macro_pc,
        macro_max_locks=config.macro_max_locks,
        macro_candidate_limit=config.macro_candidate_limit,
        macro_max_states=config.macro_max_states,
        macro_min_probability=config.macro_min_probability,
        macro_phase_routes=config.macro_phase_routes,
        macro_tail_limit=config.macro_tail_limit,
        macro_loop_weight=config.macro_loop_weight,
        macro_loop_tail_limit=config.macro_loop_tail_limit,
        macro_commit_route=config.macro_commit_route,
        rust_pc=config.rust_pc,
        rust_pc_max_locks=config.rust_pc_max_locks,
        rust_pc_max_lines=config.rust_pc_max_lines,
        rust_pc_tail_limit=config.rust_pc_tail_limit,
        rust_pc_candidate_limit=config.rust_pc_candidate_limit,
        rust_pc_max_states=config.rust_pc_max_states,
        rust_pc_min_probability=config.rust_pc_min_probability,
        rust_pc_allow_exhausted=config.rust_pc_allow_exhausted,
        rust_pc_signatures=config.rust_pc_signatures,
        symbolic_pc=config.symbolic_pc,
        symbolic_shape_pc=config.symbolic_shape_pc,
        symbolic_max_locks=config.symbolic_max_locks,
        symbolic_candidate_limit=config.symbolic_candidate_limit,
        symbolic_max_states=config.symbolic_max_states,
        symbolic_min_probability=config.symbolic_min_probability,
        symbolic_soft_drop=config.symbolic_soft_drop,
        adaptive_pc=config.adaptive_pc,
        adaptive_tree=config.adaptive_tree,
        adaptive_unseen_length=config.adaptive_unseen_length,
        adaptive_max_locks=config.adaptive_max_locks,
        adaptive_tree_depth=config.adaptive_tree_depth,
        adaptive_candidate_limit=config.adaptive_candidate_limit,
        adaptive_continuation_limit=config.adaptive_continuation_limit,
        adaptive_min_probability=config.adaptive_min_probability,
        adaptive_tree_min_probability=config.adaptive_tree_min_probability,
        adaptive_tree_intermediate=config.adaptive_tree_intermediate,
        geometric_pc=config.geometric_pc,
        geometric_max_locks=config.geometric_max_locks,
        geometric_candidate_limit=config.geometric_candidate_limit,
        geometric_tail_limit=config.geometric_tail_limit,
        geometric_min_probability=config.geometric_min_probability,
        geometric_max_states=config.geometric_max_states,
        fallback_depth=config.fallback_depth,
        fallback_width=config.fallback_width,
        fast_fallback=config.fast_fallback,
        allow_hold=config.allow_hold,
        handling=config.handling,
        frame_limit=frame_limit,
    )
    records = []
    step_seconds: list[float] = []
    run_started = perf_counter()
    while session.board.current is not None and session.score_state.frames_elapsed < frame_limit:
        if len(records) >= max_pieces:
            break
        step_started = perf_counter()
        record = session.step()
        elapsed = perf_counter() - step_started
        if record is None:
            break
        step_seconds.append(elapsed)
        records.append(record)
    wall_seconds = perf_counter() - run_started
    result = BlitzResult(
        score=session.score_state.score,
        level=session.score_state.level,
        lines_cleared=session.score_state.total_lines,
        pieces_placed=session.board.pieces_placed,
        total_kappa=sum(record.kappa for record in records),
        total_frames=session.score_state.frames_elapsed,
        all_clears=sum(1 for record in records if record.all_clear),
        records=tuple(records),
        unsupported_pc_boundaries=tuple(session.unsupported_pc_boundaries),
    )
    source_counts = Counter(_source_bucket(record.source) for record in records)
    return BlitzSeedEvaluation(
        seed=seed,
        result=result,
        wall_seconds=wall_seconds,
        step_seconds=tuple(step_seconds),
        source_counts=tuple(sorted(source_counts.items())),
    )


def run_blitz_benchmark(
    seeds: tuple[int, ...],
    *,
    config: BlitzBotConfig | None = None,
    pc_routes: tuple[PcRoute, ...] = (),
    policy: BlitzPolicy | None = None,
    queue_len: int = 1_800,
    no_szo: bool = False,
    max_pieces: int = 1_600,
    frame_limit: int = BLITZ_FRAMES,
    progress: Callable[[int, int, BlitzSeedEvaluation], None] | None = None,
) -> BlitzBenchmarkSummary:
    evaluations: list[BlitzSeedEvaluation] = []
    total = len(seeds)
    for index, seed in enumerate(seeds, start=1):
        evaluation = evaluate_blitz_seed(
            seed,
            config=config,
            pc_routes=pc_routes,
            policy=policy,
            queue_len=queue_len,
            no_szo=no_szo,
            max_pieces=max_pieces,
            frame_limit=frame_limit,
        )
        evaluations.append(evaluation)
        if progress is not None:
            progress(index, total, evaluation)
    return BlitzBenchmarkSummary(tuple(evaluations))


@dataclass(frozen=True)
class RecoverySeedEvaluation:
    seed: int
    score: int
    level: int
    pieces_placed: int
    total_frames: int
    pc_count: int
    longest_pc_streak: int
    bag_pc_fraction: float
    bridge_overhead: float
    wall_seconds: float
    source_counts: tuple[tuple[str, int], ...]
    pc_funnel: tuple[tuple[str, int], ...] = ()

    @property
    def score_per_frame(self) -> float:
        return self.score / self.total_frames if self.total_frames else 0.0

    @property
    def pieces_per_pc(self) -> float:
        return self.pieces_placed / self.pc_count if self.pc_count else 0.0


def evaluate_recovery_seed(
    seed: int,
    *,
    config: RecoveryConfig | None = None,
    queue_len: int = 1_800,
    no_szo: bool = False,
    max_pieces: int = 1_600,
    frame_limit: int = BLITZ_FRAMES,
) -> RecoverySeedEvaluation:
    config = config or RecoveryConfig()
    policy = RecoveryPolicy.with_defaults(config)
    board = Board(generate_sequence(seed, queue_len, no_szo=no_szo))
    score_state = BlitzScoreState()
    run_started = perf_counter()

    pieces = 0
    pc_count = 0
    bridge_locks = 0
    longest_streak = 0
    current_streak = 0
    # A "bag" boundary is an empty board; count PCs vs. bag attempts coarsely
    # by counting all-clears against the number of PC-or-bridge cycles.
    cycles = 0
    in_cycle = False
    sources: Counter[str] = Counter()

    while board.current is not None and score_state.frames_elapsed < frame_limit:
        if pieces >= max_pieces:
            break
        decision = policy.choose(board, score_state=score_state)
        if decision is None:
            break
        lock = decision.lock
        if score_state.frames_elapsed + lock.frames > frame_limit:
            break
        next_board = replay_inputs(board, lock.input_sequence, handling=config.handling)
        if not next_board.lock_history:
            break
        metadata = next_board.lock_metadata[-1]
        score_state, _scored = score_lock_metadata(
            score_state, metadata, frames=lock.frames
        )
        board = next_board
        pieces += 1
        sources[_source_bucket(decision.source)] += 1
        if not in_cycle:
            cycles += 1
            in_cycle = True
        if decision.source.startswith("bridge"):
            bridge_locks += 1
        if metadata.all_clear:
            pc_count += 1
            current_streak += 1
            longest_streak = max(longest_streak, current_streak)
            in_cycle = False
        elif not decision.source.startswith("pc"):
            # Any non-PC piece (bridge or fallback) breaks the consecutive-PC
            # run; "pc"-source setup pieces within a PC attempt do not.
            current_streak = 0

    wall_seconds = perf_counter() - run_started
    bag_pc_fraction = pc_count / cycles if cycles else 0.0
    bridge_overhead = bridge_locks / pc_count if pc_count else float(bridge_locks)
    return RecoverySeedEvaluation(
        seed=seed,
        score=score_state.score,
        level=score_state.level,
        pieces_placed=pieces,
        total_frames=score_state.frames_elapsed,
        pc_count=pc_count,
        longest_pc_streak=longest_streak,
        bag_pc_fraction=bag_pc_fraction,
        bridge_overhead=bridge_overhead,
        wall_seconds=wall_seconds,
        source_counts=tuple(sorted(sources.items())),
        pc_funnel=policy.pc_funnel.items(),
    )


@dataclass(frozen=True)
class RecoveryBenchmarkSummary:
    evaluations: tuple[RecoverySeedEvaluation, ...]

    @property
    def seed_count(self) -> int:
        return len(self.evaluations)

    @property
    def scores(self) -> tuple[int, ...]:
        return tuple(e.score for e in self.evaluations)

    @property
    def average_score(self) -> float:
        return mean(self.scores) if self.scores else 0.0

    @property
    def median_score(self) -> float:
        return median(self.scores) if self.scores else 0.0

    @property
    def min_score(self) -> int:
        return min(self.scores, default=0)

    @property
    def max_score(self) -> int:
        return max(self.scores, default=0)

    @property
    def stdev_score(self) -> float:
        return pstdev(self.scores) if len(self.scores) > 1 else 0.0

    @property
    def average_pc_count(self) -> float:
        values = tuple(e.pc_count for e in self.evaluations)
        return mean(values) if values else 0.0

    @property
    def average_longest_pc_streak(self) -> float:
        values = tuple(e.longest_pc_streak for e in self.evaluations)
        return mean(values) if values else 0.0

    @property
    def average_bag_pc_fraction(self) -> float:
        values = tuple(e.bag_pc_fraction for e in self.evaluations)
        return mean(values) if values else 0.0

    @property
    def average_bridge_overhead(self) -> float:
        values = tuple(e.bridge_overhead for e in self.evaluations)
        return mean(values) if values else 0.0


def format_recovery_report(
    summary: RecoveryBenchmarkSummary,
    baseline: ReplayBaseline | None = None,
) -> str:
    lines = [
        "Recovery-setup policy",
        f"  seeds:            {summary.seed_count}",
        f"  score mean:       {summary.average_score:,.0f}",
        f"  score median:     {summary.median_score:,.0f}",
        f"  score min/max:    {summary.min_score:,} / {summary.max_score:,}",
        f"  score stdev:      {summary.stdev_score:,.0f}",
        f"  PCs/game (avg):   {summary.average_pc_count:.1f}",
        f"  longest streak:   {summary.average_longest_pc_streak:.1f}",
        f"  bag PC fraction:  {summary.average_bag_pc_fraction:.2f}",
        f"  bridge overhead:  {summary.average_bridge_overhead:.2f}",
    ]
    if baseline is not None and baseline.count:
        lines += [
            "Replay baseline (data/blitz)",
            f"  replays:          {baseline.count}",
            f"  score mean:       {baseline.mean_score:,.0f}",
            f"  score median:     {baseline.median_score:,.0f}",
            f"  score min/max:    {baseline.min_score:,} / {baseline.max_score:,}",
            f"  score stdev:      {baseline.stdev_score:,.0f}",
        ]
    return "\n".join(lines)


def run_recovery_benchmark(
    seeds: tuple[int, ...],
    *,
    config: RecoveryConfig | None = None,
    queue_len: int = 1_800,
    no_szo: bool = False,
    max_pieces: int = 1_600,
    frame_limit: int = BLITZ_FRAMES,
    progress: "Callable[[int, int, RecoverySeedEvaluation], None] | None" = None,
) -> RecoveryBenchmarkSummary:
    evaluations: list[RecoverySeedEvaluation] = []
    total = len(seeds)
    for index, seed in enumerate(seeds, start=1):
        evaluation = evaluate_recovery_seed(
            seed,
            config=config,
            queue_len=queue_len,
            no_szo=no_szo,
            max_pieces=max_pieces,
            frame_limit=frame_limit,
        )
        evaluations.append(evaluation)
        if progress is not None:
            progress(index, total, evaluation)
    return RecoveryBenchmarkSummary(tuple(evaluations))


def _source_bucket(source: str) -> str:
    return source.split(":", 1)[0]


def _all_step_seconds(evaluations: tuple[BlitzSeedEvaluation, ...]) -> tuple[float, ...]:
    return tuple(
        value
        for evaluation in evaluations
        for value in evaluation.step_seconds
    )


def _milliseconds(seconds: float) -> float:
    return seconds * 1_000.0


def _percentile(values: tuple[float, ...], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile)
    return ordered[index]
