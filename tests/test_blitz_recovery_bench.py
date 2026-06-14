import unittest
from pathlib import Path

from ttr.agent.blitz.benchmark import load_replay_baseline


class ReplayBaselineTest(unittest.TestCase):
    def test_loads_data_blitz_distribution(self):
        baseline = load_replay_baseline(Path("data/blitz"))
        self.assertGreater(baseline.count, 0)
        self.assertGreater(baseline.max_score, 0)
        self.assertLessEqual(baseline.min_score, baseline.max_score)
        # Every entry carries a seed and score.
        for entry in baseline.entries:
            self.assertIsInstance(entry.seed, int)
            self.assertIsInstance(entry.score, int)


# Append to tests/test_blitz_recovery_bench.py
from ttr.agent.blitz.benchmark import evaluate_recovery_seed, run_recovery_benchmark
from ttr.agent.blitz.recovery import RecoveryConfig


_FAST = RecoveryConfig(
    pc_max_states=400,
    pc_tail_limit=4,
    bridge_unseen_length=3,
    bridge_tail_limit=4,
    fallback_width=20,
)


class RecoveryEvaluationTest(unittest.TestCase):
    """Slow: real solver at a tiny budget, capped piece count."""

    def test_single_seed_produces_score_and_sustain_stats(self):
        evaluation = evaluate_recovery_seed(
            12345, config=_FAST, max_pieces=40, frame_limit=2_000
        )
        self.assertGreaterEqual(evaluation.score, 0)
        self.assertGreaterEqual(evaluation.pc_count, 0)
        self.assertGreaterEqual(evaluation.longest_pc_streak, 0)
        self.assertGreaterEqual(evaluation.bag_pc_fraction, 0.0)
        self.assertLessEqual(evaluation.bag_pc_fraction, 1.0)

    def test_benchmark_aggregates_two_seeds(self):
        summary = run_recovery_benchmark(
            (12345, 999), config=_FAST, max_pieces=40, frame_limit=2_000
        )
        self.assertEqual(summary.seed_count, 2)
        self.assertGreaterEqual(summary.average_score, 0.0)
        self.assertGreaterEqual(summary.average_pc_count, 0.0)


if __name__ == "__main__":
    unittest.main()
