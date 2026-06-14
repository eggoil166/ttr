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


if __name__ == "__main__":
    unittest.main()
