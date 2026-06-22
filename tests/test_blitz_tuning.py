import unittest

from ttr.agent.blitz.tuning import BlitzTuning
from ttr.agent.blitz.recovery import RecoveryConfig


class BlitzTuningTest(unittest.TestCase):
    def test_defaults_match_recovery_defaults(self):
        cfg = BlitzTuning().to_recovery_config()
        ref = RecoveryConfig()
        self.assertEqual(cfg.pc_trigger_height, ref.pc_trigger_height)
        self.assertEqual(cfg.pc_reentry_cooldown, ref.pc_reentry_cooldown)
        self.assertEqual(cfg.pc_reentry_bridge_locks, ref.pc_reentry_bridge_locks)
        self.assertEqual(cfg.value_config.beam_depth, 3)

    def test_overrides_flow_into_nested_configs(self):
        cfg = BlitzTuning(
            pc_trigger_height=4,
            pc_reentry_cooldown=10,
            beam_depth=2,
            tslot_ready=200.0,
        ).to_recovery_config()
        self.assertEqual(cfg.pc_trigger_height, 4)
        self.assertEqual(cfg.pc_reentry_cooldown, 10)
        self.assertEqual(cfg.value_config.beam_depth, 2)
        self.assertEqual(cfg.value_config.weights.tslot_ready, 200.0)

    def test_feasibility_mode_flows(self):
        cfg = BlitzTuning().to_recovery_config()
        self.assertEqual(cfg.pc_feasibility_mode, "parity_piececount")
        cfg2 = BlitzTuning(pc_feasibility_mode="off").to_recovery_config()
        self.assertEqual(cfg2.pc_feasibility_mode, "off")

    def test_reentry_coverage_knobs_flow(self):
        cfg = BlitzTuning().to_recovery_config()
        self.assertAlmostEqual(cfg.pc_reentry_min_coverage, 1.1)  # screen OFF default
        self.assertEqual(cfg.pc_reentry_screen_tails, 24)
        cfg2 = BlitzTuning(
            pc_reentry_min_coverage=0.9, pc_reentry_screen_tails=40
        ).to_recovery_config()
        self.assertAlmostEqual(cfg2.pc_reentry_min_coverage, 0.9)
        self.assertEqual(cfg2.pc_reentry_screen_tails, 40)


if __name__ == "__main__":
    unittest.main()
