import unittest

from ttr.agent.blitz.recovery import RecoveryConfig, RecoveryDecision, RecoveryLanding


class RecoveryDataTypesTest(unittest.TestCase):
    def test_config_defaults_are_small_and_sane(self):
        config = RecoveryConfig()
        self.assertGreater(config.pc_max_locks, 0)
        self.assertGreater(config.pc_max_lines, 0)
        self.assertGreaterEqual(config.bridge_unseen_length, 0)
        self.assertTrue(config.allow_hold)
        # Phase-2 seam present but off by default.
        self.assertIsNone(config.value_fn)

    def test_landing_holds_hold_and_phase(self):
        landing = RecoveryLanding(hold="O", bag_index=3)
        self.assertEqual(landing.hold, "O")
        self.assertEqual(landing.bag_index, 3)

    def test_decision_exposes_inputs(self):
        landing = RecoveryLanding(hold=None, bag_index=0)
        decision = RecoveryDecision(
            lock=_FakeLock(("hardDrop",)),
            source="pc",
            pc_plan=None,
            landing=landing,
        )
        self.assertEqual(decision.inputs, ("hardDrop",))
        self.assertEqual(decision.source, "pc")


class _FakeLock:
    def __init__(self, inputs):
        self.input_sequence = inputs


if __name__ == "__main__":
    unittest.main()
