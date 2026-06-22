import unittest

from ttr.board import Board
from ttr.agent.cost import replay_inputs
from ttr.agent.blitz.pc_setup_library import (
    TemplateKey,
    SetupTemplate,
    canonical_key,
)

_QUEUE = ["I", "L", "J", "O", "T", "S", "Z"] * 6


def _low_board():
    # One flat I-piece hard-dropped: height 1, nothing above the bottom region.
    return replay_inputs(Board(list(_QUEUE)), ("hardDrop",))


class CanonicalKeyTest(unittest.TestCase):
    def test_low_board_has_key(self):
        key = canonical_key(_low_board(), region_lines=6)
        self.assertIsNotNone(key)
        self.assertIsInstance(key.mask, int)
        self.assertGreater(key.mask, 0)

    def test_same_board_same_key(self):
        b = _low_board()
        self.assertEqual(
            canonical_key(b, region_lines=6), canonical_key(b, region_lines=6)
        )

    def test_above_region_returns_none(self):
        # Build a board with a column of height >= 2, then with region_lines=1
        # (only the bottom row is the region) any cell above row 39 -> mask None.
        b = _low_board()
        # Drop an O piece against the left wall to create a height-2 column.
        b2 = replay_inputs(b, ("moveLeft", "moveLeft", "moveLeft", "moveLeft", "hardDrop"))
        self.assertIsNone(canonical_key(b2, region_lines=1))

    def test_template_key_is_hashable_and_frozen(self):
        k = TemplateKey(mask=5, hold="O", phase=3)
        d = {k: 1}
        self.assertEqual(d[TemplateKey(mask=5, hold="O", phase=3)], 1)

    def test_differing_hold_phase_mask_give_different_keys(self):
        base = TemplateKey(mask=5, hold="O", phase=2)
        self.assertNotEqual(base, TemplateKey(mask=9, hold="O", phase=2))
        self.assertNotEqual(base, TemplateKey(mask=5, hold="I", phase=2))
        self.assertNotEqual(base, TemplateKey(mask=5, hold="O", phase=3))

    def test_setup_template_fields(self):
        t = SetupTemplate(
            key=TemplateKey(mask=5, hold="O", phase=3),
            witness_plan=(("hardDrop",), ("moveLeft", "hardDrop")),
            coverage=1.0,
            occurrences=2,
            visible_sample=("O", "J", ("S", "T", "L", "Z", "O")),
        )
        self.assertEqual(t.coverage, 1.0)
        self.assertEqual(t.occurrences, 2)


import tempfile
from pathlib import Path
from ttr.agent.blitz.pc_setup_library import save_library, load_library


class SaveLoadTest(unittest.TestCase):
    def _templates(self):
        return [
            SetupTemplate(
                key=TemplateKey(mask=(1 << 45) + 7, hold="O", phase=3),
                witness_plan=(("hardDrop",), ("moveLeft", "hardDrop")),
                coverage=1.0,
                occurrences=2,
                visible_sample=("O", "J", ("S", "T", "L", "Z", "O")),
            ),
            SetupTemplate(
                key=TemplateKey(mask=42, hold=None, phase=0),
                witness_plan=(("hardDrop",),),
                coverage=0.97,
                occurrences=1,
                visible_sample=(None, "I", ("L", "J", "O", "T", "S")),
            ),
        ]

    def test_round_trip_preserves_everything(self):
        templates = self._templates()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lib.json"
            save_library(templates, path)
            loaded = load_library(path)
        self.assertEqual(len(loaded), 2)
        big = loaded[TemplateKey(mask=(1 << 45) + 7, hold="O", phase=3)]
        self.assertEqual(big.coverage, 1.0)
        self.assertEqual(big.occurrences, 2)
        self.assertEqual(big.witness_plan, (("hardDrop",), ("moveLeft", "hardDrop")))
        self.assertEqual(big.visible_sample, ("O", "J", ("S", "T", "L", "Z", "O")))
        small = loaded[TemplateKey(mask=42, hold=None, phase=0)]
        self.assertIsNone(small.key.hold)
        self.assertEqual(small.witness_plan, (("hardDrop",),))

    def test_load_returns_dict_keyed_by_templatekey(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "lib.json"
            save_library(self._templates(), path)
            loaded = load_library(path)
        self.assertIsInstance(loaded, dict)
        for k in loaded:
            self.assertIsInstance(k, TemplateKey)


from ttr.agent.blitz.pc_setup_library import (
    aggregate_templates,
    analyze_recurrence,
    RecurrenceStats,
)


class AggregateAnalyzeTest(unittest.TestCase):
    def _rec(self, mask, cov):
        return SetupTemplate(
            key=TemplateKey(mask=mask, hold="O", phase=1),
            witness_plan=(("hardDrop",),),
            coverage=cov,
            occurrences=1,
            visible_sample=("O", "J", ("S", "T", "L", "Z", "O")),
        )

    def test_aggregate_collapses_same_key_sums_occurrences_keeps_max_cov(self):
        out = aggregate_templates([self._rec(5, 0.96), self._rec(5, 1.0), self._rec(9, 0.97)])
        self.assertEqual(len(out), 2)
        by_mask = {t.key.mask: t for t in out}
        self.assertEqual(by_mask[5].occurrences, 2)
        self.assertEqual(by_mask[5].coverage, 1.0)
        self.assertEqual(by_mask[9].occurrences, 1)

    def test_analyze_recurrence_math(self):
        templates = [
            SetupTemplate(TemplateKey(5, "O", 1), (("hardDrop",),), 1.0, 3,
                          ("O", "J", ())),
            SetupTemplate(TemplateKey(9, "I", 0), (("hardDrop",),), 0.96, 1,
                          (None, "I", ())),
        ]
        stats = analyze_recurrence(templates)
        self.assertIsInstance(stats, RecurrenceStats)
        self.assertEqual(stats.distinct_keys, 2)
        self.assertEqual(stats.total_residues_kept, 4)  # 3 + 1
        self.assertEqual(stats.max_occurrences, 3)
        self.assertAlmostEqual(stats.mean_occurrences, 2.0)
        self.assertAlmostEqual(stats.coverage_min, 0.96)
        self.assertAlmostEqual(stats.coverage_mean, 0.98)

    def test_analyze_recurrence_empty(self):
        stats = analyze_recurrence([])
        self.assertEqual(stats.distinct_keys, 0)
        self.assertEqual(stats.total_residues_kept, 0)
        self.assertEqual(stats.mean_occurrences, 0.0)


from ttr.agent.blitz.pc_setup_library import _residue_template, harvest_templates
from ttr.agent.blitz.recovery import RecoveryConfig


class _FakeCand:
    def __init__(self, prob):
        self.lock = None
        self.solved_probability = prob


class _FakeLock:
    def __init__(self, seq):
        self.input_sequence = seq


class _FakeResult:
    def __init__(self):
        self.bridge_locks = (_FakeLock(("moveLeft", "hardDrop")),)
        self.pc_locks = (_FakeLock(("hardDrop",)),)


class ResidueTemplateTest(unittest.TestCase):
    def _kwargs(self):
        return dict(
            region_lines=6,
            coverage_threshold=0.95,
            rank_kwargs={},
            witness_kwargs={},
            witness_preview=11,
        )

    def test_builds_template_on_high_coverage_and_solve(self):
        t = _residue_template(
            _low_board(),
            rank_fn=lambda board, **k: (_FakeCand(1.0),),
            solve_fn=lambda board, **k: _FakeResult(),
            **self._kwargs(),
        )
        self.assertIsNotNone(t)
        self.assertEqual(t.coverage, 1.0)
        self.assertEqual(t.occurrences, 1)
        self.assertEqual(
            t.witness_plan, (("moveLeft", "hardDrop"), ("hardDrop",))
        )

    def test_below_threshold_returns_none(self):
        t = _residue_template(
            _low_board(),
            rank_fn=lambda board, **k: (_FakeCand(0.5),),
            solve_fn=lambda board, **k: _FakeResult(),
            **self._kwargs(),
        )
        self.assertIsNone(t)

    def test_no_witness_returns_none(self):
        t = _residue_template(
            _low_board(),
            rank_fn=lambda board, **k: (_FakeCand(1.0),),
            solve_fn=lambda board, **k: None,
            **self._kwargs(),
        )
        self.assertIsNone(t)

    def test_empty_candidates_returns_none(self):
        t = _residue_template(
            _low_board(),
            rank_fn=lambda board, **k: (),
            solve_fn=lambda board, **k: _FakeResult(),
            **self._kwargs(),
        )
        self.assertIsNone(t)


class HarvestSmokeTest(unittest.TestCase):
    """Slow: real solver at tiny budget. Asserts the pipeline runs end-to-end."""

    def test_harvest_runs_end_to_end(self):
        config = RecoveryConfig()
        rank_kwargs = dict(
            unseen_length=3, continuation_limit=4, first_candidate_limit=6,
            max_bridge_locks=2, preview_pieces=5, pc_max_states=400,
            pc_candidate_limit=8,
        )
        witness_kwargs = dict(max_bridge_locks=2, pc_max_states=400)
        templates = harvest_templates(
            [255808013], config,
            region_lines=6, coverage_threshold=0.95,
            rank_kwargs=rank_kwargs, witness_kwargs=witness_kwargs,
            witness_preview=7, max_pieces=30, stride=10, target=1,
        )
        self.assertIsInstance(templates, list)
        for t in templates:
            self.assertTrue(all(isinstance(seq, tuple) for seq in t.witness_plan))
            self.assertGreaterEqual(t.coverage, 0.95)


if __name__ == "__main__":
    unittest.main()
