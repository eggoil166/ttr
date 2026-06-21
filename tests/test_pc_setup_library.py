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


if __name__ == "__main__":
    unittest.main()
