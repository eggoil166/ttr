import unittest

from ttr.agent.blitz.family_graph import FineNode, Edge


class DataModelTests(unittest.TestCase):
    def test_fine_node_projects_to_coarse_hold_phase(self):
        node = FineNode(current="T", hold=None, preview=("O", "S", "I", "L", "Z"), phase=1)
        self.assertEqual(node.coarse, (None, 1))

    def test_fine_node_with_hold(self):
        node = FineNode(current="S", hold="T", preview=("I", "L", "Z", "J", "O"), phase=4)
        self.assertEqual(node.coarse, ("T", 4))

    def test_edge_is_hashable_and_holds_landing(self):
        edge = Edge(
            source=(None, 1), opener=("O", 0, 0, True), coverage=1.0, tested=210,
            exact=True, landing=((("T", 4), 207),), fail_tails=("JSZ",),
        )
        self.assertEqual(edge.coverage, 1.0)
        self.assertEqual(edge.landing[0], (("T", 4), 207))
        self.assertIsInstance(hash(edge), int)


if __name__ == "__main__":
    unittest.main()
