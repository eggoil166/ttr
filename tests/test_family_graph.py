import unittest
from unittest.mock import patch

from ttr.cli import _board_from_blitz_rust_boundary, _parse_blitz_rust_boundary
from ttr.agent.blitz.family_graph import FineNode, Edge, advance_phase, fine_node_from_board, coarse_of_board, closed_set, graph_to_json, graph_from_json, compute_edges, EdgeBudget, explore, ExploreCaps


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


class PhaseArithmeticTests(unittest.TestCase):
    def test_four_line_pc_advances_phase_by_three(self):
        # 4-line PC = 10 pieces, 10 % 7 = 3
        self.assertEqual(advance_phase(1, 4), (1 + 3) % 7)
        self.assertEqual(advance_phase(5, 4), (5 + 3) % 7)

    def test_six_line_pc_advances_phase_by_one(self):
        # 6-line PC = 15 pieces, 15 % 7 = 1
        self.assertEqual(advance_phase(0, 6), 1)
        self.assertEqual(advance_phase(6, 6), 0)

    def test_eight_line_pc_advances_phase_by_six(self):
        # 8-line PC = 20 pieces, 20 % 7 = 6
        self.assertEqual(advance_phase(0, 8), 6)

    def test_odd_height_rejected(self):
        with self.assertRaises(ValueError):
            advance_phase(0, 5)


def _edge(source, landing, coverage=1.0):
    return Edge(
        source=source, opener=("O", 0, 0, True), coverage=coverage, tested=1,
        exact=True, landing=tuple((b, 1) for b in landing), fail_tails=(),
    )


class ClosedSetTests(unittest.TestCase):
    def test_two_cycle_survives(self):
        a, b = ("T", 1), ("I", 4)
        edges = {a: [_edge(a, [b])], b: [_edge(b, [a])]}
        self.assertEqual(closed_set(edges, theta=1.0), {a, b})

    def test_node_landing_outside_set_is_dropped(self):
        a, b, dead = ("T", 1), ("I", 4), ("S", 2)
        edges = {a: [_edge(a, [b])], b: [_edge(b, [dead])]}
        self.assertEqual(closed_set(edges, theta=1.0), set())

    def test_feeder_into_cycle_survives(self):
        a, b, c = ("T", 1), ("I", 4), ("O", 0)
        edges = {a: [_edge(a, [b])], b: [_edge(b, [a])], c: [_edge(c, [a])]}
        self.assertEqual(closed_set(edges, theta=1.0), {a, b, c})

    def test_threshold_excludes_low_coverage_edges(self):
        a, b = ("T", 1), ("I", 4)
        edges = {a: [_edge(a, [b], coverage=0.9)], b: [_edge(b, [a], coverage=1.0)]}
        self.assertEqual(closed_set(edges, theta=0.95), set())
        self.assertEqual(closed_set(edges, theta=0.85), {a, b})


class ProjectionTests(unittest.TestCase):
    def test_osilz_boundary_projects_to_expected_fine_node(self):
        current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
        board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
        node = fine_node_from_board(board)
        self.assertEqual(node.current, "T")
        self.assertIsNone(node.hold)
        self.assertEqual(node.preview, ("O", "S", "I", "L", "Z"))
        self.assertEqual(node.phase, 1)
        self.assertEqual(node.coarse, (None, 1))

    def test_coarse_of_board_matches_fine(self):
        current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
        board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
        self.assertEqual(coarse_of_board(board), (None, 1))


class SerializationTests(unittest.TestCase):
    def test_round_trip_preserves_edges(self):
        a, b = (None, 1), ("T", 4)
        edges = {
            a: [Edge(source=a, opener=("O", 0, 0, True), coverage=0.98, tested=210,
                     exact=True, landing=((b, 207),), fail_tails=("JSZ", "JZS"))],
            b: [Edge(source=b, opener=("T", 0, 6, False), coverage=1.0, tested=60,
                     exact=False, landing=((a, 40), (b, 20)), fail_tails=())],
        }
        restored = graph_from_json(graph_to_json(edges))
        self.assertEqual(restored, edges)


class ComputeEdgesTests(unittest.TestCase):
    def test_osilz_seed_yields_well_formed_edges(self):
        # Tails must be long enough (unseen_length=12) that the PC leaves pieces
        # behind; with too-short tails the final held piece is stranded and the
        # replay fails (coverage collapses to ~0). The tail space is huge at this
        # length so it is sampled (exact=False).
        current, hold, preview, bag_index = _parse_blitz_rust_boundary("T,-,OSILZ,1")
        board = _board_from_blitz_rust_boundary(current, hold, preview, bag_index)
        node = fine_node_from_board(board)
        budget = EdgeBudget(top_k=1, unseen_length=12, tail_samples=15,
                            max_states=20_000, branch_limit=8, candidate_limit=20)
        edges = compute_edges(node, budget=budget)
        self.assertGreaterEqual(len(edges), 1)
        edge = edges[0]
        self.assertEqual(edge.source, (None, 1))
        self.assertEqual(edge.tested, 15)
        self.assertFalse(edge.exact)  # 12-long tail space >> 15 samples
        self.assertGreater(edge.coverage, 0.0)  # replay now succeeds
        self.assertLessEqual(edge.coverage, 1.0)
        covered = round(edge.coverage * edge.tested)
        self.assertEqual(sum(c for _b, c in edge.landing), covered)
        for (h, p), _c in edge.landing:
            self.assertIn(p, range(7))


class ExploreTests(unittest.TestCase):
    def test_bfs_expands_dedups_and_uses_representative_boards(self):
        seed = FineNode(current="T", hold=None, preview=("O", "S", "I", "L", "Z"), phase=1)
        node_b = FineNode(current="S", hold="T", preview=("I", "L", "Z", "J", "O"), phase=4)

        def fake_edges(node, *, budget):
            if node.coarse == (None, 1):
                edge = Edge(source=(None, 1), opener=("O", 0, 0, True), coverage=1.0,
                            tested=1, exact=True, landing=((("T", 4), 1),), fail_tails=())
                return [edge], {("T", 4): node_b}
            if node.coarse == ("T", 4):
                edge = Edge(source=("T", 4), opener=("T", 0, 6, False), coverage=1.0,
                            tested=1, exact=True, landing=(((None, 1), 1),), fail_tails=())
                return [edge], {(None, 1): seed}
            return [], {}

        with patch(
            "ttr.agent.blitz.family_graph._compute_edges_with_boards", side_effect=fake_edges
        ):
            edges = explore(seed, caps=ExploreCaps(max_fine_nodes=10, max_rounds=5))

        self.assertEqual(set(edges), {(None, 1), ("T", 4)})
        self.assertEqual(edges[(None, 1)][0].landing, ((("T", 4), 1),))
        # the cycle back to seed's coarse node must not cause infinite expansion
        self.assertEqual(len(edges[(None, 1)]), 1)


if __name__ == "__main__":
    unittest.main()
