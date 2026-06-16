import unittest

from ttr.board import Board, BOARD_COLS, BOARD_ROWS
from ttr.prng import generate_sequence
from ttr.agent.blitz.value_policy import ValueConfig, choose_value_lock


class ValuePolicyTest(unittest.TestCase):
    def test_returns_a_legal_lock_on_a_fresh_board(self):
        board = Board(generate_sequence(12345, 30))
        lock = choose_value_lock(
            board, score_state=None, config=ValueConfig(beam_depth=2, beam_width=20)
        )
        self.assertIsNotNone(lock)
        self.assertTrue(lock.input_sequence)

    def test_survives_many_pieces_without_returning_none(self):
        from ttr.agent.cost import replay_inputs

        board = Board(generate_sequence(777, 60))
        config = ValueConfig(beam_depth=2, beam_width=20)
        for _ in range(30):
            lock = choose_value_lock(board, score_state=None, config=config)
            self.assertIsNotNone(lock)
            board = replay_inputs(board, lock.input_sequence)
            if board.current is None:
                break


if __name__ == "__main__":
    unittest.main()
