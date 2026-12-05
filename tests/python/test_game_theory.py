"""Tests for exact game theory.

The oracle is the minimax theorem and best-response reasoning, both of which can
be evaluated by hand for the small games used here. Where a value is claimed, the
test also checks the optimality condition directly against every pure strategy.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.game_theory import (  # noqa: E402
    GameTheoryError,
    MixedStrategy,
    SaddlePoint,
    ZeroSumGame,
    best_response,
    dominates,
    eliminate_dominated,
    expected_payoff,
    is_nash,
    nash_equilibria_2x2,
    reduce_by_dominance,
)

PENNIES = [[1, -1], [-1, 1]]
RPS = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]


class MixedStrategyTest(unittest.TestCase):
    def test_pure(self):
        strategy = MixedStrategy.pure(1, 3)
        self.assertEqual(strategy.probabilities, (0, 1, 0))
        self.assertTrue(strategy.is_pure())
        self.assertEqual(strategy.pure_index(), 1)

    def test_uniform(self):
        self.assertEqual(MixedStrategy.uniform(2).probabilities, (Fraction(1, 2),) * 2)

    def test_must_sum_to_one(self):
        with self.assertRaises(GameTheoryError):
            MixedStrategy((Fraction(1, 2), Fraction(1, 3)))

    def test_negative_rejected(self):
        with self.assertRaises(GameTheoryError):
            MixedStrategy((Fraction(3, 2), Fraction(-1, 2)))

    def test_empty_rejected(self):
        with self.assertRaises(GameTheoryError):
            MixedStrategy(())

    def test_support(self):
        self.assertEqual(MixedStrategy((0, Fraction(1, 2), Fraction(1, 2))).support(), (1, 2))

    def test_pure_index_requires_purity(self):
        with self.assertRaises(GameTheoryError):
            MixedStrategy.uniform(2).pure_index()

    def test_pure_out_of_range(self):
        with self.assertRaises(GameTheoryError):
            MixedStrategy.pure(3, 2)


class MatrixTest(unittest.TestCase):
    def test_shape_validation(self):
        with self.assertRaises(GameTheoryError):
            ZeroSumGame(matrix=((1, 2), (3,)))

    def test_empty_rejected(self):
        with self.assertRaises(GameTheoryError):
            ZeroSumGame(matrix=())

    def test_float_rejected(self):
        with self.assertRaises(GameTheoryError):
            ZeroSumGame.from_rows([[1.5, 2]])

    def test_labels_validated(self):
        with self.assertRaises(GameTheoryError):
            ZeroSumGame(matrix=((1, 2), (3, 4)), row_labels=("only",))

    def test_payoff_lookup(self):
        self.assertEqual(ZeroSumGame.from_rows([[1, 2], [3, 4]]).payoff(1, 0), 3)

    def test_render(self):
        self.assertIn("zero-sum game", str(ZeroSumGame.from_rows([[1, 2]])))


class SaddleTest(unittest.TestCase):
    def test_maximin_and_minimax(self):
        game = ZeroSumGame.from_rows([[2, 1], [1, 0]])
        self.assertEqual(game.maximin(), 1)
        self.assertEqual(game.minimax(), 1)

    def test_saddle_detected(self):
        game = ZeroSumGame.from_rows([[2, 1], [1, 0]])
        self.assertTrue(game.has_saddle_point())
        self.assertEqual(game.saddle_points(), (SaddlePoint(row=0, column=1, value=1),))

    def test_no_saddle(self):
        self.assertFalse(ZeroSumGame.from_rows(PENNIES).has_saddle_point())
        self.assertEqual(ZeroSumGame.from_rows(PENNIES).saddle_points(), ())

    def test_multiple_saddles(self):
        game = ZeroSumGame.from_rows([[1, 1], [1, 1]])
        self.assertEqual(len(game.saddle_points()), 4)

    def test_saddle_value_is_min_in_row_and_max_in_column(self):
        game = ZeroSumGame.from_rows([[2, 1], [1, 0]])
        for point in game.saddle_points():
            row = game.matrix[point.row]
            column = [r[point.column] for r in game.matrix]
            self.assertEqual(point.value, min(row))
            self.assertEqual(point.value, max(column))

    def test_value_equals_saddle_when_present(self):
        game = ZeroSumGame.from_rows([[5, 2], [3, 1]])
        if game.has_saddle_point():
            self.assertEqual(game.value(), game.maximin())


class ValueTest(unittest.TestCase):
    def test_pennies_value_is_zero(self):
        self.assertEqual(ZeroSumGame.from_rows(PENNIES).value(), 0)

    def test_three_by_three_value_is_six_fifths(self):
        # p*3 = (1-p)*2 gives p = 2/5 and v = 6/5.
        game = ZeroSumGame.from_rows([[3, 0], [0, 2]])
        self.assertEqual(game.value(), Fraction(6, 5))

    def test_rock_paper_scissors_value_is_zero(self):
        self.assertEqual(ZeroSumGame.from_rows(RPS).value(), 0)

    def test_dominant_strategy_game_value(self):
        game = ZeroSumGame.from_rows([[5, 5], [1, 1]])
        self.assertEqual(game.value(), 5)

    def test_value_of_constant_matrix(self):
        self.assertEqual(ZeroSumGame.from_rows([[3, 3], [3, 3]]).value(), 3)

    def test_large_game_refused(self):
        big = [[1] * 9 for _ in range(8)]
        with self.assertRaises(GameTheoryError):
            ZeroSumGame.from_rows(big).value()


class OptimalStrategyTest(unittest.TestCase):
    def test_pennies_uniform(self):
        row, column = ZeroSumGame.from_rows(PENNIES).optimal_strategies()
        self.assertEqual(row.probabilities, (Fraction(1, 2), Fraction(1, 2)))
        self.assertEqual(column.probabilities, (Fraction(1, 2), Fraction(1, 2)))

    def test_rps_uniform(self):
        row, column = ZeroSumGame.from_rows(RPS).optimal_strategies()
        self.assertEqual(row.probabilities, (Fraction(1, 3),) * 3)
        self.assertEqual(column.probabilities, (Fraction(1, 3),) * 3)

    def test_strategies_are_actually_optimal(self):
        for matrix in (PENNIES, RPS, [[3, 0], [0, 2]], [[4, 1], [0, 3]]):
            game = ZeroSumGame.from_rows(matrix)
            row, column = game.optimal_strategies()
            if row is None:
                continue
            self.assertTrue(game.is_optimal_row(row), f"row not optimal for {matrix}")
            self.assertTrue(game.is_optimal_column(column), f"column not optimal for {matrix}")

    def test_row_payoffs_are_constant_on_optimal_support(self):
        game = ZeroSumGame.from_rows([[3, 0], [0, 2]])
        row, _ = game.optimal_strategies()
        payoffs = game.row_payoffs(row)
        self.assertEqual(len(set(payoffs)), 1)
        self.assertEqual(payoffs[0], game.value())

    def test_saddle_game_returns_pure_strategies(self):
        game = ZeroSumGame.from_rows([[2, 1], [1, 0]])
        row, column = game.optimal_strategies()
        self.assertTrue(row.is_pure())
        self.assertTrue(column.is_pure())

    def test_wrong_length_rejected(self):
        game = ZeroSumGame.from_rows(PENNIES)
        with self.assertRaises(GameTheoryError):
            game.is_optimal_row(MixedStrategy.uniform(3))


class DominanceTest(unittest.TestCase):
    def test_strict_dominance(self):
        matrix = [[5, 5], [1, 1]]
        self.assertTrue(dominates(matrix, 0, 1))
        self.assertFalse(dominates(matrix, 1, 0))

    def test_weak_but_not_strict_is_not_dominance(self):
        matrix = [[3, 3], [3, 3]]
        self.assertFalse(dominates(matrix, 0, 1))

    def test_incomparable_rows(self):
        matrix = [[3, 1], [0, 2]]
        self.assertFalse(dominates(matrix, 0, 1))
        self.assertFalse(dominates(matrix, 1, 0))

    def test_elimination_removes_one(self):
        survivors, log = eliminate_dominated([[5, 5], [1, 1]])
        self.assertEqual(survivors, (0,))
        self.assertEqual(log, [(1, 0)])

    def test_elimination_cascades(self):
        matrix = [[9, 9], [5, 5], [1, 1]]
        survivors, log = eliminate_dominated(matrix)
        self.assertEqual(survivors, (0,))
        self.assertEqual(len(log), 2)

    def test_elimination_leaves_incomparable_rows(self):
        survivors, log = eliminate_dominated([[3, 1], [0, 2]])
        self.assertEqual(survivors, (0, 1))
        self.assertEqual(log, [])

    def test_elimination_never_empties_the_game(self):
        survivors, _ = eliminate_dominated([[5, 5], [1, 1]])
        self.assertGreaterEqual(len(survivors), 1)

    def test_reduce_by_dominance(self):
        reduced = reduce_by_dominance([[5, 5], [1, 1]])
        self.assertEqual(reduced.matrix, ((5, 5),))

    def test_float_rejected(self):
        with self.assertRaises(GameTheoryError):
            dominates([[1.0, 2]], 0, 0)

    def test_bad_index(self):
        with self.assertRaises(GameTheoryError):
            dominates([[1, 2]], 0, 5)


class NashTest(unittest.TestCase):
    def prisoners_dilemma(self):
        return [[3, 0], [5, 1]], [[3, 5], [0, 1]]

    def test_prisoners_dilemma_is_defect_defect(self):
        rows, columns = self.prisoners_dilemma()
        equilibria = nash_equilibria_2x2(rows, columns)
        self.assertEqual(len(equilibria), 1)
        row, column = equilibria[0]
        self.assertEqual(row.pure_index(), 1)
        self.assertEqual(column.pure_index(), 1)

    def test_coordination_game_has_two_pure_and_one_mixed(self):
        matrix = [[2, 0], [0, 1]]
        equilibria = nash_equilibria_2x2(matrix, matrix)
        self.assertEqual(len(equilibria), 3)
        mixed = [pair for pair in equilibria if not pair[0].is_pure()]
        self.assertEqual(len(mixed), 1)
        self.assertEqual(mixed[0][0].probabilities, (Fraction(1, 3), Fraction(2, 3)))

    def test_pennies_has_only_the_mixed_equilibrium(self):
        equilibria = nash_equilibria_2x2(PENNIES, [[-1, 1], [1, -1]])
        self.assertEqual(len(equilibria), 1)
        self.assertFalse(equilibria[0][0].is_pure())

    def test_mixed_equilibrium_passes_best_response_test(self):
        matrix = [[2, 0], [0, 1]]
        for row, column in nash_equilibria_2x2(matrix, matrix):
            self.assertTrue(is_nash(matrix, matrix, row, column))

    def test_not_nash_when_one_player_can_deviate(self):
        rows, columns = self.prisoners_dilemma()
        self.assertFalse(
            is_nash(rows, columns, MixedStrategy.pure(0, 2), MixedStrategy.pure(0, 2))
        )

    def test_incompatible_shapes_rejected(self):
        with self.assertRaises(GameTheoryError):
            is_nash([[1, 2]], [[1, 2], [3, 4]], MixedStrategy.pure(0, 1),
                    MixedStrategy.pure(0, 2))

    def test_wrong_size_rejected(self):
        with self.assertRaises(GameTheoryError):
            nash_equilibria_2x2([[1, 2, 3]] * 2, [[1, 2, 3]] * 2)

    def test_best_response(self):
        index, value = best_response(MixedStrategy.pure(0, 2), [[1, 5], [3, 2]])
        self.assertEqual(index, 1)
        self.assertEqual(value, Fraction(3))

    def test_best_response_from_mixed_opponent(self):
        opponent = MixedStrategy((Fraction(1, 2), Fraction(1, 2)))
        index, value = best_response(opponent, [[4, 0], [0, 0]])
        self.assertEqual(index, 0)
        self.assertEqual(value, 2)

    def test_expected_payoff(self):
        payoff = expected_payoff(
            MixedStrategy.pure(0, 2),
            MixedStrategy.pure(1, 2),
            [[1, 5], [3, 2]],
        )
        self.assertEqual(payoff, 5)

    def test_expected_payoff_of_uniform_pennies_is_zero(self):
        half = MixedStrategy((Fraction(1, 2), Fraction(1, 2)))
        self.assertEqual(expected_payoff(half, half, PENNIES), 0)

    def test_expected_payoff_wrong_shape(self):
        with self.assertRaises(GameTheoryError):
            expected_payoff(MixedStrategy.uniform(3), MixedStrategy.uniform(2), PENNIES)


class PropertyTest(unittest.TestCase):
    def test_value_between_min_and_max_entry(self):
        for matrix in (PENNIES, RPS, [[3, 0], [0, 2]], [[4, 1], [0, 3]]):
            game = ZeroSumGame.from_rows(matrix)
            entries = [value for row in game.matrix for value in row]
            self.assertGreaterEqual(game.value(), min(entries))
            self.assertLessEqual(game.value(), max(entries))

    def test_maximin_bounded_by_value(self):
        for matrix in (PENNIES, RPS, [[3, 0], [0, 2]]):
            game = ZeroSumGame.from_rows(matrix)
            self.assertLessEqual(game.maximin(), game.value())

    def test_repeated_calls_agree(self):
        game = ZeroSumGame.from_rows(RPS)
        self.assertEqual(game.value(), game.value())

    def test_no_floats_in_results(self):
        game = ZeroSumGame.from_rows([[3, 0], [0, 2]])
        self.assertIsInstance(game.value(), Fraction)
        row, _ = game.optimal_strategies()
        self.assertTrue(all(isinstance(value, Fraction) for value in row.probabilities))


if __name__ == "__main__":
    unittest.main()
