"""Exact linear algebra: every answer is checked against an independent method."""

from __future__ import annotations

import itertools
import random
import unittest
from fractions import Fraction

from ultron_core.exact_linear_algebra import (
    DimensionError,
    LinearAlgebraError,
    Matrix,
    SingularMatrixError,
    check_determinant,
    check_inverse,
    check_solution,
    determinant,
    identity,
    rational_roots,
    solve,
    zero,
)


def permutation_determinant(grid: list[list[int]]) -> Fraction:
    """Leibniz expansion - a second, independent determinant algorithm.

    Slow and useless in practice, which is exactly why it is a good oracle: it
    shares no code with the elimination path under test.
    """
    size = len(grid)
    total = Fraction(0)
    for permutation in itertools.permutations(range(size)):
        inversions = sum(
            1 for i in range(size) for j in range(i + 1, size)
            if permutation[i] > permutation[j]
        )
        product = Fraction(1)
        for row, column in enumerate(permutation):
            product *= grid[row][column]
        total += (-1) ** inversions * product
    return total


class ConstructionTests(unittest.TestCase):
    def test_accepts_integers_and_fractions(self):
        matrix = Matrix([[1, Fraction(1, 2)], [0, -3]])
        self.assertEqual(matrix[0, 1], Fraction(1, 2))
        self.assertEqual(matrix.shape, (2, 2))

    def test_refuses_floats_rather_than_silently_converting(self):
        with self.assertRaises(TypeError):
            Matrix([[0.1]])

    def test_refuses_bools(self):
        with self.assertRaises(TypeError):
            Matrix([[True]])

    def test_refuses_ragged_rows(self):
        with self.assertRaises(DimensionError):
            Matrix([[1, 2], [3]])

    def test_refuses_oversized_dimensions(self):
        with self.assertRaises(ValueError):
            identity(13)

    def test_indexing_is_bounds_checked(self):
        matrix = identity(2)
        with self.assertRaises(IndexError):
            matrix[2, 0]
        with self.assertRaises(TypeError):
            matrix["a"]

    def test_equality_and_hash_follow_content(self):
        self.assertEqual(Matrix([[1, 2]]), Matrix([[1, 2]]))
        self.assertEqual(hash(Matrix([[1, 2]])), hash(Matrix([[1, 2]])))
        self.assertNotEqual(Matrix([[1, 2]]), Matrix([[1], [2]]))

    def test_immutable(self):
        matrix = identity(2)
        with self.assertRaises(AttributeError):
            matrix._rows = 5


class DeterminantTests(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(determinant(Matrix([[1, 2], [3, 4]])), -2)
        self.assertEqual(determinant(identity(5)), 1)
        self.assertEqual(determinant(zero(3, 3)), 0)
        self.assertEqual(
            determinant(Matrix([[6, 1, 1], [4, -2, 5], [2, 8, 7]])), -306
        )

    def test_rational_entries(self):
        matrix = Matrix([[Fraction(1, 2), Fraction(1, 3)],
                         [Fraction(1, 4), Fraction(1, 5)]])
        # 1/10 - 1/12 = 1/60
        self.assertEqual(matrix.determinant(), Fraction(1, 60))

    def test_matches_the_leibniz_expansion_on_random_integer_matrices(self):
        rng = random.Random(4)
        for size in (1, 2, 3, 4):
            for _ in range(12):
                grid = [[rng.randrange(-6, 7) for _ in range(size)] for _ in range(size)]
                self.assertEqual(
                    Matrix(grid).determinant(),
                    permutation_determinant(grid),
                    f"disagreement on {grid}",
                )

    def test_singular_when_one_row_is_a_multiple_of_another(self):
        self.assertEqual(Matrix([[1, 2, 3], [2, 4, 6], [0, 1, 1]]).determinant(), 0)

    def test_multiplicative(self):
        rng = random.Random(11)
        for _ in range(10):
            left = Matrix([[rng.randrange(-4, 5) for _ in range(3)] for _ in range(3)])
            right = Matrix([[rng.randrange(-4, 5) for _ in range(3)] for _ in range(3)])
            self.assertEqual(
                (left.matmul(right)).determinant(),
                left.determinant() * right.determinant(),
            )

    def test_transpose_and_inverse_preserve_it(self):
        matrix = Matrix([[2, 0, 1], [1, 3, 0], [0, 1, 4]])
        self.assertEqual(matrix.transpose().determinant(), matrix.determinant())
        self.assertEqual(matrix.inverse().determinant(), 1 / matrix.determinant())

    def test_row_swap_flips_the_sign(self):
        matrix = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 10]])
        swapped = Matrix([matrix[1], matrix[0], matrix[2]])
        self.assertEqual(swapped.determinant(), -matrix.determinant())

    def test_non_square_is_refused(self):
        with self.assertRaises(DimensionError):
            Matrix([[1, 2, 3], [4, 5, 6]]).determinant()


class RREFTests(unittest.TestCase):
    def test_rank_and_pivots(self):
        matrix = Matrix([[1, 2, 3], [2, 4, 6], [1, 1, 1]])
        result = matrix.rref()
        self.assertEqual(result.rank, 2)
        self.assertEqual(result.pivots, (0, 1))
        self.assertEqual(result.free_columns, (2,))

    def test_rref_is_idempotent(self):
        matrix = Matrix([[2, 1, -1], [-3, -1, 2], [-2, 1, 2]])
        once = matrix.rref().matrix
        self.assertEqual(once.rref().matrix, once)

    def test_identity_stays_identity(self):
        self.assertTrue(identity(4).rref().matrix.is_identity())

    def test_zero_matrix_has_rank_zero(self):
        self.assertEqual(zero(3, 4).rank(), 0)

    def test_row_space_and_column_space_rank_agree(self):
        rng = random.Random(21)
        for _ in range(8):
            matrix = Matrix([[rng.randrange(-3, 4) for _ in range(4)] for _ in range(3)])
            self.assertEqual(matrix.rank(), matrix.transpose().rank())


class NullspaceTests(unittest.TestCase):
    def test_every_basis_vector_is_annihilated(self):
        matrix = Matrix([[1, 2, 3], [2, 4, 6]])
        basis = matrix.nullspace_basis()
        self.assertEqual(len(basis), 2)
        for vector in basis:
            product = [sum(matrix[r, c] * vector[c] for c in range(3)) for r in range(2)]
            self.assertEqual(product, [0, 0])

    def test_full_rank_has_trivial_kernel(self):
        self.assertEqual(identity(3).nullspace_basis(), ())

    def test_basis_size_is_columns_minus_rank(self):
        matrix = Matrix([[1, 0, 2, 0], [0, 1, 0, 3]])
        self.assertEqual(len(matrix.nullspace_basis()), 4 - matrix.rank())


class InverseTests(unittest.TestCase):
    def test_round_trip_on_random_invertible_matrices(self):
        rng = random.Random(7)
        checked = 0
        while checked < 12:
            grid = [[rng.randrange(-5, 6) for _ in range(3)] for _ in range(3)]
            matrix = Matrix(grid)
            if matrix.determinant() == 0:
                continue
            self.assertTrue(matrix.matmul(matrix.inverse()).is_identity())
            self.assertTrue(matrix.inverse().matmul(matrix).is_identity())
            checked += 1

    def test_singular_is_refused(self):
        with self.assertRaises(SingularMatrixError):
            Matrix([[1, 2], [2, 4]]).inverse()

    def test_fractional_inverse(self):
        matrix = Matrix([[1, 2], [3, 4]])
        self.assertEqual(matrix.inverse(), Matrix([[-2, 1], [Fraction(3, 2), Fraction(-1, 2)]]))

    def test_non_square_is_refused(self):
        with self.assertRaises(DimensionError):
            Matrix([[1, 2, 3], [4, 5, 6]]).inverse()


class SolveTests(unittest.TestCase):
    def test_unique_solution(self):
        solution = solve(Matrix([[2, 1], [1, 3]]), [5, 10])
        self.assertEqual(solution, (Fraction(1), Fraction(3)))

    def test_inconsistent_system_is_reported_not_raised(self):
        report = Matrix([[1, 1], [2, 2]]).solve_report([1, 3])
        self.assertEqual(report.status, "inconsistent")
        self.assertIsNone(report.particular)
        self.assertFalse(report.has_solution)

    def test_underdetermined_system_reports_a_family(self):
        report = Matrix([[1, 1, 1]]).solve_report([3])
        self.assertEqual(report.status, "underdetermined")
        self.assertEqual(len(report.nullspace), 2)
        total = sum(report.particular)
        self.assertEqual(total, 3)

    def test_solve_raises_for_non_unique_systems(self):
        with self.assertRaises(SingularMatrixError):
            Matrix([[1, 1], [2, 2]]).solve([1, 3])
        with self.assertRaises(SingularMatrixError):
            Matrix([[1, 1, 1]]).solve([3])

    def test_right_hand_side_length_is_checked(self):
        with self.assertRaises(DimensionError):
            Matrix([[1, 0], [0, 1]]).solve([1])

    def test_matches_back_substitution_on_random_systems(self):
        rng = random.Random(3)
        for _ in range(10):
            grid = [[rng.randrange(-4, 5) for _ in range(3)] for _ in range(3)]
            matrix = Matrix(grid)
            if matrix.determinant() == 0:
                continue
            rhs = [rng.randrange(-5, 6) for _ in range(3)]
            solution = matrix.solve(rhs)
            for row in range(3):
                self.assertEqual(
                    sum(matrix[row, c] * solution[c] for c in range(3)), rhs[row]
                )


class CharacteristicPolynomialTests(unittest.TestCase):
    def test_two_by_two_closed_form(self):
        matrix = Matrix([[a + 0 for a in (2, 1)], [3, 4]])
        # x^2 - 6x + 5
        self.assertEqual(matrix.characteristic_polynomial(),
                         (Fraction(5), Fraction(-6), Fraction(1)))

    def test_leading_coefficient_is_one_and_degree_matches(self):
        for size in (1, 2, 3, 4):
            coefficients = identity(size).scale(2).characteristic_polynomial()
            self.assertEqual(len(coefficients), size + 1)
            self.assertEqual(coefficients[-1], 1)

    def test_cayley_hamilton_holds(self):
        rng = random.Random(5)
        for _ in range(6):
            matrix = Matrix([[rng.randrange(-4, 5) for _ in range(3)] for _ in range(3)])
            coefficients = matrix.characteristic_polynomial()
            total = zero(3, 3)
            for power, coefficient in enumerate(coefficients):
                total = total + matrix.power(power).scale(coefficient)
            self.assertTrue(total.is_zero(), f"Cayley-Hamilton failed for {matrix}")

    def test_rational_eigenvalues(self):
        # eigenvalues 1, 2, 3
        matrix = Matrix([[1, 0, 0], [0, 2, 0], [0, 0, 3]])
        self.assertEqual(matrix.rational_eigenvalues(), (1, 2, 3))

    def test_irrational_eigenvalues_are_absent_not_approximated(self):
        # x^2 - 2 = 0 has no rational root
        self.assertEqual(Matrix([[0, 2], [1, 0]]).rational_eigenvalues(), ())

    def test_repeated_root_keeps_its_multiplicity(self):
        self.assertEqual(Matrix([[2, 0], [0, 2]]).rational_eigenvalues(), (2, 2))


class RationalRootTests(unittest.TestCase):
    def test_finds_all_rational_roots_including_fractions(self):
        # 6x^2 - 5x + 1 = (2x - 1)(3x - 1)
        self.assertEqual(rational_roots([1, -5, 6]), (Fraction(1, 3), Fraction(1, 2)))

    def test_zero_is_a_root(self):
        self.assertEqual(rational_roots([0, 1]), (0,))

    def test_no_rational_roots(self):
        self.assertEqual(rational_roots([1, 0, 1]), ())

    def test_constant_polynomial_has_no_roots(self):
        self.assertEqual(rational_roots([5]), ())


class CheckingTests(unittest.TestCase):
    def test_a_correct_claim_passes(self):
        matrix = Matrix([[2, 1], [1, 3]])
        self.assertEqual(check_determinant(matrix, 5), 5)
        check_inverse(matrix, matrix.inverse())
        check_solution(matrix, [5, 10], [Fraction(1), Fraction(3)])

    def test_a_wrong_determinant_is_caught(self):
        with self.assertRaisesRegex(LinearAlgebraError, "is not"):
            check_determinant(Matrix([[1, 2], [3, 4]]), -3)

    def test_a_wrong_inverse_is_caught(self):
        with self.assertRaisesRegex(LinearAlgebraError, "not an inverse"):
            check_inverse(Matrix([[1, 2], [3, 4]]), Matrix([[1, 0], [0, 1]]))

    def test_a_wrong_solution_is_caught(self):
        with self.assertRaisesRegex(LinearAlgebraError, "does not satisfy"):
            check_solution(Matrix([[1, 0], [0, 1]]), [1, 2], [1, 3])


if __name__ == "__main__":
    unittest.main()
