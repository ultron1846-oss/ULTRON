"""Number theory: brute-force oracles wherever a brute-force oracle exists."""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from ultron_core.number_theory import (
    NumberTheoryError,
    best_rational_approximation,
    classify,
    convergents,
    crt,
    continued_fraction,
    divisor_count,
    divisor_sum,
    divisors,
    extended_gcd,
    factorize,
    from_continued_fraction,
    gcd,
    integer_sqrt,
    is_perfect_square,
    is_prime,
    jacobi_symbol,
    lcm,
    legendre_symbol,
    modular_inverse,
    modular_sqrt,
    mobius,
    next_prime,
    prime_sieve,
    quadratic_residues,
    solve_congruence,
    totient,
    valuation,
)


def trial_divisors(value: int) -> list[int]:
    """The slow, obvious oracle for `divisors`."""
    return [candidate for candidate in range(1, value + 1) if value % candidate == 0]


class PrimalityTests(unittest.TestCase):
    def test_agrees_with_trial_division_up_to_2000(self):
        for candidate in range(0, 2000):
            expected = candidate >= 2 and all(
                candidate % d for d in range(2, math.isqrt(candidate) + 1)
            )
            self.assertEqual(is_prime(candidate), expected, f"disagreement at {candidate}")

    def test_large_known_primes(self):
        for prime in (2 ** 31 - 1, 2 ** 61 - 1, 1000000007, 32416190071):
            self.assertTrue(is_prime(prime), prime)

    def test_large_known_composites(self):
        for composite in (2 ** 61 + 1, 1000000007 * 3, 3215031751):
            self.assertFalse(is_prime(composite), composite)

    def test_carmichael_numbers_are_composites(self):
        for carmichael in (561, 1105, 1729, 2465, 2821, 6601):
            self.assertFalse(is_prime(carmichael), carmichael)

    def test_negative_and_small_values(self):
        self.assertFalse(is_prime(-7))
        self.assertFalse(is_prime(0))
        self.assertFalse(is_prime(1))

    def test_next_prime(self):
        self.assertEqual(next_prime(1), 2)
        self.assertEqual(next_prime(2), 3)
        self.assertEqual(next_prime(89), 97)

    def test_sieve_matches_primality(self):
        primes = prime_sieve(500)
        self.assertEqual(primes, [n for n in range(2, 500) if is_prime(n)])


class FactorisationTests(unittest.TestCase):
    def test_small_factorisations(self):
        self.assertEqual(factorize(1), {})
        self.assertEqual(factorize(12), {2: 2, 3: 1})
        self.assertEqual(factorize(97), {97: 1})
        self.assertEqual(factorize(-18), {2: 1, 3: 2})

    def test_every_factorisation_multiplies_back(self):
        rng = random.Random(12)
        for _ in range(40):
            value = rng.randrange(2, 10 ** 9)
            product = 1
            for prime, exponent in factorize(value).items():
                self.assertTrue(is_prime(prime))
                product *= prime ** exponent
            self.assertEqual(product, value)

    def test_hard_semiprime_is_split(self):
        # A product of two primes just above the trial-division limit, so this
        # exercises Pollard rho rather than the sieve.
        factor = 1000003
        other = 1000033
        self.assertEqual(factorize(factor * other), {factor: 1, other: 1})

    def test_power_of_two_and_prime_powers(self):
        self.assertEqual(factorize(2 ** 20), {2: 20})
        self.assertEqual(factorize(7 ** 5), {7: 5})


class DivisorTests(unittest.TestCase):
    def test_divisors_match_the_oracle(self):
        for value in range(1, 120):
            self.assertEqual(divisors(value), trial_divisors(value), value)

    def test_divisor_count_and_sum_match(self):
        for value in range(1, 200):
            oracle = trial_divisors(value)
            self.assertEqual(divisor_count(value), len(oracle))
            self.assertEqual(divisor_sum(value), sum(oracle))
            self.assertEqual(divisor_sum(value, 2), sum(d * d for d in oracle))

    def test_perfect_numbers(self):
        for perfect in (6, 28, 496):
            self.assertEqual(classify(perfect).kind, "perfect")
        self.assertEqual(classify(12).kind, "abundant")
        self.assertEqual(classify(8).kind, "deficient")


class TotientTests(unittest.TestCase):
    def test_matches_the_gcd_oracle(self):
        for value in range(1, 150):
            oracle = sum(1 for k in range(1, value + 1) if math.gcd(k, value) == 1)
            self.assertEqual(totient(value), oracle, value)

    def test_multiplicative_property_on_coprimes(self):
        for left, right in ((9, 16), (5, 12), (7, 11)):
            self.assertEqual(totient(left * right), totient(left) * totient(right))

    def test_mobius(self):
        self.assertEqual(mobius(1), 1)
        self.assertEqual(mobius(2), -1)
        self.assertEqual(mobius(6), 1)
        self.assertEqual(mobius(12), 0)
        self.assertEqual(mobius(30), -1)

    def test_valuation(self):
        self.assertEqual(valuation(2 ** 5 * 3, 2), 5)
        self.assertEqual(valuation(2 ** 5 * 3, 3), 1)
        self.assertEqual(valuation(7, 2), 0)


class GcdFamilyTests(unittest.TestCase):
    def test_gcd_and_lcm(self):
        self.assertEqual(gcd(12, 18), 6)
        self.assertEqual(lcm(4, 6), 12)
        self.assertEqual(lcm(0, 5), 0)
        self.assertEqual(gcd(-12, 18), 6)

    def test_extended_gcd_identity_holds(self):
        rng = random.Random(8)
        for _ in range(30):
            left, right = rng.randrange(-500, 500), rng.randrange(-500, 500)
            g, x, y = extended_gcd(left, right)
            self.assertEqual(left * x + right * y, g)
            self.assertEqual(g, math.gcd(left, right))

    def test_modular_inverse_round_trips(self):
        for value, modulus in ((3, 11), (17, 3120), (-3, 11)):
            inverse = modular_inverse(value, modulus)
            self.assertEqual(value * inverse % modulus, 1)

    def test_non_invertible_is_refused(self):
        with self.assertRaises(NumberTheoryError):
            modular_inverse(6, 9)


class CongruenceTests(unittest.TestCase):
    def test_linear_congruence_solutions_are_exhaustive(self):
        solutions = solve_congruence(4, 8, 12)
        self.assertEqual(solutions, [2, 5, 8, 11])
        for solution in solutions:
            self.assertEqual(4 * solution % 12, 8 % 12)

    def test_no_solution_is_empty_not_an_exception(self):
        self.assertEqual(solve_congruence(4, 1, 8), [])

    def test_crt_classic(self):
        # x = 2 mod 3, 3 mod 5, 2 mod 7 -> 23 mod 105
        self.assertEqual(crt([(2, 3), (3, 5), (2, 7)]), (23, 105))

    def test_crt_with_non_coprime_moduli(self):
        solution, modulus = crt([(1, 4), (3, 6)])
        self.assertEqual(modulus, 12)
        self.assertEqual(solution % 4, 1)
        self.assertEqual(solution % 6, 3)

    def test_crt_reports_inconsistency(self):
        with self.assertRaises(NumberTheoryError):
            crt([(0, 2), (1, 4)])


class ContinuedFractionTests(unittest.TestCase):
    def test_round_trip(self):
        for value in (Fraction(355, 113), Fraction(-7, 3), Fraction(1, 2), Fraction(42)):
            self.assertEqual(from_continued_fraction(continued_fraction(value)), value)

    def test_known_expansion(self):
        self.assertEqual(continued_fraction(Fraction(415, 93)), [4, 2, 6, 7])
        self.assertEqual(continued_fraction(Fraction(355, 113)), [3, 7, 16])

    def test_convergents_of_355_over_113(self):
        self.assertEqual(convergents([3, 7, 16]),
                         [Fraction(3), Fraction(22, 7), Fraction(355, 113)])

    def test_best_approximation_respects_the_denominator_bound(self):
        approximation = best_rational_approximation(Fraction(355, 113), 10)
        self.assertLessEqual(approximation.denominator, 10)
        self.assertEqual(approximation, Fraction(22, 7))


class QuadraticResidueTests(unittest.TestCase):
    def test_legendre_agrees_with_enumeration(self):
        for prime in (7, 11, 13, 17, 19):
            residues = set(quadratic_residues(prime))
            for value in range(1, prime):
                expected = 1 if value in residues else -1
                self.assertEqual(legendre_symbol(value, prime), expected, (value, prime))

    def test_legendre_of_multiple_is_zero(self):
        self.assertEqual(legendre_symbol(14, 7), 0)

    def test_jacobi(self):
        self.assertEqual(jacobi_symbol(1, 1), 1)
        self.assertEqual(jacobi_symbol(2, 15), 1)
        self.assertEqual(jacobi_symbol(5, 9), 1)

    def test_modular_sqrt_finds_a_genuine_root(self):
        for prime in (7, 13, 17, 19, 23, 29):
            for value in range(1, prime):
                root = modular_sqrt(value, prime)
                if legendre_symbol(value, prime) == 1:
                    self.assertIsNotNone(root)
                    self.assertEqual(root * root % prime, value)
                else:
                    self.assertIsNone(root)

    def test_modular_sqrt_in_the_three_mod_four_case(self):
        root = modular_sqrt(2, 7)  # 7 % 4 == 3
        self.assertEqual(root * root % 7, 2)

    def test_non_residue_returns_none(self):
        self.assertIsNone(modular_sqrt(5, 7))


class SquareTests(unittest.TestCase):
    def test_integer_sqrt_is_exact(self):
        for value in (0, 1, 2, 3, 4, 99, 100, 10 ** 12):
            self.assertEqual(integer_sqrt(value) ** 2 <= value, True)

    def test_perfect_square_detection(self):
        self.assertTrue(is_perfect_square(144))
        self.assertFalse(is_perfect_square(145))
        self.assertFalse(is_perfect_square(-4))

    def test_malformed_input(self):
        with self.assertRaises(TypeError):
            is_prime(2.0)
        with self.assertRaises(NumberTheoryError):
            integer_sqrt(-1)


if __name__ == "__main__":
    unittest.main()
