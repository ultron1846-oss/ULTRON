"""Tests for ultron_core.combinatorics — exact combinatorics."""

import unittest

from ultron_core.combinatorics import (
    binomial,
    catalan,
    derangements,
    factorial,
    multinomial,
    permutations,
)


class CombinatoricsTests(unittest.TestCase):
    def test_factorial(self):
        self.assertEqual(factorial(0), 1)
        self.assertEqual(factorial(1), 1)
        self.assertEqual(factorial(5), 120)
        self.assertEqual(factorial(10), 3628800)

    def test_binomial(self):
        self.assertEqual(binomial(5, 2), 10)
        self.assertEqual(binomial(5, 0), 1)
        self.assertEqual(binomial(5, 5), 1)
        self.assertEqual(binomial(10, 5), 252)
        self.assertEqual(binomial(6, 3), 20)

    def test_permutations(self):
        self.assertEqual(permutations(5, 2), 20)
        self.assertEqual(permutations(5, 0), 1)
        self.assertEqual(permutations(5, 5), 120)

    def test_multinomial(self):
        self.assertEqual(multinomial(5, (2, 3)), 10)
        self.assertEqual(multinomial(6, (2, 2, 2)), 90)

    def test_catalan(self):
        self.assertEqual(catalan(0), 1)
        self.assertEqual(catalan(1), 1)
        self.assertEqual(catalan(2), 2)
        self.assertEqual(catalan(3), 5)
        self.assertEqual(catalan(4), 14)

    def test_derangements(self):
        self.assertEqual(derangements(0), 1)
        self.assertEqual(derangements(1), 0)
        self.assertEqual(derangements(2), 1)
        self.assertEqual(derangements(3), 2)
        self.assertEqual(derangements(4), 9)


if __name__ == "__main__":
    unittest.main()
