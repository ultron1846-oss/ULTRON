"""Tests for ultron_core.set_theory — exact finite set operations."""

import unittest

from ultron_core.set_theory import (
    SetTheoryError,
    are_disjoint,
    cardinality,
    cartesian_product,
    difference,
    inclusion_exclusion_count,
    is_partition,
    is_proper_subset,
    is_subset,
    power_set,
    set_complement,
    set_intersection,
    set_union,
    symmetric_difference,
)


class SetTheoryTests(unittest.TestCase):
    def test_cardinality(self):
        self.assertEqual(cardinality([1, 2, 3, 2, 1]), 3)
        self.assertEqual(cardinality([]), 0)
        self.assertEqual(cardinality(["a"]), 1)

    def test_is_subset(self):
        self.assertTrue(is_subset([1, 2], [1, 2, 3]))
        self.assertFalse(is_subset([1, 4], [1, 2, 3]))
        self.assertTrue(is_subset([], [1, 2, 3]))

    def test_is_proper_subset(self):
        self.assertTrue(is_proper_subset([1, 2], [1, 2, 3]))
        self.assertFalse(is_proper_subset([1, 2, 3], [1, 2, 3]))
        self.assertFalse(is_proper_subset([1, 4], [1, 2, 3]))

    def test_set_union(self):
        self.assertEqual(set_union([1, 2], [2, 3]), frozenset({1, 2, 3}))
        self.assertEqual(set_union([], []), frozenset())
        self.assertEqual(set_union([1], [1]), frozenset({1}))

    def test_set_intersection(self):
        self.assertEqual(set_intersection([1, 2, 3], [2, 3, 4]), frozenset({2, 3}))
        self.assertEqual(set_intersection([1, 2], [3, 4]), frozenset())
        self.assertEqual(set_intersection([], [1, 2]), frozenset())

    def test_difference(self):
        self.assertEqual(difference([1, 2, 3], [2, 3]), frozenset({1}))
        self.assertEqual(difference([1, 2], [1, 2]), frozenset())
        self.assertEqual(difference([], [1, 2]), frozenset())

    def test_symmetric_difference(self):
        self.assertEqual(
            symmetric_difference([1, 2, 3], [2, 3, 4]), frozenset({1, 4})
        )
        self.assertEqual(symmetric_difference([1, 2], [1, 2]), frozenset())

    def test_set_complement(self):
        self.assertEqual(set_complement([1, 2], [1, 2, 3, 4]), frozenset({3, 4}))
        with self.assertRaises(SetTheoryError):
            set_complement([5], [1, 2, 3])

    def test_power_set(self):
        ps = power_set([1, 2])
        self.assertEqual(len(ps), 4)
        self.assertIn(frozenset(), ps)
        self.assertIn(frozenset({1}), ps)
        self.assertIn(frozenset({2}), ps)
        self.assertIn(frozenset({1, 2}), ps)
        self.assertEqual(len(power_set([])), 1)
        self.assertEqual(len(power_set([1, 2, 3])), 8)

    def test_cartesian_product(self):
        cp = cartesian_product([1, 2], ["a", "b"])
        self.assertEqual(len(cp), 4)
        self.assertIn((1, "a"), cp)
        self.assertIn((2, "b"), cp)

    def test_inclusion_exclusion_count(self):
        self.assertEqual(inclusion_exclusion_count([1, 2, 3], [2, 3, 4]), 4)
        self.assertEqual(inclusion_exclusion_count([1, 2], [3, 4]), 4)
        self.assertEqual(inclusion_exclusion_count([1, 2], [1, 2]), 2)

    def test_is_partition(self):
        self.assertTrue(is_partition([{1, 2}, {3, 4}], [1, 2, 3, 4]))
        self.assertFalse(is_partition([{1, 2}, {2, 3}], [1, 2, 3]))
        self.assertFalse(is_partition([{1, 2}], [1, 2, 3]))
        self.assertFalse(is_partition([set()], [1]))

    def test_are_disjoint(self):
        self.assertTrue(are_disjoint([1, 2], [3, 4]))
        self.assertFalse(are_disjoint([1, 2], [2, 3]))
        self.assertTrue(are_disjoint([], [1, 2]))


if __name__ == "__main__":
    unittest.main()
