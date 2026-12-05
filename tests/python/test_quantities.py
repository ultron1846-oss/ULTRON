"""Tests for the shared exact-quantity coercion."""

import unittest
from fractions import Fraction

from ultron_core import circuits, genetics, mechanics
from ultron_core.quantities import QuantitiesError, exact_fraction, is_exact_number


class ExactFractionTest(unittest.TestCase):
    def test_accepts_integers_fractions_and_decimal_strings(self):
        self.assertEqual(exact_fraction(7, "n"), Fraction(7))
        self.assertEqual(exact_fraction(Fraction(3, 4), "n"), Fraction(3, 4))
        self.assertEqual(exact_fraction("-3/4", "n"), Fraction(-3, 4))
        self.assertEqual(exact_fraction("0.5", "n"), Fraction(1, 2))
        self.assertEqual(exact_fraction("  2.250 ", "n"), Fraction(9, 4))

    def test_refuses_floats_because_they_round(self):
        with self.assertRaises(QuantitiesError) as caught:
            exact_fraction(1.1, "x")
        self.assertIn("floats are refused", str(caught.exception))
        # The decimal string is the exact spelling the caller meant.
        self.assertEqual(exact_fraction("1.1", "x"), Fraction(11, 10))

    def test_refuses_booleans_even_though_they_are_ints(self):
        with self.assertRaises(QuantitiesError) as caught:
            exact_fraction(True, "flag")
        self.assertIn("booleans", str(caught.exception))

    def test_refuses_non_numeric_and_malformed_strings(self):
        for value in (None, object(), [1], "abc", "1/0"):
            with self.subTest(value=value):
                with self.assertRaises(QuantitiesError):
                    exact_fraction(value, "x")

    def test_error_type_and_noun_are_caller_supplied(self):
        with self.assertRaises(mechanics.MechanicsError) as caught:
            exact_fraction(True, "mass", error=mechanics.MechanicsError)
        self.assertIn("booleans are not quantities", str(caught.exception))
        with self.assertRaises(genetics.GeneticsError) as caught:
            exact_fraction(1.0, "frequency", error=genetics.GeneticsError, noun="frequencies")
        self.assertIn("frequencies", str(caught.exception))
        with self.assertRaises(circuits.CircuitError) as caught:
            exact_fraction(1.0, "resistance", error=circuits.CircuitError,
                           hint="so networks stay exact")
        self.assertIn("so networks stay exact", str(caught.exception))

    def test_domain_wrappers_raise_their_own_type(self):
        with self.assertRaises(mechanics.MechanicsError):
            mechanics.kinetic_energy(1.5, 2)
        with self.assertRaises(circuits.CircuitError):
            circuits.ohms_law(voltage=1.5, resistance=2)
        with self.assertRaises(genetics.GeneticsError):
            genetics.hardy_weinberg({"A": 0.5, "a": 0.5})

    def test_is_exact_number_agrees_with_the_coercion(self):
        for value in (3, Fraction(1, 3), "2.5", "-1/8"):
            with self.subTest(value=value):
                self.assertTrue(is_exact_number(value))
        for value in (True, 2.5, None, "nope", [1]):
            with self.subTest(value=value):
                self.assertFalse(is_exact_number(value))


if __name__ == "__main__":
    unittest.main()
