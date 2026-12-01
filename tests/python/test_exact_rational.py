import random
import unittest
from fractions import Fraction

from ultron_core.exact_rational import (
    MAX_DECIMAL_EXPONENT,
    MAX_RATIONAL_BITS,
    MAX_RATIONAL_TEXT_CHARS,
    bound_rational,
    parse_bounded_rational,
)


class ExactRationalTests(unittest.TestCase):
    def test_parses_supported_forms_exactly(self):
        self.assertEqual(parse_bounded_rational(42), Fraction(42))
        self.assertEqual(parse_bounded_rational("42"), Fraction(42))
        self.assertEqual(parse_bounded_rational("3/2"), Fraction(3, 2))
        self.assertEqual(parse_bounded_rational("-1/4"), Fraction(-1, 4))
        self.assertEqual(parse_bounded_rational("0.25"), Fraction(1, 4))
        self.assertEqual(parse_bounded_rational(".5"), Fraction(1, 2))
        self.assertEqual(parse_bounded_rational("5."), Fraction(5))
        self.assertEqual(parse_bounded_rational("+5"), Fraction(5))
        self.assertEqual(parse_bounded_rational("1e-3"), Fraction(1, 1000))
        self.assertEqual(parse_bounded_rational("2.5e-3"), Fraction(1, 400))
        self.assertEqual(parse_bounded_rational(Fraction(7, 9)), Fraction(7, 9))

    def test_large_decimal_and_tiny_scientific_stay_exact(self):
        self.assertEqual(
            parse_bounded_rational("9007199254740993.0"),
            Fraction(9007199254740993),
        )
        self.assertEqual(parse_bounded_rational("1e-400"), Fraction(1, 10**400))

    def test_rejects_non_exact_types(self):
        for bad in (True, False, 0.5, None, [1], {"x": 1}):
            with self.assertRaises(TypeError):
                parse_bounded_rational(bad)
        with self.assertRaises(TypeError):
            bound_rational(True)
        with self.assertRaises(TypeError):
            bound_rational("1/2")
        with self.assertRaises(TypeError):
            bound_rational(0.5)

    def test_rejects_malformed_text(self):
        for bad in ("", "   ", "abc", "1/0", "1/2/3", "1__0", "1_", "_1",
                    "nan", "inf", "-inf", "1e", "e3", "1.2.3", "1 / 2"):
            with self.assertRaises(ValueError):
                parse_bounded_rational(bad)

    def test_enforces_text_length_budget(self):
        with self.assertRaisesRegex(ValueError, str(MAX_RATIONAL_TEXT_CHARS)):
            parse_bounded_rational("9" * (MAX_RATIONAL_TEXT_CHARS + 1))

    def test_enforces_decimal_exponent_budget(self):
        with self.assertRaisesRegex(ValueError, "exponent"):
            parse_bounded_rational("1e1025")
        with self.assertRaisesRegex(ValueError, "exponent"):
            parse_bounded_rational("1e-1025")
        with self.assertRaisesRegex(ValueError, "exponent"):
            parse_bounded_rational("0." + "0" * 1030 + "1")
        self.assertEqual(
            parse_bounded_rational("1e1024"), Fraction(10) ** MAX_DECIMAL_EXPONENT
        )
        self.assertEqual(parse_bounded_rational("1e-1024"), Fraction(1, 10**1024))

    def test_enforces_reduced_bit_budget(self):
        with self.assertRaisesRegex(ValueError, "bits"):
            parse_bounded_rational("9" * 1300)
        with self.assertRaisesRegex(ValueError, "bits"):
            bound_rational(1 << (MAX_RATIONAL_BITS + 4))
        with self.assertRaisesRegex(ValueError, "bits"):
            bound_rational(Fraction(1, 1 << (MAX_RATIONAL_BITS + 4)))
        self.assertEqual(bound_rational(1 << (MAX_RATIONAL_BITS - 1)),
                         Fraction(1 << (MAX_RATIONAL_BITS - 1)))

    def test_seeded_decimals_match_fraction_reference(self):
        rng = random.Random(20261201)
        for _ in range(300):
            int_digits = rng.randint(1, 12)
            frac_digits = rng.randint(0, 8)
            exponent = rng.randint(-40, 40)
            int_part = "".join(rng.choice("0123456789") for _ in range(int_digits))
            frac_part = "".join(rng.choice("0123456789") for _ in range(frac_digits))
            if rng.random() < 0.5 and frac_part:
                text = f"{int_part}.{frac_part}"
            elif rng.random() < 0.5:
                text = f"{int_part}e{exponent:+d}"
            else:
                text = f"{int_part}.{frac_part}e{exponent:+d}"
            expected = Fraction(text)
            self.assertEqual(parse_bounded_rational(text), expected, text)


if __name__ == "__main__":
    unittest.main()
