"""Tests for chemical equilibrium.

Oracles: exact bookkeeping identities (C1V1 = C2V2, K from concentrations) and
the logarithms checked against known values (pH of 0.1 M strong acid is 1,
of 0.01 M strong base is 12).
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.equilibrium import (  # noqa: E402
    KW_AT_25C,
    Buffer,
    EquilibriumError,
    charge_balance,
    dilution,
    dissociation_fraction,
    equilibrium_constant,
    from_exponent,
    is_acidic,
    percent_dissociation,
    ph,
    ph_of_strong_acid,
    ph_of_strong_base,
    pka,
    poh,
    solubility_product,
    to_exponent,
)


class ScaleTest(unittest.TestCase):
    def test_ph_of_point_one_is_one(self):
        self.assertEqual(ph_of_strong_acid("0.1").as_float(), 1.0)

    def test_ph_of_strong_base(self):
        self.assertEqual(ph_of_strong_base("0.01").as_float(), 12.0)

    def test_ph_and_poh_sum_to_fourteen(self):
        hydrogen = Fraction(1, 1000)
        self.assertAlmostEqual(
            ph(hydrogen).as_float() + poh(KW_AT_25C / hydrogen).as_float(), 14.0, places=9
        )

    def test_to_exponent_of_one_is_zero(self):
        self.assertEqual(to_exponent(1).as_float(), 0)

    def test_from_exponent_inverts_integer_powers(self):
        self.assertEqual(from_exponent(-14), KW_AT_25C)
        self.assertEqual(from_exponent(3), 1000)

    def test_from_exponent_rejects_non_integer(self):
        with self.assertRaises(EquilibriumError):
            from_exponent(Fraction(1, 2))

    def test_pka_of_unit_ka_is_zero(self):
        self.assertEqual(pka(1).as_float(), 0)

    def test_acidity_decision_is_exact(self):
        self.assertTrue(is_acidic(Fraction(1, 10), Fraction(1, 1000)))
        self.assertFalse(is_acidic(Fraction(1, 1000), Fraction(1, 10)))

    def test_zero_concentration_rejected(self):
        with self.assertRaises(EquilibriumError):
            ph(0)


class BookkeepingTest(unittest.TestCase):
    def test_dilution(self):
        self.assertEqual(dilution(2, 100, 500), Fraction(2, 5))

    def test_dilution_conserves_moles(self):
        c1, v1, v2 = Fraction(2), Fraction(100), Fraction(400)
        self.assertEqual(dilution(c1, v1, v2) * v2, c1 * v1)

    def test_percent_dissociation(self):
        self.assertEqual(percent_dissociation("0.01", "0.1"), 10)

    def test_dissociation_fraction(self):
        self.assertEqual(dissociation_fraction("0.01", "0.1"), Fraction(1, 10))

    def test_equilibrium_constant(self):
        self.assertEqual(
            equilibrium_constant({"B": ("2", 1)}, {"A": ("4", 1)}), Fraction(1, 2)
        )

    def test_equilibrium_constant_with_exponents(self):
        k = equilibrium_constant({"C": ("2", 2)}, {"A": ("2", 1)})
        self.assertEqual(k, 2)

    def test_equilibrium_constant_rejects_zero_reactant(self):
        with self.assertRaises(EquilibriumError):
            equilibrium_constant({"B": ("2", 1)}, {"A": ("0", 1)})

    def test_non_integer_coefficient_rejected(self):
        with self.assertRaises(EquilibriumError):
            equilibrium_constant({"B": ("2", 1.5)}, {"A": ("4", 1)})

    def test_solubility_product(self):
        self.assertEqual(solubility_product({"Ag": ("0.1", 1), "Cl": ("0.1", 1)}),
                         Fraction(1, 100))

    def test_charge_balance_zero_for_neutral(self):
        self.assertEqual(
            charge_balance({"Na": ("0.1", 1)}, {"Cl": ("0.1", -1)}), 0
        )

    def test_charge_balance_detects_imbalance(self):
        self.assertNotEqual(charge_balance({"Na": ("0.2", 1)}, {"Cl": ("0.1", -1)}), 0)


class BufferTest(unittest.TestCase):
    def test_equal_components_give_pka(self):
        buffer = Buffer(acid=Fraction(1, 10), base=Fraction(1, 10), ka=Fraction("0.000018"))
        self.assertAlmostEqual(buffer.ph().as_float(), 4.7447, places=3)

    def test_ratio(self):
        buffer = Buffer(acid=Fraction(1), base=Fraction(2), ka=Fraction(1, 10))
        self.assertEqual(buffer.ratio(), 2)

    def test_more_base_raises_ph(self):
        low = Buffer(acid=Fraction(1), base=Fraction(1), ka=Fraction(1, 10))
        high = Buffer(acid=Fraction(1), base=Fraction(10), ka=Fraction(1, 10))
        self.assertGreater(high.ph().as_float(), low.ph().as_float())

    def test_negative_components_rejected(self):
        with self.assertRaises(EquilibriumError):
            Buffer(acid=Fraction(0), base=Fraction(1), ka=Fraction(1, 10))


class ExactnessTest(unittest.TestCase):
    def test_bookkeeping_is_fractional(self):
        for value in (
            dilution(2, 1, 2),
            percent_dissociation(1, 4),
            equilibrium_constant({"B": ("2", 1)}, {"A": ("4", 1)}),
        ):
            self.assertIsInstance(value, Fraction)

    def test_determinism(self):
        self.assertEqual(dilution(2, 100, 500), dilution(2, 100, 500))


if __name__ == "__main__":
    unittest.main()
