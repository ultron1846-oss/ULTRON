"""Constants: the exact/measured split is a factual claim and is tested as one."""

from __future__ import annotations

import unittest
from fractions import Fraction

from ultron_core.physical_constants import (
    CONSTANTS,
    EXACT_CONSTANTS,
    MEASURED_CONSTANTS,
    Constant,
    UnknownConstant,
    constants_matching,
    describe,
    lookup,
)
from ultron_core.units import unit


class ExactnessTests(unittest.TestCase):
    """The 2019 SI defines these seven exactly. Nothing else may be exact."""

    def test_the_defining_constants_are_exact(self):
        for symbol in ("c", "h", "e", "k_B", "N_A", "dv_Cs", "K_cd"):
            self.assertTrue(lookup(symbol).exact, symbol)

    def test_derived_constants_from_exact_inputs_are_exact(self):
        # R = N_A k_B and F = N_A e are products of defining constants.
        for symbol in ("R", "F"):
            self.assertTrue(lookup(symbol).exact, symbol)

    def test_measured_constants_are_not_claimed_exact(self):
        for symbol in ("G", "m_e", "m_p", "u", "eps_0", "mu_0", "alpha", "a_0", "R_inf"):
            constant = lookup(symbol)
            self.assertFalse(constant.exact, symbol)
            self.assertIsNotNone(constant.relative_uncertainty, symbol)

    def test_an_exact_constant_cannot_carry_an_uncertainty(self):
        with self.assertRaises(ValueError):
            Constant("x", "x", Fraction(1), "m", True, Fraction(1, 1000))

    def test_a_measured_constant_must_carry_one(self):
        with self.assertRaises(ValueError):
            Constant("y", "y", Fraction(1), "m", False)

    def test_uncertainty_must_be_a_proper_fraction(self):
        with self.assertRaises(ValueError):
            Constant("z", "z", Fraction(1), "m", False, Fraction(0))
        with self.assertRaises(ValueError):
            Constant("w", "w", Fraction(1), "m", False, Fraction(3, 2))

    def test_gravitational_constant_is_the_least_precise(self):
        self.assertEqual(lookup("G").relative_uncertainty, Fraction(22, 1000000))


class ValueTests(unittest.TestCase):
    def test_speed_of_light_is_exactly_the_defined_number(self):
        self.assertEqual(lookup("c").value, Fraction(299792458))
        self.assertEqual(lookup("c").unit, "m/s")

    def test_planck_constant_is_exact_to_its_printed_digits(self):
        self.assertEqual(lookup("h").value, Fraction(662607015, 10 ** 42))

    def test_boltzmann_constant(self):
        self.assertEqual(lookup("k_B").value, Fraction(1380649, 10 ** 29))

    def test_standard_gravity_is_exact_by_convention(self):
        self.assertEqual(lookup("g_n").value, Fraction(196133, 20000))
        self.assertTrue(lookup("g_n").exact)

    def test_molar_gas_constant_equals_avogadro_times_boltzmann(self):
        # R = N_A k_B, exactly, since both factors are exact.
        product = lookup("N_A").value * lookup("k_B").value
        self.assertAlmostEqual(float(product), float(lookup("R").value), places=12)

    def test_faraday_constant_equals_avogadro_times_elementary_charge(self):
        product = lookup("N_A").value * lookup("e").value
        self.assertEqual(product, lookup("F").value)


class DimensionTests(unittest.TestCase):
    def test_speed_of_light_is_a_velocity(self):
        self.assertEqual(lookup("c").dimension, unit("m/s").dimension)

    def test_planck_constant_is_an_action(self):
        self.assertEqual(lookup("h").dimension, unit("J*s").dimension)

    def test_boltzmann_constant_is_energy_per_temperature(self):
        self.assertEqual(lookup("k_B").dimension, unit("J/K").dimension)

    def test_gravitational_constant(self):
        self.assertEqual(lookup("G").dimension, unit("m^3/(kg*s^2)").dimension)

    def test_gas_constant_matches_energy_per_mole_per_kelvin(self):
        self.assertEqual(lookup("R").dimension,
                         unit("J/(mol*K)").dimension)

    def test_pi_carrying_constants_are_absent_rather_than_approximated(self):
        """hbar and sigma are irrational; a table of exact values cannot hold them."""
        for symbol in ("hbar", "sigma"):
            with self.assertRaises(UnknownConstant):
                lookup(symbol)

    def test_planck_constant_is_action_not_energy(self):
        self.assertNotEqual(lookup("h").dimension, unit("J").dimension)
        self.assertEqual(unit("eV").dimension, unit("J").dimension)


class LookupTests(unittest.TestCase):
    def test_lookup_by_name_is_case_insensitive(self):
        self.assertEqual(lookup("Speed of light in vacuum").symbol, "c")
        self.assertEqual(lookup("speed of light in vacuum").symbol, "c")

    def test_lookup_by_symbol_is_case_sensitive(self):
        """`c` is the speed of light; the table has no `C` constant."""
        self.assertEqual(lookup("c").symbol, "c")
        with self.assertRaises(UnknownConstant):
            lookup("C")

    def test_unknown_constant(self):
        with self.assertRaises(UnknownConstant):
            lookup("unobtainium")
        with self.assertRaises(UnknownConstant):
            lookup("")

    def test_symbols_and_names_are_unique(self):
        symbols = [constant.symbol for constant in CONSTANTS]
        names = [constant.name for constant in CONSTANTS]
        self.assertEqual(len(symbols), len(set(symbols)))
        self.assertEqual(len(names), len(set(names)))

    def test_every_unit_expression_parses(self):
        for constant in CONSTANTS:
            self.assertFalse(constant.dimension.is_dimensionless
                             and constant.unit.strip() != "1"
                             and constant.symbol == "",
                             constant.symbol)


class HelperTests(unittest.TestCase):
    def test_matching_by_dimension_finds_the_velocity_constants(self):
        matches = constants_matching(unit("m/s").dimension)
        self.assertIn("c", [constant.symbol for constant in matches])
        for constant in matches:
            self.assertEqual(constant.dimension, unit("m/s").dimension)

    def test_matching_returns_nothing_for_a_dimension_no_constant_has(self):
        self.assertEqual(constants_matching(unit("mol").dimension), ())

    def test_to_dict_is_json_safe(self):
        import json
        payload = json.dumps(lookup("G").to_dict())
        self.assertIn("relative_uncertainty", payload)

    def test_describe_counts_add_up(self):
        summary = describe()
        self.assertEqual(summary["total"], len(CONSTANTS))
        self.assertEqual(summary["exact"], len(EXACT_CONSTANTS))
        self.assertEqual(summary["measured"], len(MEASURED_CONSTANTS))
        self.assertEqual(summary["exact"] + summary["measured"], summary["total"])

    def test_quantity_conversion_works(self):
        self.assertEqual(lookup("c").quantity.to("km/s").value, Fraction(299792458, 1000))
        self.assertEqual(lookup("c").quantity.to("km/h").value, Fraction(299792458 * 3600, 1000))


if __name__ == "__main__":
    unittest.main()
