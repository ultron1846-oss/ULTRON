"""Quantities: exact magnitudes, real dimensions, and refusals that matter.

The oracle throughout is the SI definition set. ``1 N = 1 kg*m/s^2`` is not a
convention this module chose, it is the definition of the newton, so if the
registry disagrees with it the registry is wrong.
"""

from __future__ import annotations

import unittest
from fractions import Fraction

from ultron_core.units import (
    BASE_DIMENSIONS,
    DIMENSIONLESS,
    Dimension,
    DimensionError,
    UnitError,
    parse,
    quantity,
    unit,
)


class DimensionTests(unittest.TestCase):
    def test_base_dimensions_are_independent(self):
        length = Dimension.base("length")
        mass = Dimension.base("mass")
        self.assertNotEqual(length, mass)
        self.assertEqual(length * mass / mass, length)

    def test_unknown_base_is_refused(self):
        with self.assertRaises(UnitError):
            Dimension.base("velocity")

    def test_dimension_of_a_ratio_is_dimensionless(self):
        velocity = Dimension.base("length") / Dimension.base("time")
        self.assertEqual(velocity / velocity, DIMENSIONLESS)
        self.assertTrue(DIMENSIONLESS.is_dimensionless)

    def test_fractional_exponents_are_expressible(self):
        area = Dimension.base("length") ** 2
        self.assertEqual((area ** Fraction(1, 2)), Dimension.base("length"))

    def test_printing(self):
        self.assertEqual(str(Dimension.base("length")), "L")
        self.assertEqual(str(Dimension.base("length") / Dimension.base("time") ** 2),
                         "L T^-2")
        self.assertEqual(str(DIMENSIONLESS), "1")


class RegistryTests(unittest.TestCase):
    """Each assertion here is the SI definition of the derived unit."""

    def test_force_is_mass_times_acceleration(self):
        self.assertEqual(unit("N").dimension,
                         unit("kg").dimension * unit("m").dimension / unit("s").dimension ** 2)

    def test_energy_is_force_times_distance(self):
        self.assertEqual(unit("J").dimension,
                         unit("N").dimension * unit("m").dimension)

    def test_power_is_energy_per_time(self):
        self.assertEqual(unit("W").dimension,
                         unit("J").dimension / unit("s").dimension)

    def test_pressure_is_force_per_area(self):
        self.assertEqual(unit("Pa").dimension,
                         unit("N").dimension / unit("m").dimension ** 2)

    def test_volt_is_watt_per_ampere(self):
        self.assertEqual(unit("V").dimension,
                         unit("W").dimension / unit("A").dimension)

    def test_ohm_is_volt_per_ampere(self):
        self.assertEqual(unit("ohm").dimension,
                         unit("V").dimension / unit("A").dimension)

    def test_farad_is_coulomb_per_volt(self):
        self.assertEqual(unit("F").dimension,
                         unit("C").dimension / unit("V").dimension)

    def test_tesla_is_weber_per_square_metre(self):
        self.assertEqual(unit("T").dimension,
                         unit("Wb").dimension / unit("m").dimension ** 2)

    def test_henry_is_weber_per_ampere(self):
        self.assertEqual(unit("H").dimension,
                         unit("Wb").dimension / unit("A").dimension)

    def test_gray_is_joule_per_kilogram(self):
        self.assertEqual(unit("Gy").dimension,
                         unit("J").dimension / unit("kg").dimension)

    def test_all_seven_bases_are_reachable(self):
        for name in BASE_DIMENSIONS:
            self.assertFalse(Dimension.base(name).is_dimensionless)

    def test_scales_are_exact(self):
        self.assertEqual(unit("km").scale, Fraction(1000))
        self.assertEqual(unit("mm").scale, Fraction(1, 1000))
        self.assertEqual(unit("km/h").scale, Fraction(5, 18))
        self.assertEqual(unit("min").scale, Fraction(60))

    def test_unknown_unit_is_refused(self):
        with self.assertRaises(UnitError):
            unit("furlong")

    def test_malformed_expression_is_refused(self):
        with self.assertRaises(UnitError):
            unit("m//s")
        with self.assertRaises(UnitError):
            unit("")


class QuantityTests(unittest.TestCase):
    def test_decimal_text_is_parsed_exactly(self):
        self.assertEqual(parse("0.1").value, Fraction(1, 10))
        self.assertEqual(parse("9.81").value, Fraction(981, 100))
        self.assertEqual(parse("1.6e-19").value, Fraction(16, 10 ** 20))

    def test_addition_converts_units_before_adding(self):
        total = parse("3 km") + parse("200 m")
        self.assertEqual(total.si_value, Fraction(3200))
        self.assertEqual(total, parse("3200 m"))

    def test_addition_refuses_mismatched_dimensions(self):
        with self.assertRaises(DimensionError):
            parse("1 m") + parse("1 s")

    def test_multiplication_combines_dimensions(self):
        force = parse("2 kg") * parse("3 m") / parse("1 s") ** 2
        self.assertEqual(force, parse("6 N"))

    def test_conversion_round_trips(self):
        for text, target in (("1 km", "m"), ("1 h", "s"), ("250 g", "kg"), ("1 L", "m^3")):
            original = parse(text)
            self.assertEqual(original.to(target).to(original.unit), original)

    def test_conversion_between_units_of_different_dimension_is_refused(self):
        with self.assertRaises(DimensionError):
            parse("1 km").to("s")

    def test_comparison_uses_the_underlying_value(self):
        self.assertLess(parse("500 m"), parse("1 km"))
        self.assertGreater(parse("2 s"), parse("1500 ms"))
        self.assertEqual(parse("1 km"), parse("1000 m"))

    def test_equality_across_units_hashes_consistently(self):
        left, right = parse("1 km"), parse("1000 m")
        self.assertEqual(left, right)
        self.assertEqual(hash(left), hash(right))
        self.assertEqual(len({left, right}), 1)

    def test_power_and_scalar_arithmetic(self):
        self.assertEqual(parse("2 m") ** 3, parse("8 m^3"))
        self.assertEqual(parse("4 m") * 3, parse("12 m"))
        self.assertEqual(3 * parse("4 m"), parse("12 m"))
        self.assertEqual(parse("10 m") / 2, parse("5 m"))

    def test_division_by_a_scalar_zero_is_refused(self):
        with self.assertRaises(ZeroDivisionError):
            parse("1 m") / 0

    def test_reciprocal_of_a_quantity(self):
        self.assertEqual(1 / parse("4 s"), parse("0.25 s^-1"))

    def test_formatting_keeps_the_unit_as_written(self):
        self.assertEqual(str(parse("3 km")), "3 km")
        self.assertEqual(parse("1500 m").to("km").decimal(2), "1.50 km")

    def test_dimensionless_quantity_prints_bare(self):
        self.assertEqual(str(parse("7")), "7")

    def test_floats_are_refused_rather_than_converted(self):
        with self.assertRaises(TypeError):
            quantity(0.5, "m")


class PhysicsSanityTests(unittest.TestCase):
    """Expressions a physics student writes, checked dimensionally."""

    def test_kinetic_energy_has_energy_dimension(self):
        mass, speed = parse("2 kg"), parse("3 m/s")
        energy = Fraction(1, 2) * mass * speed ** 2
        self.assertEqual(energy.dimension, unit("J").dimension)
        self.assertEqual(energy, parse("9 J"))

    def test_potential_energy(self):
        energy = parse("2 kg") * parse("9.81 m/s^2") * parse("10 m")
        self.assertEqual(energy.dimension, unit("J").dimension)

    def test_uniform_acceleration(self):
        u, a, t = parse("5 m/s"), parse("2 m/s^2"), parse("3 s")
        distance = u * t + Fraction(1, 2) * a * t ** 2
        self.assertEqual(distance, parse("24 m"))

    def test_ohms_law(self):
        voltage = parse("2 A") * parse("10 ohm")
        self.assertEqual(voltage.to("V"), parse("20 V"))

    def test_watt_hour_converts_to_joules(self):
        self.assertEqual(parse("1 kWh").si_value, Fraction(3600000))
        self.assertEqual(parse("1 kWh").to("J"), parse("3600000 J"))

    def test_ideal_gas_pressure_has_pressure_dimension(self):
        # P = nRT/V with R in J/(mol*K)
        moles, temperature = parse("1 mol"), parse("300 K")
        gas_constant = quantity(Fraction(8314, 1000), (unit("J") / unit("mol") / unit("K")).symbol)
        self.assertEqual(
            (unit("J") / unit("mol") / unit("K")).dimension,
            unit("J").dimension / (unit("mol").dimension * unit("K").dimension),
        )
        pressure = moles * temperature * gas_constant / quantity("1", "m^3")
        self.assertEqual(pressure.dimension, unit("Pa").dimension)

    def test_a_wrong_formula_is_caught(self):
        """F = m*v instead of m*a is the classic slip; dimensions expose it."""
        force_attempt = parse("2 kg") * parse("3 m/s")
        self.assertNotEqual(force_attempt.dimension, unit("N").dimension)

    def test_electron_volt_is_an_energy(self):
        self.assertEqual(unit("eV").dimension, unit("J").dimension)


if __name__ == "__main__":
    unittest.main()
