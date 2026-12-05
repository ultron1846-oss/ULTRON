"""Tests for electrostatics.

The oracle is the relation between the two routes to energy density, and Gauss's
law giving a rational flux where force and field do not.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.electrostatics import (  # noqa: E402
    EPSILON_0,
    ElectrostaticsError,
    capacitance_parallel_plate,
    coulomb_force,
    electric_field,
    electric_flux,
    electric_potential,
    energy_density,
    field_from_uniform,
    force_from_field,
    parallel_plate_energy_density,
    plate_charge,
    potential_energy,
    potential_from_work,
    voltage_across,
    work_to_move,
)


class FluxTest(unittest.TestCase):
    def test_flux_is_exact(self):
        self.assertEqual(electric_flux(1), 1 / EPSILON_0)

    def test_flux_scales_linearly(self):
        self.assertEqual(electric_flux(2), 2 * electric_flux(1))

    def test_flux_is_fraction(self):
        self.assertIsInstance(electric_flux(1), Fraction)


class CapacitanceTest(unittest.TestCase):
    def test_parallel_plate(self):
        self.assertEqual(capacitance_parallel_plate("0.01", "0.001"),
                         EPSILON_0 * Fraction("0.01") / Fraction("0.001"))

    def test_capacitance_scales_with_area(self):
        small = capacitance_parallel_plate(1, 1)
        large = capacitance_parallel_plate(2, 1)
        self.assertEqual(large, 2 * small)

    def test_capacitance_falls_with_gap(self):
        self.assertLess(capacitance_parallel_plate(1, 2), capacitance_parallel_plate(1, 1))

    def test_zero_gap_rejected(self):
        with self.assertRaises(ElectrostaticsError):
            capacitance_parallel_plate(1, 0)

    def test_plate_charge(self):
        self.assertEqual(plate_charge(2, 3), 6)


class FieldTest(unittest.TestCase):
    def test_voltage_across_uniform_field(self):
        self.assertEqual(voltage_across(1000, "0.001"), 1)

    def test_field_from_voltage(self):
        self.assertEqual(field_from_uniform(1, "0.001"), 1000)

    def test_force_from_field(self):
        self.assertEqual(force_from_field(2, 3), 6)

    def test_work_to_move(self):
        self.assertEqual(work_to_move(2, 3), 6)

    def test_potential_from_work(self):
        self.assertEqual(potential_from_work(6, 2), 3)

    def test_zero_charge_carries_no_potential(self):
        with self.assertRaises(ElectrostaticsError):
            potential_from_work(1, 0)

    def test_coulomb_is_inexact(self):
        result = coulomb_force(1, 1, 1)
        self.assertIn("pi", result.expression)
        self.assertAlmostEqual(result.as_float(), 8.987551787e9, delta=1e5)

    def test_field_and_potential_fall_off(self):
        self.assertGreater(electric_field(1, 1).as_float(), electric_field(1, 2).as_float())
        self.assertGreater(electric_potential(1, 1).as_float(),
                           electric_potential(1, 2).as_float())

    def test_zero_separation_rejected(self):
        with self.assertRaises(ElectrostaticsError):
            coulomb_force(1, 1, 0)
        for function in (electric_field, electric_potential):
            with self.assertRaises(ElectrostaticsError):
                function(1, 0)

    def test_potential_energy_sign_follows_charges(self):
        repulsive = potential_energy(1, 1, 1).as_float()
        attractive = potential_energy(1, -1, 1).as_float()
        self.assertEqual(repulsive, -attractive)


class EnergyDensityTest(unittest.TestCase):
    def test_energy_density(self):
        self.assertEqual(energy_density(2), EPSILON_0 * 4 / 2)

    def test_two_routes_agree(self):
        # u = eps0 E^2 / 2 and u = C V^2 / (2 d A) must agree for a parallel plate.
        area, gap = Fraction(1), Fraction(1)
        c = capacitance_parallel_plate(area, gap)
        e = Fraction(1000)
        v = e * gap
        volume = area * gap
        self.assertEqual(parallel_plate_energy_density(c, v, volume), energy_density(e))

    def test_zero_volume_rejected(self):
        with self.assertRaises(ElectrostaticsError):
            parallel_plate_energy_density(1, 1, 0)

    def test_float_rejected(self):
        with self.assertRaises(ElectrostaticsError):
            energy_density(1.0)


if __name__ == "__main__":
    unittest.main()
