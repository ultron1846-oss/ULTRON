"""Tests for heat transfer.

Oracles: the derived Stefan-Boltzmann constant against its published value, the
electrical analogy for resistance networks, and calorimetry conserving energy.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core import thermodynamics  # noqa: E402
from ultron_core.heat_transfer import (  # noqa: E402
    HeatTransferError,
    OverallCoefficient,
    calorimetry_mix_temperature,
    conduction_rate,
    convection_rate,
    equilibrium_temperature_of_mixture,
    latent_heat_energy,
    lmtd,
    net_radiation,
    overall_u_value,
    radiation_power,
    resistance_parallel,
    resistance_series,
    sensible_heat,
    stefan_boltzmann_constant,
    thermal_diffusivity,
    thermal_resistance_conduction,
    thermal_resistance_convection,
    time_to_heat,
)


class RadiationTest(unittest.TestCase):
    def test_sigma_matches_the_published_value(self):
        self.assertAlmostEqual(stefan_boltzmann_constant().as_float(), 5.670374419e-8, delta=1e-16)

    def test_radiation_power(self):
        self.assertAlmostEqual(radiation_power(1, 1, 300).as_float(), 459.3, delta=0.2)

    def test_emissivity_between_zero_and_one(self):
        with self.assertRaises(HeatTransferError):
            radiation_power("1.5", 1, 300)

    def test_net_radiation_is_zero_in_equilibrium(self):
        self.assertEqual(net_radiation(1, 1, 300, 300).as_float(), 0)

    def test_cooler_body_radiates_less(self):
        self.assertLess(net_radiation(1, 1, 250, 300).as_float(), 0)

    def test_thermodynamics_uses_the_same_constant(self):
        # Regression: this used to return exactly zero because the constant
        # table has no sigma entry.
        self.assertGreater(thermodynamics.stefan_boltzmann_power(1, 300).as_float(), 400)


class ConductionTest(unittest.TestCase):
    def test_conduction_rate(self):
        self.assertEqual(conduction_rate("0.8", 2, 20, "0.01"), 3200)

    def test_rate_falls_with_thickness(self):
        self.assertEqual(conduction_rate(1, 1, 1, 2) * 2, conduction_rate(1, 1, 1, 1))

    def test_resistance_conduction(self):
        self.assertEqual(thermal_resistance_conduction("0.01", "0.8", 2), Fraction(1, 160))

    def test_resistance_convection(self):
        self.assertEqual(thermal_resistance_convection(10, 2), Fraction(1, 20))

    def test_series_adds(self):
        self.assertEqual(resistance_series([1, 2]), 3)

    def test_parallel_is_reciprocal_sum(self):
        self.assertEqual(resistance_parallel([2, 2]), 1)

    def test_parallel_below_smallest(self):
        self.assertLess(resistance_parallel([2, 10]), 2)

    def test_empty_network_rejected(self):
        with self.assertRaises(HeatTransferError):
            resistance_series([])

    def test_u_value(self):
        self.assertEqual(overall_u_value([Fraction(1, 2), Fraction(1, 2)], 1), 1)

    def test_overall_coefficient_heat_flow(self):
        wall = OverallCoefficient((Fraction(1, 2), Fraction(1, 2)), Fraction(1))
        self.assertEqual(wall.heat_flow(10), 10)

    def test_convection_rate(self):
        self.assertEqual(convection_rate(10, 2, 5), 100)

    def test_diffusivity(self):
        self.assertEqual(thermal_diffusivity(2, 1, 1), 2)


class CalorimetryTest(unittest.TestCase):
    def test_equal_bodies_mix_to_the_mean(self):
        self.assertEqual(calorimetry_mix_temperature(1, 1, 100, 1, 1, 0), 50)

    def test_mixture_lies_between_the_two(self):
        mix = calorimetry_mix_temperature(1, 1, 100, 3, 2, 0)
        self.assertTrue(0 < mix < 100)

    def test_heavier_body_dominates(self):
        mix = calorimetry_mix_temperature(3, 1, 100, 1, 1, 0)
        self.assertEqual(mix, 75)

    def test_three_bodies(self):
        mix = equilibrium_temperature_of_mixture((1, 1, 90), (2, 1, 0))
        self.assertEqual(mix, 30)

    def test_energy_is_conserved(self):
        t = calorimetry_mix_temperature(2, Fraction(1), 90, 3, Fraction(1), 20)
        hot_loss = 2 * (90 - t)
        cold_gain = 3 * (t - 20)
        self.assertEqual(hot_loss, cold_gain)

    def test_no_bodies_rejected(self):
        with self.assertRaises(HeatTransferError):
            equilibrium_temperature_of_mixture()


class EnergyTest(unittest.TestCase):
    def test_sensible_heat(self):
        self.assertEqual(sensible_heat(2, "4186", 10), 83720)

    def test_cooling_is_negative(self):
        self.assertLess(sensible_heat(1, 1, -5), 0)

    def test_latent_heat(self):
        self.assertEqual(latent_heat_energy(2, "334000"), 668000)

    def test_time_to_heat(self):
        self.assertEqual(time_to_heat(1, "4186", 10, 1000), Fraction(2093, 50))

    def test_cannot_cool_with_a_heater(self):
        with self.assertRaises(HeatTransferError):
            time_to_heat(1, 1, -5, 100)


class LmtdTest(unittest.TestCase):
    def test_known_value(self):
        self.assertAlmostEqual(lmtd(100, 60, 20, 40).as_float(), 49.3261, places=3)

    def test_equal_ends_are_the_plain_mean(self):
        # Terminal differences of 80 K at both ends: (100-20) and (80-0).
        self.assertAlmostEqual(lmtd(100, 80, 0, 20).as_float(), 80.0, places=9)

    def test_zero_difference_rejected(self):
        with self.assertRaises(HeatTransferError):
            lmtd(100, 60, 60, 20)

    def test_temperature_cross_rejected(self):
        with self.assertRaises(HeatTransferError):
            lmtd(60, 20, 100, 40)


if __name__ == "__main__":
    unittest.main()
