"""Tests for statistical mechanics.

Oracles: equipartition must agree with the gas-law heat capacity, Wien's law must
reproduce the Sun's peak wavelength, and the microstate counts must be powers of
two.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core import thermodynamics  # noqa: E402
from ultron_core.statistical_mechanics import (  # noqa: E402
    _K_B,
    TwoLevelSystem,
    boltzmann_ratio,
    degenerate_boltzmann_ratio,
    entropy_from_microstates,
    entropy_of_two_state_system,
    equipartition_energy,
    heat_capacity_from_degrees,
    mean_speed_squared,
    microstate_count,
    most_probable_speed_squared,
    partition_function,
    planck_peak_wavelength,
    rms_speed_squared,
    speed_ratio_squared,
    StatisticalMechanicsError,
)


class EquipartitionTest(unittest.TestCase):
    def test_three_dimensional_energy(self):
        # (3/2) kT at 300 K
        expected = 3 * _K_B * 300 / 2
        self.assertEqual(equipartition_energy(3, 300), expected)

    def test_energy_scales_with_degrees_of_freedom(self):
        self.assertEqual(equipartition_energy(6, 300), 2 * equipartition_energy(3, 300))

    def test_energy_scales_with_temperature(self):
        self.assertEqual(equipartition_energy(3, 600), 2 * equipartition_energy(3, 300))

    def test_heat_capacity_matches_the_gas_law(self):
        # (f/2) R must equal the thermodynamics module's cp - cv relation.
        for degrees in (3, 5, 6):
            self.assertEqual(heat_capacity_from_degrees(degrees),
                             Fraction(degrees, 2) * thermodynamics.R)

    def test_zero_degrees_rejected(self):
        with self.assertRaises(StatisticalMechanicsError):
            equipartition_energy(0, 300)


class SpeedTest(unittest.TestCase):
    def test_rms_squared(self):
        mass = Fraction(1, 1000)
        self.assertEqual(rms_speed_squared(300, mass), 3 * _K_B * 300 * 1000)

    def test_speed_ratio_is_three_halves(self):
        self.assertEqual(speed_ratio_squared(), Fraction(3, 2))

    def test_ratio_matches_the_squared_speeds(self):
        mass = Fraction(1, 1000)
        self.assertEqual(
            rms_speed_squared(300, mass) / most_probable_speed_squared(300, mass),
            speed_ratio_squared(),
        )

    def test_most_probable_is_slower_than_rms(self):
        mass = Fraction(1, 1000)
        self.assertLess(most_probable_speed_squared(300, mass), rms_speed_squared(300, mass))

    def test_mean_speed_squared_reports_the_same_value(self):
        mass = Fraction(1, 1000)
        self.assertAlmostEqual(mean_speed_squared(300, mass).as_float(),
                               float(rms_speed_squared(300, mass)), places=6)


class MicrostateTest(unittest.TestCase):
    def test_powers_of_two(self):
        self.assertEqual(microstate_count(0), 1)
        self.assertEqual(microstate_count(10), 1024)
        self.assertEqual(microstate_count(20), 1024 * 1024)

    def test_negative_rejected(self):
        with self.assertRaises(StatisticalMechanicsError):
            microstate_count(-1)

    def test_entropy_of_four_microstates(self):
        # S = k ln 4 = 2 k ln 2
        self.assertAlmostEqual(entropy_from_microstates(4).as_float(),
                               entropy_of_two_state_system(2).as_float(), places=24)

    def test_entropy_grows_with_microstates(self):
        self.assertGreater(entropy_from_microstates(100).as_float(),
                           entropy_from_microstates(10).as_float())

    def test_single_microstate_has_no_entropy(self):
        self.assertEqual(entropy_from_microstates(1).as_float(), 0)


class BoltzmannTest(unittest.TestCase):
    def test_equal_energies_give_equal_populations(self):
        self.assertAlmostEqual(boltzmann_ratio(0, 0, 300).as_float(), 1.0, places=12)

    def test_lower_level_is_more_populated(self):
        self.assertGreater(boltzmann_ratio(0, Fraction("1e-20"), 300).as_float(), 1)

    def test_degeneracy_multiplies_the_ratio(self):
        base = boltzmann_ratio(0, Fraction("1e-20"), 300).as_float()
        weighted = degenerate_boltzmann_ratio(0, 3, Fraction("1e-20"), 1, 300).as_float()
        self.assertAlmostEqual(weighted / base, 3.0, places=6)

    def test_partition_function_of_a_single_ground_level(self):
        self.assertAlmostEqual(partition_function([0], 300).as_float(), 1.0, places=12)

    def test_partition_function_grows_with_levels(self):
        self.assertGreater(partition_function([0, Fraction("1e-21")], 300).as_float(),
                           partition_function([0], 300).as_float())

    def test_mismatched_degeneracies_rejected(self):
        with self.assertRaises(StatisticalMechanicsError):
            partition_function([0, 1], 300, degeneracies=[1])

    def test_empty_levels_rejected(self):
        with self.assertRaises(StatisticalMechanicsError):
            partition_function([], 300)


class WienTest(unittest.TestCase):
    def test_sun_peaks_in_the_green(self):
        self.assertAlmostEqual(planck_peak_wavelength(5778).as_float() * 1e9, 501.5, delta=1.0)

    def test_room_temperature_peaks_in_the_infrared(self):
        self.assertAlmostEqual(planck_peak_wavelength(300).as_float() * 1e6, 9.659, delta=0.01)

    def test_peak_moves_inversely_with_temperature(self):
        hot = planck_peak_wavelength(6000).as_float()
        cool = planck_peak_wavelength(3000).as_float()
        self.assertAlmostEqual(hot / cool, 0.5, places=9)

    def test_zero_temperature_rejected(self):
        with self.assertRaises(StatisticalMechanicsError):
            planck_peak_wavelength(0)


class TwoLevelTest(unittest.TestCase):
    def test_not_inverted_when_the_gap_dominates(self):
        system = TwoLevelSystem(gap=Fraction("4e-21"), upper_degeneracy=2)
        self.assertFalse(system.is_inverted(300))

    def test_inverted_at_high_temperature(self):
        # A tiny gap with a large degeneracy inverts the population at 10 000 K.
        system = TwoLevelSystem(gap=Fraction("1e-22"), upper_degeneracy=4)
        self.assertTrue(system.is_inverted(10000))

    def test_negative_gap_rejected(self):
        with self.assertRaises(StatisticalMechanicsError):
            TwoLevelSystem(gap=Fraction(-1), upper_degeneracy=1)


class ExactnessTest(unittest.TestCase):
    def test_exact_results_are_fractions(self):
        for value in (equipartition_energy(3, 300), heat_capacity_from_degrees(3),
                      rms_speed_squared(300, 1), microstate_count(5), speed_ratio_squared()):
            self.assertIsInstance(value, Fraction)

    def test_float_rejected(self):
        with self.assertRaises(StatisticalMechanicsError):
            equipartition_energy(3, 300.0)


if __name__ == "__main__":
    unittest.main()
