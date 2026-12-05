"""Tests for quantum mechanics.

Oracles: conservation of photon energy across independent routes (hf, hc/λ, eV),
the known hydrogen spectrum, and the box/oscillator level ratios n² and (n+½).
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.physical_constants import lookup  # noqa: E402
from ultron_core.quantum import (  # noqa: E402
    ELECTRON_MASS,
    ELECTRON_VOLT,
    H,
    QuantumError,
    bohr_energy,
    bohr_radius,
    de_broglie_from_kinetic,
    de_broglie_wavelength,
    energy_level_gap,
    fine_structure_constant,
    harmonic_oscillator_energy,
    hydrogen_series_limit,
    hydrogen_transition_wavelength,
    infinite_well_energy,
    infinite_well_gap,
    joules_to_ev,
    momentum_from_wavelength,
    photon_count,
    photon_energy,
    photon_energy_from_wavelength,
    photon_frequency,
    photoelectric_max_kinetic,
    stopping_voltage,
    threshold_frequency,
    threshold_wavelength,
    satisfies_uncertainty,
    uncertainty_product,
    velocity_from_de_broglie,
)


class PhotonTest(unittest.TestCase):
    def test_energy_is_h_times_f(self):
        self.assertEqual(photon_energy(10), H * 10)

    def test_energy_and_frequency_invert(self):
        for f in (1, 10 ** 14, 5 * 10 ** 14):
            self.assertEqual(photon_frequency(photon_energy(f)), Fraction(f))

    def test_two_routes_to_the_same_photon_agree(self):
        # hf at f = c/lambda must equal hc/lambda.
        c = lookup("speed of light in vacuum").value
        wavelength = Fraction(1, 2 * 10 ** 6)  # 500 nm
        by_frequency = photon_energy(c / wavelength)
        by_wavelength = photon_energy_from_wavelength(wavelength)
        self.assertEqual(by_frequency, by_wavelength)

    def test_500nm_is_about_2_ev(self):
        self.assertAlmostEqual(
            float(photon_energy_from_wavelength("0.0000005")) / float(ELECTRON_VOLT),
            2.48, places=2,
        )

    def test_energy_in_ev(self):
        self.assertEqual(joules_to_ev(ELECTRON_VOLT), 1)

    def test_photon_count(self):
        # 1 W for 1 s of 5e14 Hz photons: energy / (hf) photons.
        count = photon_count(1, 1, 5 * 10 ** 14)
        self.assertEqual(count, 1 / photon_energy(5 * 10 ** 14))

    def test_negative_frequency_rejected(self):
        with self.assertRaises(QuantumError):
            photon_energy(-1)


class PhotoelectricTest(unittest.TestCase):
    def test_max_kinetic(self):
        work = 2 * ELECTRON_VOLT
        self.assertEqual(photoelectric_max_kinetic(3 * ELECTRON_VOLT, work), ELECTRON_VOLT)

    def test_below_threshold_raises(self):
        with self.assertRaises(QuantumError):
            photoelectric_max_kinetic(ELECTRON_VOLT, 2 * ELECTRON_VOLT)

    def test_threshold_frequency_times_h_is_the_work_function(self):
        work = 2 * ELECTRON_VOLT
        self.assertEqual(photon_energy(threshold_frequency(work)), work)

    def test_threshold_wavelength_agrees_with_frequency(self):
        work = 2 * ELECTRON_VOLT
        c = lookup("speed of light in vacuum").value
        self.assertEqual(c / threshold_wavelength(work), threshold_frequency(work))

    def test_stopping_voltage_is_one_volt_for_one_ev(self):
        self.assertEqual(stopping_voltage(ELECTRON_VOLT), 1)


class DeBroglieTest(unittest.TestCase):
    def test_wavelength_and_momentum_invert(self):
        p = Fraction(1, 10 ** 24)
        self.assertEqual(momentum_from_wavelength(de_broglie_wavelength(p)), p)

    def test_velocity_from_wavelength(self):
        p = Fraction(1, 10 ** 24)
        v = velocity_from_de_broglie(de_broglie_wavelength(p), 2)
        self.assertEqual(v, p / 2)

    def test_kinetic_route_is_inexact(self):
        result = de_broglie_from_kinetic(ELECTRON_VOLT, ELECTRON_MASS)
        self.assertIn("sqrt", result.expression)
        self.assertGreater(result.as_float(), 0)

    def test_zero_momentum_rejected(self):
        with self.assertRaises(QuantumError):
            de_broglie_wavelength(0)


class BohrTest(unittest.TestCase):
    def test_ground_state_is_minus_13_6_ev(self):
        self.assertAlmostEqual(float(bohr_energy(1)) / float(ELECTRON_VOLT), -13.6057, places=3)

    def test_levels_scale_as_inverse_square(self):
        self.assertEqual(bohr_energy(2) * 4, bohr_energy(1))

    def test_gap_2_to_1_is_about_10_2_ev(self):
        gap = energy_level_gap(1, 2)
        self.assertAlmostEqual(float(gap) / float(ELECTRON_VOLT), 10.204, places=2)

    def test_gap_matches_energy_difference(self):
        self.assertEqual(energy_level_gap(1, 3), bohr_energy(3) - bohr_energy(1))

    def test_lyman_alpha_wavelength(self):
        # 2 -> 1 emits 121.5 nm.
        self.assertAlmostEqual(float(hydrogen_transition_wavelength(2, 1)) * 1e9, 121.5, places=1)

    def test_lyman_limit_is_91_1_nm(self):
        self.assertAlmostEqual(float(hydrogen_series_limit(1)) * 1e9, 91.13, places=1)

    def test_series_limit_is_shorter_than_alpha_line(self):
        self.assertLess(hydrogen_series_limit(1), hydrogen_transition_wavelength(2, 1))

    def test_downward_transition_rejected(self):
        with self.assertRaises(QuantumError):
            energy_level_gap(3, 2)

    def test_charge_scales_energy(self):
        self.assertEqual(bohr_energy(1, 2), 4 * bohr_energy(1, 1))

    def test_bohr_radius_scales_with_n_squared(self):
        self.assertEqual(bohr_radius(2), 4 * bohr_radius(1))


class BoxTest(unittest.TestCase):
    def test_levels_scale_as_n_squared(self):
        energy = infinite_well_energy(1, ELECTRON_MASS, Fraction(1, 10 ** 9))
        self.assertEqual(infinite_well_energy(2, ELECTRON_MASS, Fraction(1, 10 ** 9)), 4 * energy)
        self.assertEqual(infinite_well_energy(3, ELECTRON_MASS, Fraction(1, 10 ** 9)), 9 * energy)

    def test_gap(self):
        mass, width = ELECTRON_MASS, Fraction(1, 10 ** 9)
        self.assertEqual(
            infinite_well_gap(1, 2, mass, width), 3 * infinite_well_energy(1, mass, width)
        )

    def test_energy_falls_with_width_squared(self):
        narrow = infinite_well_energy(1, ELECTRON_MASS, Fraction(1, 10 ** 9))
        wide = infinite_well_energy(1, ELECTRON_MASS, Fraction(2, 10 ** 9))
        self.assertEqual(narrow, 4 * wide)

    def test_harmonic_oscillator_ground_state(self):
        self.assertEqual(harmonic_oscillator_energy(0, 10), H * 10 / 2)

    def test_harmonic_levels_are_evenly_spaced(self):
        gap1 = harmonic_oscillator_energy(1, 10) - harmonic_oscillator_energy(0, 10)
        gap2 = harmonic_oscillator_energy(2, 10) - harmonic_oscillator_energy(1, 10)
        self.assertEqual(gap1, gap2)

    def test_zero_level_rejected_for_box(self):
        with self.assertRaises(QuantumError):
            infinite_well_energy(0, ELECTRON_MASS, 1)

    def test_negative_oscillator_level_rejected(self):
        with self.assertRaises(QuantumError):
            harmonic_oscillator_energy(-1, 10)


class UncertaintyTest(unittest.TestCase):
    def test_product(self):
        self.assertEqual(uncertainty_product(2, 3), 6)

    def test_planck_scale_violates_the_bound(self):
        # dx = dp = 1e-36 gives a product far below hbar/2.
        self.assertFalse(
            satisfies_uncertainty(Fraction(1, 10 ** 36), Fraction(1, 10 ** 36))
        )

    def test_coarse_state_satisfies_the_bound(self):
        self.assertTrue(satisfies_uncertainty(Fraction(1, 10 ** 20), Fraction(1, 10 ** 10)))

    def test_fine_structure_matches_the_table(self):
        computed = fine_structure_constant().as_float()
        self.assertAlmostEqual(computed, float(lookup("fine-structure constant").value), places=9)


class ExactnessTest(unittest.TestCase):
    def test_exact_routes_return_fractions(self):
        for value in (
            photon_energy(5 * 10 ** 14),
            photoelectric_max_kinetic(3 * ELECTRON_VOLT, ELECTRON_VOLT),
            de_broglie_wavelength(1),
            bohr_energy(1),
            infinite_well_energy(1, ELECTRON_MASS, 1),
        ):
            self.assertIsInstance(value, Fraction)

    def test_float_refused(self):
        with self.assertRaises(QuantumError):
            photon_energy(1.0)


if __name__ == "__main__":
    unittest.main()
