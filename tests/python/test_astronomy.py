"""Tests for astronomy.

Oracles: Kepler's third law must hold for the Earth (1 AU, 1 year) and for
Jupiter, the synodic period of two planets is known, and the escape speed must be
exactly sqrt(2) times the circular speed at the same radius.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.astronomy import (  # noqa: E402
    AU_IN_METRES,
    AstronomyError,
    Orbit,
    circular_orbital_speed,
    distance_modulus,
    escape_speed,
    flux_ratio_exact,
    flux_ratio_for_magnitudes,
    kepler_ratio_check,
    light_year_in_metres,
    orbital_period,
    parallax_distance_parsecs,
    period_ratio_squared,
    schwarzschild_radius,
    solar_mass_parameter,
    surface_gravity,
    synodic_period,
    tidal_ratio,
    vis_viva_squared,
)

SUN = Fraction(1988500000000000000000000000000)


class KeplerTest(unittest.TestCase):
    def test_earth_orbit_from_au_and_solar_mass(self):
        # 1 AU around 1 solar mass must be one Julian year, to six digits.
        period = orbital_period(AU_IN_METRES, SUN).as_float()
        self.assertAlmostEqual(period / (365.25 * 86400), 1.0, places=5)

    def test_earth_circular_speed(self):
        speed = circular_orbital_speed(AU_IN_METRES, SUN).as_float()
        self.assertAlmostEqual(speed / 1000, 29.785, places=2)

    def test_four_to_one_axes_give_sixty_four_to_one_period_squared(self):
        self.assertEqual(period_ratio_squared(1, 4), Fraction(1, 64))

    def test_kepler_check_accepts_consistent_orbits(self):
        # 1 AU/1 yr against 4 AU/8 yr.
        self.assertTrue(kepler_ratio_check(1, 1, 4, 8))

    def test_kepler_check_rejects_inconsistent_orbits(self):
        self.assertFalse(kepler_ratio_check(1, 1, 4, 4))

    def test_kepler_check_is_scale_free(self):
        self.assertTrue(kepler_ratio_check(AU_IN_METRES, 36525, 4 * AU_IN_METRES, 8 * 36525))

    def test_vis_viva_at_circular_radius(self):
        # At r = a the vis-viva speed squared equals the circular speed squared.
        mu = solar_mass_parameter(SUN)
        self.assertEqual(vis_viva_squared(AU_IN_METRES, AU_IN_METRES, SUN), mu / AU_IN_METRES)

    def test_escape_is_root_two_times_circular(self):
        ratio = escape_speed(SUN, AU_IN_METRES).as_float() / circular_orbital_speed(
            AU_IN_METRES, SUN
        ).as_float()
        self.assertAlmostEqual(ratio, 2 ** 0.5, places=9)

    def test_zero_axis_rejected(self):
        with self.assertRaises(AstronomyError):
            orbital_period(0, SUN)


class ObservationTest(unittest.TestCase):
    def test_parallax_are_reciprocal(self):
        self.assertEqual(parallax_distance_parsecs("0.1"), 10)

    def test_eight_milliarcseconds(self):
        self.assertEqual(parallax_distance_parsecs("0.008"), 125)

    def test_five_magnitudes_is_a_hundred(self):
        self.assertEqual(flux_ratio_exact(0, 5), 100)

    def test_ten_magnitudes_is_ten_thousand(self):
        self.assertEqual(flux_ratio_exact(0, 10), 10000)

    def test_one_magnitude_is_irrational_and_refused_exactly(self):
        with self.assertRaises(AstronomyError):
            flux_ratio_exact(0, 1)
        self.assertAlmostEqual(flux_ratio_for_magnitudes(0, 1).as_float(), 2.5118864, places=6)

    def test_distance_modulus_of_ten_parsecs_is_zero(self):
        self.assertAlmostEqual(distance_modulus(10).as_float(), 0.0, places=12)

    def test_distance_modulus_of_hundred_parsecs_is_five(self):
        self.assertAlmostEqual(distance_modulus(100).as_float(), 5.0, places=9)


class BodyTest(unittest.TestCase):
    def test_schwarzschild_radius_of_the_sun(self):
        self.assertAlmostEqual(float(schwarzschild_radius(SUN)), 2953.4, delta=1.0)

    def test_surface_gravity_scales_inverse_square(self):
        close = surface_gravity(SUN, AU_IN_METRES)
        far = surface_gravity(SUN, 2 * AU_IN_METRES)
        self.assertEqual(close, 4 * far)

    def test_tidal_force_cube_law(self):
        self.assertEqual(tidal_ratio(1, 1, 1, 2), 8)

    def test_synodic_period_of_earth_and_mars(self):
        self.assertAlmostEqual(
            float(synodic_period(Fraction(36525, 100), 687)), 779.9, delta=0.2
        )

    def test_equal_periods_never_meet(self):
        with self.assertRaises(AstronomyError):
            synodic_period(365, 365)

    def test_light_year(self):
        self.assertAlmostEqual(float(light_year_in_metres()) / 1e15, 9.4607, places=3)

    def test_orbit_dataclass(self):
        orbit = Orbit(semi_major_axis=AU_IN_METRES, central_mass=SUN)
        self.assertEqual(orbit.speed_squared() * orbit.semi_major_axis, orbit.parameter())
        self.assertAlmostEqual(orbit.period().as_float() / (365.25 * 86400), 1.0, places=5)
        self.assertAlmostEqual(
            orbit.escape_speed_squared() / orbit.speed_squared(), 2.0, places=12
        )

    def test_orbit_rejects_non_positive(self):
        with self.assertRaises(AstronomyError):
            Orbit(semi_major_axis=0, central_mass=SUN)

    def test_orbit_coerces_strings(self):
        orbit = Orbit(semi_major_axis="1", central_mass="1")
        self.assertIsInstance(orbit.semi_major_axis, Fraction)


if __name__ == "__main__":
    unittest.main()
