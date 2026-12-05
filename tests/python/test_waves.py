"""Tests for exact wave optics and acoustics.

Oracles: Snell's law and the imaging equation re-checked from the returned
values, and the exact decisions (total internal reflection, real versus virtual
images) checked against hand-computed cases.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.waves import (  # noqa: E402
    SPEED_OF_LIGHT,
    Lens,
    WavesError,
    beat_frequency,
    check_image_equation,
    check_snell,
    combined_lenses,
    critical_angle_sine,
    doppler,
    fringe_spacing,
    harmonic_frequency,
    image_distance,
    intensity_level_db,
    lens_power,
    magnification,
    refractive_index,
    snell_sine,
    sound_wavelength,
    standing_wave_wavelength,
    total_internal_reflection,
    wave_speed,
)


class RefractionTest(unittest.TestCase):
    def test_index_of_water(self):
        # n = c / (2/3 c) = 3/2 exactly.
        self.assertEqual(refractive_index(SPEED_OF_LIGHT * Fraction(2, 3)), Fraction(3, 2))

    def test_vacuum_index_is_one(self):
        self.assertEqual(refractive_index(SPEED_OF_LIGHT), 1)

    def test_faster_than_light_rejected(self):
        with self.assertRaises(WavesError):
            refractive_index(SPEED_OF_LIGHT * 2)

    def test_zero_speed_rejected(self):
        with self.assertRaises(WavesError):
            refractive_index(0)

    def test_float_rejected(self):
        with self.assertRaises(WavesError):
            refractive_index(2e8)

    def test_snell_sine(self):
        self.assertEqual(snell_sine(1, 2, Fraction(1, 2)), Fraction(1, 4))

    def test_snell_round_trip(self):
        sine2 = snell_sine("1.5", 1, Fraction(1, 3))
        self.assertTrue(check_snell("1.5", 1, Fraction(1, 3), sine2))

    def test_sine_out_of_range(self):
        for bad in (Fraction(-1, 2), Fraction(3, 2)):
            with self.assertRaises(WavesError):
                snell_sine(1, 1, bad)

    def test_critical_angle_sine(self):
        self.assertEqual(critical_angle_sine("1.5", 1), Fraction(2, 3))

    def test_no_critical_angle_when_denser(self):
        with self.assertRaises(WavesError):
            critical_angle_sine(1, "1.5")

    def test_total_internal_reflection_above_critical(self):
        self.assertTrue(total_internal_reflection("1.5", 1, Fraction(9, 10)))

    def test_no_reflection_below_critical(self):
        self.assertFalse(total_internal_reflection("1.5", 1, Fraction(1, 2)))

    def test_no_reflection_from_rarer_medium(self):
        itr = total_internal_reflection(1, "1.5", Fraction(9, 10))
        self.assertFalse(itr)

    def test_check_snell_detects_mismatch(self):
        self.assertFalse(check_snell(1, 2, Fraction(1, 2), Fraction(1, 2)))


class ImagingTest(unittest.TestCase):
    def test_image_distance(self):
        self.assertEqual(image_distance(2, 6), 3)

    def test_magnification(self):
        self.assertEqual(magnification(6, 3), Fraction(-1, 2))

    def test_imaging_equation_holds(self):
        di = image_distance(3, 12)
        self.assertTrue(check_image_equation(3, 12, di))

    def test_object_at_focus_rejected(self):
        with self.assertRaises(WavesError):
            image_distance(5, 5)

    def test_zero_focal_length_rejected(self):
        with self.assertRaises(WavesError):
            image_distance(0, 10)

    def test_negative_object_distance_rejected(self):
        with self.assertRaises(WavesError):
            image_distance(2, -1)

    def test_real_image_beyond_focal_point(self):
        lens = Lens(focal_length=Fraction(2), object_distance=Fraction(6),
                    image_distance=image_distance(2, 6),
                    magnification=magnification(6, image_distance(2, 6)))
        self.assertTrue(lens.is_real_image)
        self.assertTrue(lens.is_inverted)

    def test_virtual_image_inside_focal_point(self):
        di = image_distance(2, 1)
        lens = Lens(focal_length=Fraction(2), object_distance=Fraction(1),
                    image_distance=di, magnification=magnification(1, di))
        self.assertFalse(lens.is_real_image)
        self.assertGreater(lens.magnification, 0)

    def test_lens_power(self):
        self.assertEqual(lens_power(Fraction(1, 2)), 2)

    def test_combined_lenses(self):
        self.assertEqual(combined_lenses(2, 2), 1)

    def test_combined_lenses_powers_add(self):
        first, second = Fraction(2), Fraction(3)
        self.assertEqual(lens_power(combined_lenses(first, second)),
                         lens_power(first) + lens_power(second))

    def test_check_image_equation_rejects_wrong_distance(self):
        self.assertFalse(check_image_equation(2, 6, 4))

    def test_render(self):
        lens = Lens(Fraction(2), Fraction(6), image_distance(2, 6),
                    magnification(6, image_distance(2, 6)))
        self.assertIn("real", str(lens))


class InterferenceTest(unittest.TestCase):
    def test_fringe_spacing(self):
        self.assertEqual(fringe_spacing(Fraction(1, 2), 2, Fraction(1, 2)), 2)

    def test_spacing_scales_with_distance(self):
        base = fringe_spacing(1, 1, 1)
        self.assertEqual(fringe_spacing(1, 2, 1), 2 * base)

    def test_spacing_shrinks_with_slit_separation(self):
        self.assertLess(fringe_spacing(1, 1, 2), fringe_spacing(1, 1, 1))

    def test_zero_wavelength_rejected(self):
        with self.assertRaises(WavesError):
            fringe_spacing(0, 1, 1)


class DopplerTest(unittest.TestCase):
    def test_approaching_source_raises_pitch(self):
        self.assertGreater(doppler(500, 30, 0, speed=340), 500)

    def test_receding_source_lowers_pitch(self):
        self.assertLess(doppler(500, 30, 0, speed=340, approaching=False), 500)

    def test_stationary_is_unchanged(self):
        self.assertEqual(doppler(500, 0, 0, speed=340), 500)

    def test_exact_value(self):
        # 500 * 340 / 310 = 17000/31
        self.assertEqual(doppler(500, 30, 0, speed=340), Fraction(17000, 31))

    def test_observer_approaching(self):
        self.assertEqual(doppler(100, 0, 34, speed=340), Fraction(110))

    def test_source_at_sound_speed_rejected(self):
        with self.assertRaises(WavesError):
            doppler(500, 340, 0, speed=340)


class AcousticsTest(unittest.TestCase):
    def test_beat_frequency(self):
        self.assertEqual(beat_frequency(440, 444), 4)

    def test_beat_is_symmetric(self):
        self.assertEqual(beat_frequency(444, 440), beat_frequency(440, 444))

    def test_wave_speed(self):
        self.assertEqual(wave_speed(100, 3), 300)

    def test_wavelength(self):
        self.assertEqual(sound_wavelength(340, 340), 1)

    def test_harmonic_series(self):
        self.assertEqual([harmonic_frequency(100, n) for n in (1, 2, 3)], [100, 200, 300])

    def test_harmonic_number_must_be_positive_integer(self):
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(WavesError):
                harmonic_frequency(100, bad)

    def test_standing_wave_wavelength(self):
        self.assertEqual(standing_wave_wavelength(1, 2), 1)

    def test_first_standing_wave(self):
        self.assertEqual(standing_wave_wavelength(2, 1), 4)

    def test_intensity_level_is_inexact(self):
        result = intensity_level_db("0.001")
        self.assertFalse(isinstance(result.approx, int))
        self.assertAlmostEqual(result.as_float(), 90, places=6)

    def test_tenfold_intensity_adds_ten_db(self):
        quiet = intensity_level_db("1e-6").as_float()
        loud = intensity_level_db("1e-5").as_float()
        self.assertAlmostEqual(loud - quiet, 10, places=6)


class ExactnessTest(unittest.TestCase):
    def test_exact_results_are_fractions(self):
        for value in (
            image_distance(2, 6),
            magnification(6, 3),
            critical_angle_sine("1.5", 1),
            fringe_spacing(1, 1, 2),
            combined_lenses(2, 3),
        ):
            self.assertIsInstance(value, Fraction)

    def test_determinism(self):
        self.assertEqual(image_distance(2, 6), image_distance(2, 6))


if __name__ == "__main__":
    unittest.main()
