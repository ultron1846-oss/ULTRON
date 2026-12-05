"""Tests for special relativity.

Oracles: the invariant interval must survive a velocity addition, the boost
identity gamma^2 - (gamma beta)^2 = 1 must hold, and the Doppler factors for
approach and recession must multiply to unity.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.relativity import (  # noqa: E402
    C,
    Lorentz,
    RelativityError,
    beta,
    energy_from_momentum,
    invariant_interval,
    relativistic_kinetic_energy,
    length_contraction,
    light_travel_time,
    lorentz_factor,
    mass_defect_energy,
    relativistic_momentum,
    proper_interval,
    rapidity,
    relativistic_doppler,
    rest_energy,
    rest_energy_ev,
    time_dilation,
    total_energy,
    velocity_addition,
)


class VelocityAdditionTest(unittest.TestCase):
    def test_two_thirds_plus_two_thirds_is_not_four_thirds(self):
        v = velocity_addition(Fraction(2, 3) * C, Fraction(2, 3) * C)
        self.assertLess(v, C)

    def test_light_plus_light_is_light(self):
        self.assertEqual(velocity_addition(C, C), C)

    def test_light_plus_anything_is_light(self):
        for speed in (0, Fraction(1, 2) * C, -Fraction(1, 2) * C):
            self.assertEqual(velocity_addition(C, speed), C)

    def test_known_value(self):
        # 0.6c + 0.8c = 1.4/1.48 c = 35/37 c
        v = velocity_addition(Fraction(3, 5) * C, Fraction(4, 5) * C)
        self.assertEqual(v, Fraction(35, 37) * C)

    def test_result_always_below_c(self):
        for u in (Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)):
            for v in (Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)):
                self.assertLess(abs(velocity_addition(u * C, v * C)), C)

    def test_is_commutative(self):
        u, v = Fraction(1, 3) * C, Fraction(1, 2) * C
        self.assertEqual(velocity_addition(u, v), velocity_addition(v, u))

    def test_zero_is_the_identity(self):
        v = Fraction(1, 3) * C
        self.assertEqual(velocity_addition(v, 0), v)

    def test_faster_than_light_rejected(self):
        with self.assertRaises(RelativityError):
            velocity_addition(2 * C, 0)


class InvariantTest(unittest.TestCase):
    def test_lightlike_interval_is_zero(self):
        self.assertEqual(invariant_interval(1, C), 0)

    def test_timelike_and_spacelike_signs(self):
        self.assertGreater(invariant_interval(2, 1), 0)
        self.assertLess(invariant_interval(1, 2 * C), 0)

    def test_interval_survives_a_boost(self):
        # The interval between two events is the same in every frame; check it
        # against the transform built from an exact beta and a floating gamma.
        dt, dx = Fraction(1), Fraction(1, 2)
        speed = Fraction(3, 5) * C
        gamma = lorentz_factor(speed).approx
        b = beta(speed)
        dt_prime = gamma * (dt - b * dx / C)
        dx_prime = gamma * (dx - b * C * dt)
        before = float(invariant_interval(dt, dx))
        after = float(C * C * dt_prime * dt_prime - dx_prime * dx_prime)
        self.assertAlmostEqual(before / 1e17, after / 1e17, places=6)

    def test_proper_interval_reports_kind(self):
        self.assertIn("timelike", proper_interval(2, 1).expression)
        self.assertIn("spacelike", proper_interval(1, 2 * C).expression)

    def test_light_travel_time(self):
        self.assertEqual(light_travel_time(C), 1)
        self.assertEqual(light_travel_time(1), 1 / C)


class LorentzTest(unittest.TestCase):
    def test_gamma_at_half_c(self):
        self.assertAlmostEqual(lorentz_factor(Fraction(1, 2) * C).as_float(), 1.1547005, places=6)

    def test_gamma_at_zero_is_one(self):
        self.assertAlmostEqual(lorentz_factor(0).as_float(), 1.0, places=12)

    def test_gamma_grows_with_speed(self):
        self.assertGreater(
            lorentz_factor(Fraction(9, 10) * C).as_float(),
            lorentz_factor(Fraction(1, 2) * C).as_float(),
        )

    def test_at_c_rejected(self):
        with self.assertRaises(RelativityError):
            lorentz_factor(C)

    def test_boost_identity(self):
        for speed in (Fraction(1, 10), Fraction(1, 2), Fraction(9, 10)):
            boost = Lorentz(speed * C)
            self.assertAlmostEqual(boost.identity_residual(), 0.0, places=9)

    def test_time_dilation(self):
        # 1 s proper time at 0.6c dilates to 1.25 s.
        self.assertAlmostEqual(time_dilation(1, Fraction(3, 5) * C).as_float(), 1.25, places=9)

    def test_length_contraction_is_the_reciprocal(self):
        speed = Fraction(3, 5) * C
        dilated = time_dilation(1, speed).as_float()
        contracted = length_contraction(1, speed).as_float()
        self.assertAlmostEqual(dilated * contracted, 1.0, places=9)

    def test_rapidity_of_half_c(self):
        self.assertAlmostEqual(rapidity(Fraction(3, 5) * C).as_float(), 0.6931471805, places=9)


class EnergyTest(unittest.TestCase):
    def test_rest_energy_of_a_kilogram(self):
        self.assertEqual(rest_energy(1), C * C)

    def test_rest_energy_scales_linearly(self):
        self.assertEqual(rest_energy(2), 2 * rest_energy(1))

    def test_electron_rest_energy(self):
        mass = Fraction(41, 45000000000000000000000000000000)
        self.assertGreater(rest_energy_ev(mass).__float__(), 510000)

    def test_mass_defect(self):
        released = mass_defect_energy(Fraction(1), Fraction(1, 2))
        self.assertEqual(released, rest_energy(Fraction(1, 2)))

    def test_kinetic_energy_is_total_minus_rest(self):
        mass, speed = Fraction(1), Fraction(3, 5) * C
        k = relativistic_kinetic_energy(mass, speed).as_float()
        total = total_energy(mass, speed).as_float()
        self.assertAlmostEqual(total - k, float(rest_energy(mass)), delta=1e15)

    def test_momentum_and_energy_relation(self):
        mass, speed = Fraction(1), Fraction(4, 5) * C
        p = relativistic_momentum(mass, speed).approx
        e = energy_from_momentum(mass, p).as_float()
        expected = math_sqrt(float(p * p * C * C + mass * mass * C ** 4))
        self.assertAlmostEqual(e / expected, 1.0, places=9)

    def test_slow_speed_relativistic_kinetic_energy(self):
        # At 1 m/s, K ~ mv^2/2. A naive (gamma - 1) returns exactly zero here,
        # so this is also a regression test for the cancellation-free form.
        k = relativistic_kinetic_energy(1, Fraction(1)).as_float()
        self.assertAlmostEqual(k / 0.5, 1.0, places=9)

    def test_kinetic_energy_is_not_zero_at_low_speed(self):
        self.assertGreater(relativistic_kinetic_energy(1, Fraction(1)).as_float(), 0)


def math_sqrt(value: float) -> float:
    return value ** 0.5


class DopplerTest(unittest.TestCase):
    def test_approaching_blueshifts(self):
        self.assertAlmostEqual(relativistic_doppler(100, Fraction(3, 5) * C).as_float(), 200.0, places=9)

    def test_receding_redshifts(self):
        self.assertAlmostEqual(
            relativistic_doppler(100, Fraction(3, 5) * C, approaching=False).as_float(),
            50.0, places=9,
        )

    def test_product_is_unity(self):
        speed = Fraction(1, 2) * C
        blue = relativistic_doppler(1000, speed).as_float()
        red = relativistic_doppler(1000, speed, approaching=False).as_float()
        self.assertAlmostEqual(blue * red, 1_000_000.0, delta=1e-3)

    def test_zero_speed_leaves_frequency_alone(self):
        self.assertAlmostEqual(relativistic_doppler(440, 0).as_float(), 440.0, places=9)


class ExactnessTest(unittest.TestCase):
    def test_exact_results_are_fractions(self):
        for value in (
            velocity_addition(Fraction(1, 2) * C, Fraction(1, 2) * C),
            invariant_interval(1, 0),
            rest_energy(1),
            light_travel_time(1),
            mass_defect_energy(2, 1),
        ):
            self.assertIsInstance(value, Fraction)

    def test_float_rejected(self):
        with self.assertRaises(RelativityError):
            rest_energy(1.0)

    def test_determinism(self):
        self.assertEqual(
            velocity_addition(Fraction(1, 3) * C, Fraction(1, 4) * C),
            velocity_addition(Fraction(1, 3) * C, Fraction(1, 4) * C),
        )


if __name__ == "__main__":
    unittest.main()
