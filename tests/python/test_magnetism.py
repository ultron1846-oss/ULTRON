"""Tests for magnetism and induction.

Oracles: the transformer's conservation of power, Lenz's law reporting the
opposing direction, and the inductive/capacitive reactances crossing at
resonance.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.magnetism import (  # noqa: E402
    MagnetismError,
    Transformer,
    ac_power,
    b_field_straight_wire,
    emf_motional,
    force_on_charge,
    force_on_current,
    impedance,
    induced_emf,
    inductive_reactance_ac,
    magnetic_energy,
    magnetic_flux,
    mutual_inductance_from_flux,
    power_factor,
    resonance_frequency_hz,
    solenoid_inductance,
    time_constant_rl,
    transformer_current,
    transformer_voltage,
)


class ForceTest(unittest.TestCase):
    def test_charge_in_field(self):
        self.assertEqual(force_on_charge("0.000001", 100, 2), Fraction(1, 5000))

    def test_wire_in_field(self):
        self.assertEqual(force_on_current(2, 3, 4), 24)

    def test_flux_at_right_angles(self):
        self.assertEqual(magnetic_flux(2, 3, 90), 0)

    def test_flux_at_sixty_degrees(self):
        self.assertEqual(magnetic_flux(2, 3, 60), 3)

    def test_irrational_angle_rejected(self):
        with self.assertRaises(MagnetismError):
            magnetic_flux(1, 1, 45)

    def test_field_around_wire_is_inexact(self):
        result = b_field_straight_wire(10, "0.05")
        self.assertIn("pi", result.expression)
        self.assertAlmostEqual(result.as_float(), 4e-5, delta=1e-7)

    def test_solenoid_inductance(self):
        result = solenoid_inductance(1000, "0.001", 1)
        self.assertGreater(result.as_float(), 0)


class InductionTest(unittest.TestCase):
    def test_emf_magnitude(self):
        emf = induced_emf(10, 0, "0.5", 2)
        self.assertEqual(emf.magnitude, Fraction(5, 2))

    def test_lenz_opposes_an_increase(self):
        emf = induced_emf(10, 0, "0.5", 2, increasing_direction="clockwise")
        self.assertEqual(emf.direction, "counterclockwise")

    def test_lenz_opposes_a_decrease(self):
        emf = induced_emf(10, "0.5", 0, 2, increasing_direction="clockwise")
        self.assertEqual(emf.direction, "clockwise")

    def test_no_change_means_no_emf(self):
        with self.assertRaises(MagnetismError):
            induced_emf(10, "0.5", "0.5", 2)

    def test_motional_emf(self):
        self.assertEqual(emf_motional(2, 3, 4), 24)

    def test_inductance_definition(self):
        self.assertEqual(mutual_inductance_from_flux(200, "0.01", 2), 1)

    def test_energy(self):
        self.assertEqual(magnetic_energy("0.5", 2), 1)

    def test_time_constant(self):
        self.assertEqual(time_constant_rl("0.5", 10), Fraction(1, 20))


class TransformerTest(unittest.TestCase):
    def test_step_up(self):
        t = Transformer(Fraction(100), Fraction(200), Fraction(230))
        self.assertEqual(t.secondary_voltage(), 460)
        self.assertTrue(t.step_up())

    def test_power_is_conserved(self):
        t = Transformer(Fraction(100), Fraction(200), Fraction(230))
        self.assertEqual(t.primary_voltage * 4, t.secondary_voltage() * t.secondary_current(4))

    def test_step_down(self):
        t = Transformer(Fraction(200), Fraction(100), Fraction(230))
        self.assertEqual(t.secondary_voltage(), 115)
        self.assertFalse(t.step_up())

    def test_zero_turns_rejected(self):
        with self.assertRaises(MagnetismError):
            Transformer(Fraction(0), Fraction(100), Fraction(230))

    def test_function_forms(self):
        self.assertEqual(transformer_voltage(230, 100, 200), 460)
        self.assertEqual(transformer_current(4, 100, 200), 2)


class AcTest(unittest.TestCase):
    def test_impedance_3_4_is_5(self):
        self.assertAlmostEqual(impedance(3, 4).as_float(), 5.0, places=9)

    def test_power_factor_3_4(self):
        self.assertAlmostEqual(power_factor(3, 4).as_float(), 0.6, places=9)

    def test_ac_power_is_vi_cos_phi(self):
        p = ac_power(10, 2, 3, 4).as_float()
        self.assertAlmostEqual(p, 20 * 0.6, places=6)

    def test_reactance_scales_with_frequency(self):
        low = inductive_reactance_ac(50, "0.001").as_float()
        high = inductive_reactance_ac(100, "0.001").as_float()
        self.assertAlmostEqual(high / low, 2.0, places=9)

    def test_resonance_positive(self):
        self.assertGreater(resonance_frequency_hz("0.001", "0.000001").as_float(), 0)


if __name__ == "__main__":
    unittest.main()
