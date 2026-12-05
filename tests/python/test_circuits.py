"""Tests for exact circuits.

Oracles: Kirchhoff residuals recomputed from the returned loop currents, the
series/parallel duality between resistors and capacitors, and the two power
formulas agreeing with each other.
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.circuits import (  # noqa: E402
    CircuitError,
    capacitance_parallel,
    capacitance_series,
    capacitive_reactance,
    charge,
    current,
    current_divider,
    electrical_energy,
    energy_kwh,
    equivalent_resistance,
    impedance_magnitude,
    inductive_reactance,
    ohms_law,
    parallel_resistance,
    power_current_resistance,
    power_voltage_current,
    power_voltage_resistance,
    rc_time_constant,
    resonant_frequency,
    series_resistance,
    solve_mesh,
    stored_capacitor_energy,
    thevenin_resistance,
    voltage,
    voltage_divider,
)


class OhmsLawTest(unittest.TestCase):
    def test_voltage(self):
        self.assertEqual(voltage(2, 5), 10)

    def test_current(self):
        self.assertEqual(current(10, 5), 2)

    def test_solve_for_resistance(self):
        self.assertEqual(ohms_law(voltage=10, current=2), 5)

    def test_solve_for_voltage(self):
        self.assertEqual(ohms_law(current=2, resistance=5), 10)

    def test_solve_for_current(self):
        self.assertEqual(ohms_law(voltage=10, resistance=5), 2)

    def test_two_unknowns_rejected(self):
        with self.assertRaises(CircuitError):
            ohms_law(voltage=10)

    def test_zero_resistance_rejected(self):
        with self.assertRaises(CircuitError):
            current(10, 0)

    def test_float_rejected(self):
        with self.assertRaises(CircuitError):
            voltage(1.5, 2)


class ResistanceTest(unittest.TestCase):
    def test_series(self):
        self.assertEqual(series_resistance([2, 3]), 5)

    def test_parallel(self):
        self.assertEqual(parallel_resistance([2, 3]), Fraction(6, 5))

    def test_parallel_of_equal(self):
        self.assertEqual(parallel_resistance([4, 4]), 2)

    def test_parallel_less_than_smallest(self):
        self.assertLess(parallel_resistance([2, 10]), 2)

    def test_series_greater_than_largest(self):
        self.assertGreater(series_resistance([2, 10]), 10)

    def test_empty_rejected(self):
        with self.assertRaises(CircuitError):
            series_resistance([])
        with self.assertRaises(CircuitError):
            parallel_resistance([])

    def test_zero_resistance_in_parallel_rejected(self):
        with self.assertRaises(CircuitError):
            parallel_resistance([0, 5])

    def test_ladder(self):
        # 2 || 3 = 6/5, in series with 4 -> 26/5
        self.assertEqual(equivalent_resistance([[2, 3], [4]]), Fraction(26, 5))

    def test_divider(self):
        self.assertEqual(voltage_divider(10, 1000, 1000), 5)

    def test_divider_scales_with_ratio(self):
        self.assertEqual(voltage_divider(12, 3, 1), 3)

    def test_current_divider(self):
        self.assertEqual(current_divider(6, 2, 2), 3)

    def test_thevenin(self):
        self.assertEqual(thevenin_resistance(12, 2), 6)


class PowerTest(unittest.TestCase):
    def test_power_from_v_and_i(self):
        self.assertEqual(power_voltage_current(10, 2), 20)

    def test_power_from_i_and_r(self):
        self.assertEqual(power_current_resistance(2, 5), 20)

    def test_power_from_v_and_r(self):
        self.assertEqual(power_voltage_resistance(10, 5), 20)

    def test_three_power_formulas_agree(self):
        r = Fraction(5)
        i = Fraction(2)
        v = i * r
        self.assertEqual(power_voltage_current(v, i), power_current_resistance(i, r))
        self.assertEqual(power_voltage_current(v, i), power_voltage_resistance(v, r))

    def test_energy(self):
        self.assertEqual(electrical_energy(100, 3600), 360000)

    def test_kwh(self):
        self.assertEqual(energy_kwh(2000, 3), 6)

    def test_negative_time_rejected(self):
        with self.assertRaises(CircuitError):
            electrical_energy(100, -1)


class CapacitorTest(unittest.TestCase):
    def test_series_opposite_rule(self):
        self.assertEqual(capacitance_series([2, 2]), 1)

    def test_parallel_adds(self):
        self.assertEqual(capacitance_parallel([2, 3]), 5)

    def test_charge(self):
        self.assertEqual(charge("0.001", 10), Fraction(1, 100))

    def test_stored_energy(self):
        self.assertEqual(stored_capacitor_energy(2, 3), 9)

    def test_time_constant(self):
        self.assertEqual(rc_time_constant(1000, "0.001"), 1)

    def test_empty_rejected(self):
        with self.assertRaises(CircuitError):
            capacitance_series([])


class MeshTest(unittest.TestCase):
    def test_two_loop_network(self):
        result = solve_mesh([[10, -5], [-5, 15]], [12, 0])
        self.assertEqual(result.currents, (Fraction(36, 25), Fraction(12, 25)))

    def test_residuals_are_zero(self):
        result = solve_mesh([[10, -5], [-5, 15]], [12, 0])
        self.assertTrue(result.is_consistent())
        for residual in result.residuals():
            self.assertEqual(residual, 0)

    def test_single_loop(self):
        result = solve_mesh([[10]], [20])
        self.assertEqual(result.currents, (2,))

    def test_singular_network_rejected(self):
        with self.assertRaises(CircuitError):
            solve_mesh([[5, 5], [5, 5]], [10, 10])

    def test_non_square_rejected(self):
        with self.assertRaises(CircuitError):
            solve_mesh([[1, 2, 3]], [1])

    def test_wrong_source_count(self):
        with self.assertRaises(CircuitError):
            solve_mesh([[10, -5], [-5, 15]], [12])

    def test_render(self):
        self.assertIn("mesh currents", str(solve_mesh([[10]], [20])))


class ACReactanceTest(unittest.TestCase):
    def test_capacitive_reactance_is_inexact(self):
        result = capacitive_reactance(50, "0.000001")
        self.assertIn("pi", result.expression)
        self.assertAlmostEqual(result.as_float(), 3183.1, places=1)

    def test_inductive_reactance(self):
        result = inductive_reactance(50, "0.001")
        self.assertAlmostEqual(result.as_float(), 0.3142, places=3)

    def test_impedance(self):
        self.assertAlmostEqual(impedance_magnitude(3, 4).as_float(), 5, places=6)

    def test_resonance(self):
        result = resonant_frequency("0.001", "0.000001")
        self.assertGreater(result.as_float(), 0)


class ExactnessTest(unittest.TestCase):
    def test_exact_results_are_fractions(self):
        for value in (
            series_resistance([2, 3]),
            parallel_resistance([2, 3]),
            voltage_divider(10, 1, 1),
            solve_mesh([[10]], [20]).currents[0],
        ):
            self.assertIsInstance(value, Fraction)

    def test_determinism(self):
        self.assertEqual(solve_mesh([[10, -5], [-5, 15]], [12, 0]).currents,
                         solve_mesh([[10, -5], [-5, 15]], [12, 0]).currents)


if __name__ == "__main__":
    unittest.main()
