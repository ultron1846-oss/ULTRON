"""Tests for exact thermodynamics.

Oracles: the first law around closed cycles, the ``Cp - Cv = R`` identity, and
known efficiencies (Carnot at 600/300 K is exactly one half).
"""

import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.thermodynamics import (  # noqa: E402
    R,
    GasState,
    Process,
    ThermodynamicsError,
    adiabatic_work,
    carnot_efficiency,
    celsius,
    check_cycle,
    cubic_expansion,
    cycle_efficiency,
    degrees_of_freedom_heat_capacity,
    fahrenheit_to_celsius,
    heat_pump_cop,
    ideal_gas_pressure,
    ideal_gas_temperature,
    ideal_gas_volume,
    isobaric_heat,
    isobaric_work,
    isochoric_heat,
    isothermal_work,
    kelvin,
    moles_from_pvt,
    refrigerator_cop,
    thermal_energy_change,
)


class TemperatureTest(unittest.TestCase):
    def test_celsius_to_kelvin(self):
        self.assertEqual(celsius(0), Fraction("273.15"))

    def test_fahrenheit_freezing(self):
        self.assertEqual(fahrenheit_to_celsius(32), 0)

    def test_fahrenheit_boiling(self):
        self.assertEqual(fahrenheit_to_celsius(212), 100)

    def test_negative_kelvin_rejected(self):
        with self.assertRaises(ThermodynamicsError):
            kelvin(-1)

    def test_float_rejected(self):
        with self.assertRaises(ThermodynamicsError):
            celsius(1.5)


class IdealGasTest(unittest.TestCase):
    def test_pressure_from_others(self):
        pressure = ideal_gas_pressure(1, Fraction("0.0224"), 273)
        self.assertGreater(pressure, 100000)

    def test_round_trip_consistency(self):
        volume = ideal_gas_volume(1, "101325", "300")
        pressure = ideal_gas_pressure(1, volume, "300")
        self.assertEqual(pressure, Fraction("101325"))

    def test_temperature_recovered(self):
        temperature = ideal_gas_temperature("101325", "0.0246", 1)
        self.assertEqual(temperature, Fraction("101325") * Fraction("0.0246") / R)

    def test_moles(self):
        moles = moles_from_pvt("101325", "0.0246", "300")
        self.assertGreater(moles, 0)
        self.assertLess(moles, 2)

    def test_state_rejects_inconsistent_triple(self):
        with self.assertRaises(ThermodynamicsError):
            GasState(pressure=Fraction(1), volume=Fraction(1), moles=Fraction(1),
                     temperature=Fraction(1))

    def test_state_from_parts_requires_one_unknown(self):
        with self.assertRaises(ThermodynamicsError):
            GasState.from_parts(moles=1, temperature=300)

    def test_state_accepts_consistent_triple(self):
        volume = ideal_gas_volume(1, "101325", "300")
        state = GasState(pressure=Fraction("101325"), volume=volume,
                         moles=Fraction(1), temperature=Fraction(300))
        self.assertEqual(state.moles, 1)

    def test_isothermal_keeps_temperature(self):
        state = GasState.from_parts(moles=1, temperature="300", pressure="101325")
        other = state.isothermal(state.volume * 2)
        self.assertEqual(other.temperature, state.temperature)
        self.assertEqual(other.pressure * 2, state.pressure)

    def test_negative_values_rejected(self):
        with self.assertRaises(ThermodynamicsError):
            ideal_gas_pressure(-1, 1, 300)
        with self.assertRaises(ThermodynamicsError):
            ideal_gas_volume(1, -1, 300)


class HeatCapacityTest(unittest.TestCase):
    def test_monatomic(self):
        cv, cp = degrees_of_freedom_heat_capacity(3)
        self.assertEqual(cv, Fraction(3, 2) * R)

    def test_mayer_relation(self):
        for degrees in range(1, 13):
            cv, cp = degrees_of_freedom_heat_capacity(degrees)
            self.assertEqual(cp - cv, R)

    def test_bad_degrees(self):
        for value in (0, 13, 2.5, True):
            with self.assertRaises(ThermodynamicsError):
                degrees_of_freedom_heat_capacity(value)

    def test_isobaric_heat_matches_cp(self):
        _, cp = degrees_of_freedom_heat_capacity(5)
        self.assertEqual(isobaric_heat(2, 10, degrees=5), 2 * cp * 10)

    def test_isochoric_heat_matches_cv(self):
        cv, _ = degrees_of_freedom_heat_capacity(5)
        self.assertEqual(isochoric_heat(2, 10, degrees=5), 2 * cv * 10)

    def test_isobaric_work(self):
        self.assertEqual(isobaric_work(1, 10), 10 * R)


class WorkTest(unittest.TestCase):
    def test_isothermal_doubling(self):
        result = isothermal_work(1, "300", "2")
        self.assertIn("ln(2)", result.expression)
        self.assertAlmostEqual(result.as_float(), 1 * float(R) * 300 * 0.693147, places=2)

    def test_isothermal_no_change_is_exact_zero(self):
        result = isothermal_work(1, "300", "1")
        self.assertEqual(result.approx, 0)

    def test_adiabatic_work(self):
        cv, _ = degrees_of_freedom_heat_capacity(5)
        self.assertEqual(adiabatic_work(1, 400, 300, degrees=5), cv * 100)

    def test_heat_minus_work_is_energy(self):
        self.assertEqual(thermal_energy_change(100, 40), 60)


class EfficiencyTest(unittest.TestCase):
    def test_carnot_half(self):
        self.assertEqual(carnot_efficiency(600, 300), Fraction(1, 2))

    def test_carnot_zero_when_equal(self):
        self.assertEqual(carnot_efficiency(300, 300), 0)

    def test_cold_above_hot_rejected(self):
        with self.assertRaises(ThermodynamicsError):
            carnot_efficiency(300, 400)

    def test_heat_pump_cop(self):
        self.assertEqual(heat_pump_cop(300, 280), 15)

    def test_refrigerator_cop(self):
        self.assertEqual(refrigerator_cop(300, 280), 14)

    def test_cop_requires_hot_above_cold(self):
        with self.assertRaises(ThermodynamicsError):
            heat_pump_cop(280, 300)
        with self.assertRaises(ThermodynamicsError):
            refrigerator_cop(280, 300)

    def test_pump_cop_exceeds_fridge_cop_by_one(self):
        self.assertEqual(heat_pump_cop(300, 280), refrigerator_cop(300, 280) + 1)


class CycleTest(unittest.TestCase):
    def test_balanced_cycle(self):
        steps = [Process("expand", 100, 40), Process("rest", -60, 0)]
        self.assertTrue(check_cycle(steps))

    def test_unbalanced_cycle_detected(self):
        self.assertFalse(check_cycle([Process("only", 100, 40)]))

    def test_empty_cycle_rejected(self):
        with self.assertRaises(ThermodynamicsError):
            check_cycle([])

    def test_efficiency(self):
        steps = [Process("in", 100, 0), Process("out", -60, 40)]
        self.assertEqual(cycle_efficiency(steps), Fraction(2, 5))

    def test_efficiency_requires_heat_input(self):
        with self.assertRaises(ThermodynamicsError):
            cycle_efficiency([Process("out", -60, 40)])

    def test_process_energy_change(self):
        self.assertEqual(Process("x", 100, 40).energy_change, 60)

    def test_process_needs_name(self):
        with self.assertRaises(ThermodynamicsError):
            Process("", 1, 1)


class ExpansionTest(unittest.TestCase):
    def test_linear_expansion(self):
        self.assertEqual(cubic_expansion(1, "0.000012", 50), Fraction("0.0006"))

    def test_float_rejected(self):
        with self.assertRaises(ThermodynamicsError):
            cubic_expansion(1.0, "0.000012", 50)

    def test_no_change_is_zero(self):
        self.assertEqual(cubic_expansion(5, "0.000012", 0), 0)


class ExactnessTest(unittest.TestCase):
    def test_all_exact_paths_return_fractions(self):
        values = (
            carnot_efficiency(600, 300),
            heat_pump_cop(300, 280),
            isobaric_work(1, 10),
            thermal_energy_change(100, 40),
            cubic_expansion(1, "0.001", 10),
        )
        for value in values:
            self.assertIsInstance(value, Fraction)

    def test_determinism(self):
        self.assertEqual(carnot_efficiency(500, 300), carnot_efficiency(500, 300))


if __name__ == "__main__":
    unittest.main()
