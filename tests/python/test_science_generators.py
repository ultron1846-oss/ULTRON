"""Tests for the science generators.

The generators claim independent validation, so the tests hold them to it: every
problem must pass its own verifier, the verifier must be a genuinely different
route from the generator, and the registry must describe what the code does.
"""

import json
import pathlib
import sys
import unittest
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science_generators import (  # noqa: E402
    circuits_problems,
    fluids_problems,
    mechanics_problems,
    quantum_problems,
    relativity_problems,
    stoichiometry_problems,
    thermodynamics_problems,
    waves_problems,
)
from tools.science_generators.mechanics_problems import (  # noqa: E402
    MechanicsProblem,
    build_mechanics_fields,
    verify_mechanics_problem,
)
from tools.science_generators.stoichiometry_problems import (  # noqa: E402
    MAX_SEED,
    REACTIONS,
    StoichiometryProblem,
    build_stoichiometry_fields,
    verify_stoichiometry_problem,
)

REGISTRY = ROOT / "tools" / "science_generators" / "registry.json"


class StoichiometryGeneratorTest(unittest.TestCase):
    def test_generated_problems_verify(self):
        for problem in stoichiometry_problems.generate(25, seed=0):
            self.assertTrue(verify_stoichiometry_problem(problem))

    def test_determinism(self):
        first = stoichiometry_problems.generate(3, seed=99)
        second = stoichiometry_problems.generate(3, seed=99)
        self.assertEqual([p.answer() for p in first], [p.answer() for p in second])

    def test_different_seeds_differ(self):
        first = stoichiometry_problems.generate(5, seed=1)
        second = stoichiometry_problems.generate(5, seed=500)
        self.assertNotEqual([p.prompt() for p in first], [p.prompt() for p in second])

    def test_all_reactions_are_exercised(self):
        seen = set()
        for seed in range(len(REACTIONS) * 3):
            field = build_stoichiometry_fields(seed)
            seen.add(str(field["problem"].equation))
        self.assertEqual(len(seen), len(REACTIONS))

    def test_answer_is_exact(self):
        problem = build_stoichiometry_fields(3)["problem"]
        self.assertIsInstance(problem.product_moles, Fraction)
        self.assertIsInstance(problem.answer()["product_moles"], str)

    def test_limiting_reagent_is_a_reactant(self):
        for problem in stoichiometry_problems.generate(20, seed=5):
            reactants = {formula for formula, _ in problem.equation.reactants}
            self.assertIn(problem.limiting, reactants)

    def test_product_belongs_to_the_equation(self):
        for problem in stoichiometry_problems.generate(20, seed=8):
            self.assertEqual(
                problem.equation.side_of(problem.product), "product"
            )

    def test_tampered_answer_is_rejected(self):
        problem = build_stoichiometry_fields(2)["problem"]
        broken = StoichiometryProblem(
            seed=problem.seed,
            equation=problem.equation,
            amounts=problem.amounts,
            product=problem.product,
            limiting=problem.limiting,
            product_moles=problem.product_moles * 2,
        )
        self.assertFalse(verify_stoichiometry_problem(broken))

    def test_wrong_verifier_type(self):
        with self.assertRaises(TypeError):
            verify_stoichiometry_problem("not a problem")

    def test_bad_count(self):
        with self.assertRaises(ValueError):
            stoichiometry_problems.generate(-1)
        with self.assertRaises(ValueError):
            stoichiometry_problems.generate(1001)

    def test_bad_seed(self):
        with self.assertRaises(ValueError):
            build_stoichiometry_fields(MAX_SEED)
        with self.assertRaises(TypeError):
            build_stoichiometry_fields("3")

    def test_prompt_mentions_every_reactant(self):
        problem = build_stoichiometry_fields(4)["problem"]
        prompt = problem.prompt()
        for formula, _ in problem.amounts:
            self.assertIn(formula, prompt)

    def test_to_dict_is_serialisable(self):
        payload = json.dumps(build_stoichiometry_fields(1)["problem"].to_dict())
        self.assertIn("limiting_reagent", payload)


class MechanicsGeneratorTest(unittest.TestCase):
    def test_generated_problems_verify(self):
        for problem in mechanics_problems.generate(25, seed=0):
            self.assertTrue(verify_mechanics_problem(problem))

    def test_determinism(self):
        first = mechanics_problems.generate(4, seed=17)
        second = mechanics_problems.generate(4, seed=17)
        self.assertEqual([p.answer() for p in first], [p.answer() for p in second])

    def test_tampered_displacement_is_rejected(self):
        problem = build_mechanics_fields(6)["problem"]
        broken = MechanicsProblem(
            seed=problem.seed,
            initial_velocity=problem.initial_velocity,
            acceleration=problem.acceleration,
            time=problem.time,
            displacement=problem.displacement + 1,
            final_velocity=problem.final_velocity,
        )
        self.assertFalse(verify_mechanics_problem(broken))

    def test_tampered_velocity_is_rejected(self):
        problem = build_mechanics_fields(6)["problem"]
        broken = MechanicsProblem(
            seed=problem.seed,
            initial_velocity=problem.initial_velocity,
            acceleration=problem.acceleration,
            time=problem.time,
            displacement=problem.displacement,
            final_velocity=problem.final_velocity + 1,
        )
        self.assertFalse(verify_mechanics_problem(broken))

    def test_zero_time_rejected(self):
        problem = build_mechanics_fields(2)["problem"]
        broken = MechanicsProblem(
            seed=problem.seed,
            initial_velocity=problem.initial_velocity,
            acceleration=problem.acceleration,
            time=Fraction(0),
            displacement=Fraction(0),
            final_velocity=problem.initial_velocity,
        )
        self.assertFalse(verify_mechanics_problem(broken))

    def test_answers_are_rational(self):
        for problem in mechanics_problems.generate(10, seed=3):
            self.assertIsInstance(problem.displacement, Fraction)
            self.assertIsInstance(problem.final_velocity, Fraction)

    def test_wrong_verifier_type(self):
        with self.assertRaises(TypeError):
            verify_mechanics_problem(42)

    def test_bad_count(self):
        with self.assertRaises(ValueError):
            mechanics_problems.generate(-3)

    def test_bad_seed(self):
        with self.assertRaises(ValueError):
            build_mechanics_fields(-1)


class RegistryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = json.loads(REGISTRY.read_text())

    def test_registry_exists_and_lists_topics(self):
        self.assertIn("topics", self.registry)
        self.assertEqual(len(self.registry["topics"]), 9)

    def test_topics_match_the_modules(self):
        from tools.science_generators import (
            circuits_problems,
            genetics_problems,
            quantum_problems,
            thermodynamics_problems,
        )

        declared = {entry["topic"] for entry in self.registry["topics"]}
        self.assertEqual(declared, {stoichiometry_problems.TOPIC,
                                    mechanics_problems.TOPIC,
                                    genetics_problems.TOPIC,
                                    thermodynamics_problems.TOPIC,
                                    circuits_problems.TOPIC,
                                    quantum_problems.TOPIC,
                                    waves_problems.TOPIC,
                                    relativity_problems.TOPIC,
                                    fluids_problems.TOPIC})

    def test_every_claim_of_validation_is_backed(self):
        for entry in self.registry["topics"]:
            self.assertTrue(entry["has_generator"])
            self.assertEqual(entry["independent_validation_status"],
                             "independently_validated")
            self.assertIn("verification", entry)

    def test_catalog_ids_are_unique(self):
        ids = [entry["catalog_id"] for entry in self.registry["topics"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_titles_are_present(self):
        for entry in self.registry["topics"]:
            self.assertTrue(entry["title"].strip())


class CoverageIntegrationTest(unittest.TestCase):
    def test_science_topics_are_visible_to_the_coverage_tool(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import topic_coverage

        available = topic_coverage.load_registries()
        self.assertIn("stoichiometry", available)
        self.assertIn("mechanics", available)
        self.assertEqual(available["stoichiometry"]["library"], "science_generators")

    def test_curriculum_claims_are_supported(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import topic_coverage

        report = topic_coverage.audit()
        self.assertEqual(report["unsupported_claims"], [])

    def test_curriculum_counts_science_generators(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import topic_coverage
        from ultron_core.curriculum import topic

        report = topic_coverage.audit()
        covered = {item["topic"] for item in report["covered"]}
        self.assertIn(topic("Stoichiometry").name, covered)
        self.assertIn(topic("Classical Mechanics").name, covered)


if __name__ == "__main__":
    unittest.main()


class GeneticsGeneratorTest(unittest.TestCase):
    def setUp(self):
        from tools.science_generators import genetics_problems

        self.genetics = genetics_problems

    def test_generated_problems_verify(self):
        for problem in self.genetics.generate(20, seed=0):
            if hasattr(problem, "recessive_probability"):
                self.assertTrue(self.genetics.verify_cross_problem(problem))
            else:
                self.assertTrue(self.genetics.verify_hardy_weinberg_problem(problem))

    def test_monohybrid_probability_is_one_quarter(self):
        found = False
        for seed in range(40):
            problem = self.genetics.build_cross_fields(seed)["problem"]
            if (problem.mother, problem.father) == ("Aa", "Aa"):
                self.assertEqual(problem.recessive_probability, Fraction(1, 4))
                found = True
        self.assertTrue(found, "no Aa x Aa cross generated")

    def test_trivial_crosses_are_excluded(self):
        for mother, father in self.genetics.CROSS_PAIRS:
            self.assertNotEqual((mother, father), ("AA", "AA"))

    def test_tampered_cross_probability_rejected(self):
        problem = self.genetics.build_cross_fields(1)["problem"]
        broken = type(problem)(
            seed=problem.seed, mother=problem.mother, father=problem.father,
            recessive_probability=problem.recessive_probability + Fraction(1, 4),
        )
        self.assertFalse(self.genetics.verify_cross_problem(broken))

    def test_hardy_weinberg_square_expansion(self):
        for seed in range(10):
            problem = self.genetics.build_hardy_weinberg_fields(seed)["problem"]
            p = problem.frequency
            expected = {"AA": p * p, "Aa": 2 * p * (1 - p), "aa": (1 - p) ** 2}
            self.assertEqual(problem.genotype_frequency, expected[problem.genotype])

    def test_tampered_hardy_weinberg_rejected(self):
        problem = self.genetics.build_hardy_weinberg_fields(3)["problem"]
        broken = type(problem)(
            seed=problem.seed, allele=problem.allele, frequency=problem.frequency,
            genotype=problem.genotype,
            genotype_frequency=problem.genotype_frequency + Fraction(1, 10),
        )
        self.assertFalse(self.genetics.verify_hardy_weinberg_problem(broken))

    def test_determinism(self):
        first = [p.answer() for p in self.genetics.generate(4, seed=8)]
        second = [p.answer() for p in self.genetics.generate(4, seed=8)]
        self.assertEqual(first, second)

    def test_bad_count_and_seed(self):
        with self.assertRaises(ValueError):
            self.genetics.generate(-1)
        with self.assertRaises(ValueError):
            self.genetics.build_cross_fields(self.genetics.MAX_SEED)
        with self.assertRaises(TypeError):
            self.genetics.build_cross_fields(1.5)

    def test_registry_includes_genetics(self):
        registry = json.loads(REGISTRY.read_text())
        declared = {entry["topic"] for entry in registry["topics"]}
        self.assertIn("genetics", declared)
        self.assertTrue({"stoichiometry", "mechanics"} <= declared)


class ThermodynamicsGeneratorTest(unittest.TestCase):
    def test_generates_the_requested_count(self):
        self.assertEqual(len(thermodynamics_problems.generate(7)), 7)

    def test_deterministic_for_a_seed(self):
        first = [p.to_dict() for p in thermodynamics_problems.generate(5, seed=11)]
        second = [p.to_dict() for p in thermodynamics_problems.generate(5, seed=11)]
        self.assertEqual(first, second)

    def test_different_seeds_differ(self):
        first = [p.to_dict()["prompt"] for p in thermodynamics_problems.generate(5, seed=0)]
        second = [p.to_dict()["prompt"] for p in thermodynamics_problems.generate(5, seed=50)]
        self.assertNotEqual(first, second)

    def test_every_problem_verifies(self):
        for problem in thermodynamics_problems.generate(40):
            if hasattr(problem, "volume_ratio"):
                self.assertTrue(thermodynamics_problems.verify_volume_ratio_problem(problem))
            else:
                self.assertTrue(thermodynamics_problems.verify_carnot_problem(problem))

    def test_volume_ratios_are_small_fractions(self):
        for problem in thermodynamics_problems.generate(20):
            if hasattr(problem, "volume_ratio"):
                self.assertLess(problem.volume_ratio.denominator, 100)

    def test_carnot_efficiency_below_one(self):
        for problem in thermodynamics_problems.generate(20):
            if hasattr(problem, "efficiency"):
                self.assertTrue(0 <= problem.efficiency < 1)

    def test_answers_are_plain_strings(self):
        for problem in thermodynamics_problems.generate(6):
            for value in problem.answer().values():
                self.assertIsInstance(value, str)

    def test_seed_range_enforced(self):
        with self.assertRaises(ValueError):
            thermodynamics_problems.generate(3, seed=thermodynamics_problems.MAX_SEED)

    def test_count_limits(self):
        with self.assertRaises(ValueError):
            thermodynamics_problems.generate(-1)
        with self.assertRaises(ValueError):
            thermodynamics_problems.generate(1001)

    def test_verifier_rejects_a_wrong_type(self):
        with self.assertRaises(TypeError):
            thermodynamics_problems.verify_carnot_problem("not a problem")


class CircuitsGeneratorTest(unittest.TestCase):
    def test_generates_the_requested_count(self):
        self.assertEqual(len(circuits_problems.generate(7)), 7)

    def test_deterministic_for_a_seed(self):
        first = [p.to_dict() for p in circuits_problems.generate(5, seed=4)]
        second = [p.to_dict() for p in circuits_problems.generate(5, seed=4)]
        self.assertEqual(first, second)

    def test_every_problem_verifies(self):
        for problem in circuits_problems.generate(40):
            if hasattr(problem, "equivalent"):
                self.assertTrue(circuits_problems.verify_network_problem(problem))
            else:
                self.assertTrue(circuits_problems.verify_energy_problem(problem))

    def test_equivalent_resistance_never_below_the_series_resistor(self):
        for problem in circuits_problems.generate(20):
            if hasattr(problem, "equivalent"):
                self.assertGreaterEqual(problem.equivalent, problem.series)

    def test_energy_is_positive(self):
        for problem in circuits_problems.generate(20):
            if hasattr(problem, "kilowatt_hours"):
                self.assertGreater(problem.kilowatt_hours, 0)

    def test_answers_are_plain_strings(self):
        for problem in circuits_problems.generate(6):
            for value in problem.answer().values():
                self.assertIsInstance(value, str)

    def test_seed_range_enforced(self):
        with self.assertRaises(ValueError):
            circuits_problems.generate(3, seed=circuits_problems.MAX_SEED)


class QuantumGeneratorTest(unittest.TestCase):
    def test_generates_the_requested_count(self):
        self.assertEqual(len(quantum_problems.generate(7)), 7)

    def test_deterministic_for_a_seed(self):
        first = [p.to_dict() for p in quantum_problems.generate(5, seed=9)]
        second = [p.to_dict() for p in quantum_problems.generate(5, seed=9)]
        self.assertEqual(first, second)

    def test_every_problem_verifies(self):
        for problem in quantum_problems.generate(40):
            if hasattr(problem, "photon_ev"):
                self.assertTrue(quantum_problems.verify_photoelectric_problem(problem))
            else:
                self.assertTrue(quantum_problems.verify_hydrogen_problem(problem))

    def test_photoelectric_kinetic_is_non_negative(self):
        for problem in quantum_problems.generate(20):
            if hasattr(problem, "kinetic_ev"):
                self.assertGreaterEqual(problem.kinetic_ev, 0)

    def test_hydrogen_ratio_exceeds_one(self):
        for problem in quantum_problems.generate(20):
            if hasattr(problem, "wavelength_ratio"):
                self.assertGreater(problem.wavelength_ratio, 1)

    def test_balmer_ratio_matches_the_closed_form(self):
        for problem in quantum_problems.generate(10):
            if hasattr(problem, "upper"):
                n = problem.upper
                self.assertEqual(problem.ratio, Fraction(n * n, n * n - 4))

    def test_answers_are_plain_strings(self):
        for problem in quantum_problems.generate(6):
            for value in problem.answer().values():
                self.assertIsInstance(value, str)

    def test_seed_range_enforced(self):
        with self.assertRaises(ValueError):
            quantum_problems.generate(3, seed=quantum_problems.MAX_SEED)


class WavesGeneratorTest(unittest.TestCase):
    def test_generates_and_verifies(self):
        problems = waves_problems.generate(20)
        self.assertEqual(len(problems), 20)
        for problem in problems:
            if hasattr(problem, "sine"):
                self.assertTrue(waves_problems.verify_critical_angle_problem(problem))
            else:
                self.assertTrue(waves_problems.verify_lens_problem(problem))

    def test_deterministic(self):
        first = [p.to_dict() for p in waves_problems.generate(6, seed=3)]
        second = [p.to_dict() for p in waves_problems.generate(6, seed=3)]
        self.assertEqual(first, second)

    def test_critical_sines_are_proper_fractions(self):
        for problem in waves_problems.generate(20):
            if hasattr(problem, "sine"):
                self.assertGreater(problem.sine, 0)
                self.assertLess(problem.sine, 1)

    def test_real_images_are_positive(self):
        for problem in waves_problems.generate(20):
            if hasattr(problem, "image_distance"):
                self.assertGreater(problem.image_distance, 0)
                self.assertLess(problem.magnification, 0)

    def test_lens_answers_satisfy_the_equation(self):
        for problem in waves_problems.generate(10):
            if hasattr(problem, "focal_length"):
                self.assertEqual(
                    Fraction(1, problem.focal_length),
                    Fraction(1, problem.object_distance) + Fraction(1, problem.image_distance),
                )

    def test_seed_bounds(self):
        with self.assertRaises(ValueError):
            waves_problems.generate(2, seed=waves_problems.MAX_SEED)
        with self.assertRaises(ValueError):
            waves_problems.generate(-1)


class RelativityGeneratorTest(unittest.TestCase):
    def test_generates_and_verifies(self):
        problems = relativity_problems.generate(20)
        self.assertEqual(len(problems), 20)
        for problem in problems:
            if hasattr(problem, "result_beta"):
                self.assertTrue(relativity_problems.verify_addition_problem(problem))
            else:
                self.assertTrue(relativity_problems.verify_dilation_problem(problem))

    def test_deterministic(self):
        first = [p.to_dict() for p in relativity_problems.generate(6, seed=7)]
        second = [p.to_dict() for p in relativity_problems.generate(6, seed=7)]
        self.assertEqual(first, second)

    def test_no_result_reaches_light_speed(self):
        for problem in relativity_problems.generate(30):
            if hasattr(problem, "result_beta"):
                self.assertLess(problem.result_beta, 1)

    def test_composition_exceeds_both_inputs(self):
        for problem in relativity_problems.generate(20):
            if hasattr(problem, "result_beta"):
                self.assertGreater(problem.result_beta, problem.first_beta)
                self.assertGreater(problem.result_beta, problem.second_beta)

    def test_dilation_is_larger_than_proper_time(self):
        for problem in relativity_problems.generate(20):
            if hasattr(problem, "dilated_time"):
                self.assertGreater(problem.dilated_time, problem.proper_time)

    def test_gamma_matches_its_beta(self):
        for problem in relativity_problems.generate(20):
            if hasattr(problem, "gamma"):
                b = float(problem.beta)
                self.assertAlmostEqual(1 / (1 - b * b) ** 0.5, float(problem.gamma), places=9)

    def test_seed_bounds(self):
        with self.assertRaises(ValueError):
            relativity_problems.generate(2, seed=relativity_problems.MAX_SEED)


class FluidsGeneratorTest(unittest.TestCase):
    def test_generates_and_verifies(self):
        problems = fluids_problems.generate(24)
        self.assertEqual(len(problems), 24)
        for problem in problems:
            if hasattr(problem, "pressure_drop"):
                self.assertTrue(fluids_problems.verify_pipe_problem(problem))
            else:
                self.assertTrue(fluids_problems.verify_flotation_problem(problem))

    def test_deterministic(self):
        first = [p.to_dict() for p in fluids_problems.generate(6, seed=12)]
        second = [p.to_dict() for p in fluids_problems.generate(6, seed=12)]
        self.assertEqual(first, second)

    def test_pipes_always_narrow(self):
        for problem in fluids_problems.generate(30):
            if hasattr(problem, "second_area"):
                self.assertLess(problem.second_area, problem.first_area)
                self.assertGreater(problem.second_speed, problem.first_speed)
                self.assertGreater(problem.pressure_drop, 0)

    def test_flow_is_conserved(self):
        for problem in fluids_problems.generate(20):
            if hasattr(problem, "first_area"):
                self.assertEqual(problem.first_area * problem.first_speed,
                                 problem.second_area * problem.second_speed)

    def test_floating_fractions_are_proper(self):
        for problem in fluids_problems.generate(20):
            if hasattr(problem, "submerged_fraction"):
                self.assertGreater(problem.submerged_fraction, 0)
                self.assertLess(problem.submerged_fraction, 1)

    def test_seed_bounds(self):
        with self.assertRaises(ValueError):
            fluids_problems.generate(2, seed=fluids_problems.MAX_SEED)
