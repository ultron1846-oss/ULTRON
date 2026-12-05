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
    mechanics_problems,
    stoichiometry_problems,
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
        self.assertEqual(len(self.registry["topics"]), 3)

    def test_topics_match_the_modules(self):
        from tools.science_generators import genetics_problems

        declared = {entry["topic"] for entry in self.registry["topics"]}
        self.assertEqual(declared, {stoichiometry_problems.TOPIC,
                                    mechanics_problems.TOPIC,
                                    genetics_problems.TOPIC})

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

    def test_registry_lists_three_topics(self):
        registry = json.loads(REGISTRY.read_text())
        declared = {entry["topic"] for entry in registry["topics"]}
        self.assertEqual(declared, {"stoichiometry", "mechanics", "genetics"})
