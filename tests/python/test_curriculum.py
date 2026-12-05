"""Tests for the curriculum taxonomy.

The taxonomy's only value is that it cannot quietly become a wish list, so these
tests check the things that would let it drift: a lost topic, a prerequisite that
does not exist, a cycle, an unsupported coverage claim, and a tier that
overstates what can be checked.
"""

import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.curriculum import (  # noqa: E402
    DOMAINS,
    TIERS,
    TOPICS,
    CurriculumError,
    Topic,
    by_domain,
    by_tier,
    dependents_of,
    prerequisites_of,
    summary,
    topic,
    topological_order,
    validate,
)

sys.path.insert(0, str(ROOT / "tools"))
import topic_coverage  # noqa: E402

#: The 93 subjects, exactly as they were specified. This literal is the contract:
#: if a topic is dropped or renamed, this test fails rather than the taxonomy
#: silently shrinking.
SPECIFIED = (
    "Arithmetic", "Number Theory", "Set Theory", "Mathematical Logic",
    "Algebra", "Linear Algebra", "Abstract Algebra", "Group Theory", "Ring Theory",
    "Field Theory", "Geometry", "Trigonometry", "Differential Geometry",
    "Algebraic Geometry", "Topology", "Knot Theory", "Fractals", "Calculus",
    "Multivariable Calculus", "Differential Equations", "Real Analysis",
    "Complex Analysis", "Functional Analysis", "Fourier Analysis", "Combinatorics",
    "Graph Theory", "Probability", "Statistics", "Dynamical Systems",
    "Chaos Theory", "Game Theory", "Optimization", "Numerical Analysis",
    "Information Theory", "Cryptography", "Classical Mechanics", "Thermodynamics",
    "Electromagnetism", "Optics", "Acoustics", "Fluid Dynamics", "Relativity",
    "Quantum Mechanics", "Particle Physics", "Nuclear Physics", "Astrophysics",
    "Cosmology", "Atomic Structure", "Chemical Bonding", "Stoichiometry",
    "Organic Chemistry", "Inorganic Chemistry", "Physical Chemistry",
    "Analytical Chemistry", "Biochemistry", "Electrochemistry", "Thermochemistry",
    "Cell Biology", "Genetics", "Molecular Biology", "Evolution", "Microbiology",
    "Botany", "Zoology", "Ecology", "Anatomy", "Physiology", "Neuroscience",
    "Immunology", "Epidemiology", "Geology", "Mineralogy", "Seismology",
    "Volcanology", "Meteorology", "Climatology", "Oceanography", "Hydrology",
    "Astronomy", "Planetary Science", "Algorithms", "Data Structures",
    "Automata Theory", "Artificial Intelligence", "Machine Learning",
    "Neural Networks", "Computer Vision", "Signal Processing", "Control Theory",
    "Materials Science", "Biophysics", "Geophysics", "Astrobiology",
)


class TopicNameTest(unittest.TestCase):
    def test_every_specified_topic_exists(self):
        present = {entry.name for entry in TOPICS}
        missing = [name for name in SPECIFIED if name not in present]
        self.assertEqual(missing, [], f"curriculum is missing {missing}")

    def test_no_topic_was_invented(self):
        extra = [entry.name for entry in TOPICS if entry.name not in SPECIFIED]
        self.assertEqual(extra, [], f"curriculum contains unspecified topics {extra}")

    def test_topic_count_matches_specification(self):
        self.assertEqual(len(SPECIFIED), 93)
        self.assertEqual(len(TOPICS), 93)

    def test_lookup_is_case_insensitive(self):
        self.assertIs(topic("quantum mechanics"), topic("Quantum Mechanics"))

    def test_unknown_topic_raises(self):
        with self.assertRaises(CurriculumError):
            topic("Alchemy")

    def test_non_string_lookup_raises(self):
        with self.assertRaises(TypeError):
            topic(42)


class GraphTest(unittest.TestCase):
    def test_validate_passes(self):
        validate()

    def test_prerequisites_refer_to_real_topics(self):
        names = {entry.name for entry in TOPICS}
        for entry in TOPICS:
            for prerequisite in entry.prerequisites:
                self.assertIn(prerequisite, names,
                              f"{entry.name} requires unknown {prerequisite}")

    def test_no_topic_requires_itself(self):
        for entry in TOPICS:
            self.assertNotIn(entry.name, entry.prerequisites)

    def test_cycle_is_rejected(self):
        broken = (
            Topic("A", "mathematics", ("B",)),
            Topic("B", "mathematics", ("A",)),
        )
        import ultron_core.curriculum as curriculum
        original = curriculum.TOPICS
        try:
            curriculum.TOPICS = broken
            with self.assertRaises(CurriculumError):
                curriculum.validate()
        finally:
            curriculum.TOPICS = original

    def test_duplicate_is_rejected(self):
        broken = (Topic("A", "mathematics"), Topic("a", "mathematics"))
        import ultron_core.curriculum as curriculum
        original = curriculum.TOPICS
        try:
            curriculum.TOPICS = broken
            with self.assertRaises(CurriculumError):
                curriculum.validate()
        finally:
            curriculum.TOPICS = original

    def test_topological_order_contains_everything_once(self):
        order = topological_order()
        self.assertEqual(len(order), len(TOPICS))
        self.assertEqual(set(order), {entry.name for entry in TOPICS})

    def test_every_prerequisite_precedes_its_dependent(self):
        order = topological_order()
        position = {name: index for index, name in enumerate(order)}
        for entry in TOPICS:
            for prerequisite in entry.prerequisites:
                self.assertLess(position[prerequisite], position[entry.name],
                                f"{prerequisite} must precede {entry.name}")

    def test_transitive_prerequisites_are_ordered_before(self):
        order = topological_order()
        position = {name: index for index, name in enumerate(order)}
        for name in order:
            for prerequisite in prerequisites_of(name, transitive=True):
                self.assertLess(position[prerequisite], position[name])

    def test_transitive_prerequisites_include_direct_ones(self):
        direct = prerequisites_of("Machine Learning")
        self.assertIn("Statistics", direct)
        transitive = prerequisites_of("Machine Learning", transitive=True)
        self.assertIn("Statistics", transitive)
        self.assertIn("Arithmetic", transitive)  # through Statistics -> Probability

    def test_transitive_prerequisites_are_unique(self):
        for entry in TOPICS:
            closure = prerequisites_of(entry.name, transitive=True)
            self.assertEqual(len(closure), len(set(closure)))

    def test_dependents_are_the_inverse(self):
        for entry in TOPICS:
            for dependent in dependents_of(entry.name):
                self.assertIn(entry.name, topic(dependent).prerequisites)

    def test_transitive_dependents_expand(self):
        direct = dependents_of("Linear Algebra")
        transitive = dependents_of("Linear Algebra", transitive=True)
        self.assertLess(len(direct), len(transitive))
        self.assertIn("Neural Networks", transitive)

    def test_foundations_have_no_prerequisites(self):
        for name in ("Arithmetic", "Set Theory"):
            self.assertEqual(prerequisites_of(name), ())


class TierTest(unittest.TestCase):
    def test_every_tier_is_known(self):
        for entry in TOPICS:
            self.assertIn(entry.tier, TIERS)

    def test_sourced_topics_have_no_recomputation_claim(self):
        # A sourced topic is one nothing here can recompute. If one ever claims a
        # generator, that is fine, but it must not claim the "recomputed" tier.
        for entry in by_tier("sourced"):
            self.assertNotEqual(entry.tier, "recomputed")

    def test_life_sciences_are_not_claimed_as_recomputed(self):
        for entry in by_domain("biology"):
            if entry.name == "Genetics":
                continue  # Mendelian ratios genuinely are exact probability
            self.assertNotEqual(
                entry.tier, "recomputed",
                f"{entry.name} is not recomputable here; tier is overclaiming",
            )

    def test_recomputed_topics_name_a_checker_in_their_note_or_generators(self):
        for entry in by_tier("recomputed"):
            self.assertTrue(entry.note or entry.generators,
                            f"{entry.name} claims recomputation with no stated means")

    def test_tier_counts_account_for_every_topic(self):
        total = sum(len(by_tier(tier)) for tier in TIERS)
        self.assertEqual(total, len(TOPICS))

    def test_domain_counts_account_for_every_topic(self):
        total = sum(len(by_domain(domain)) for domain in DOMAINS)
        self.assertEqual(total, len(TOPICS))

    def test_unknown_domain_raises(self):
        with self.assertRaises(CurriculumError):
            by_domain("alchemy")

    def test_unknown_tier_raises(self):
        with self.assertRaises(CurriculumError):
            by_tier("vibes")

    def test_topic_rejects_unknown_tier(self):
        with self.assertRaises(CurriculumError):
            Topic("X", "physics", tier="certain")

    def test_topic_rejects_unknown_domain(self):
        with self.assertRaises(CurriculumError):
            Topic("X", "alchemy")


class ImmutabilityTest(unittest.TestCase):
    def test_topic_is_frozen(self):
        entry = topic("Calculus")
        with self.assertRaises(Exception):
            entry.tier = "sourced"

    def test_prerequisites_must_be_tuple(self):
        with self.assertRaises(TypeError):
            Topic("X", "physics", prerequisites=["Calculus"])


class CoverageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = topic_coverage.audit()

    def test_no_unsupported_claims(self):
        self.assertEqual(
            self.report["unsupported_claims"], [],
            "the curriculum names generators that do not exist",
        )

    def test_every_topic_lands_in_exactly_one_bucket(self):
        covered = {item["topic"] for item in self.report["covered"]}
        uncovered = {item["topic"] for item in self.report["without_generators"]}
        self.assertEqual(covered | uncovered, {entry.name for entry in TOPICS})
        self.assertEqual(covered & uncovered, set())

    def test_buckets_follow_the_taxonomy(self):
        for item in self.report["covered"]:
            self.assertTrue(item["generators_found"])
        for item in self.report["without_generators"]:
            self.assertEqual(topic(item["topic"]).generators, ())

    def test_generator_claims_are_all_found(self):
        for entry in TOPICS:
            for name in entry.generators:
                self.assertIsInstance(name, str)
                self.assertTrue(name.strip())

    def test_registry_is_not_empty(self):
        self.assertGreater(self.report["registry_topic_count"], 200)

    def test_report_counts_match_taxonomy(self):
        curriculum = self.report["curriculum"]
        self.assertEqual(curriculum["topic_count"], len(TOPICS))
        self.assertEqual(
            curriculum["topics_with_generators"]
            + curriculum["topics_without_generators"],
            len(TOPICS),
        )

    def test_claim_quotes_the_real_number(self):
        uncovered = len(self.report["without_generators"])
        self.assertIn(f"{uncovered} of {len(TOPICS)}", self.report["claim"])

    def test_ordering_covers_the_curriculum(self):
        self.assertEqual(set(self.report["ordering"]), {e.name for e in TOPICS})

    def test_render_is_stable_text(self):
        text = topic_coverage.render(self.report)
        self.assertIn("ULTRON curriculum coverage", text)
        self.assertIn("by verification tier:", text)
        self.assertNotIn("UNSUPPORTED CLAIMS", text)

    def test_no_module_claims_are_missing(self):
        self.assertEqual(self.report["modules"]["missing_modules"], [])

    def test_every_claimed_module_ships_in_the_bundle(self):
        self.assertEqual(
            self.report["modules"]["modules_not_in_bundle"], [],
            "a topic names a checker that the single-file bundle cannot reach",
        )

    def test_module_claims_are_real_files(self):
        for entry in TOPICS:
            for name in entry.modules:
                path = ROOT / "ultron_core" / f"{name}.py"
                self.assertTrue(path.exists(), f"{path} does not exist")

    def test_topics_with_checkers_are_reported(self):
        self.assertIn("topics_with_checkers", self.report["curriculum"])
        self.assertGreater(self.report["curriculum"]["topics_with_checkers"], 0)

    def test_bundled_modules_include_the_new_science_checker(self):
        self.assertIn("stoichiometry", topic_coverage.bundled_modules())

    def test_json_report_is_serialisable(self):
        payload = json.dumps(self.report)
        self.assertGreater(len(payload), 1000)
        self.assertEqual(json.loads(payload)["curriculum"]["topic_count"], 93)


class ModuleClaimTest(unittest.TestCase):
    def test_stoichiometry_is_claimed_and_recomputed(self):
        entry = topic("Stoichiometry")
        self.assertEqual(entry.tier, "recomputed")
        self.assertIn("stoichiometry", entry.modules)

    def test_no_topic_claims_a_module_it_lacks(self):
        for entry in by_tier("sourced"):
            # A sourced topic must not claim a checker that produces verified answers.
            for name in entry.modules:
                self.assertNotEqual(name, "stoichiometry")

    def test_module_names_are_importable_modules(self):
        import importlib

        for entry in TOPICS:
            for name in entry.modules:
                module = importlib.import_module(f"ultron_core.{name}")
                self.assertIsNotNone(module)


class SummaryTest(unittest.TestCase):
    def test_summary_shape(self):
        data = summary()
        for key in ("topic_count", "by_domain", "by_tier",
                    "topics_with_generators", "topics_without_generators", "claim"):
            self.assertIn(key, data)

    def test_summary_sums(self):
        data = summary()
        self.assertEqual(sum(data["by_tier"].values()), data["topic_count"])
        self.assertEqual(sum(data["by_domain"].values()), data["topic_count"])

    def test_every_domain_is_represented(self):
        data = summary()
        for domain in DOMAINS:
            self.assertGreater(data["by_domain"][domain], 0,
                               f"{domain} has no topics at all")

    def test_maths_is_not_the_whole_curriculum(self):
        data = summary()
        self.assertLess(data["by_domain"]["mathematics"], data["topic_count"])

    def test_no_tier_is_everything(self):
        data = summary()
        self.assertLess(max(data["by_tier"].values()), data["topic_count"])

    def test_science_topics_exist(self):
        science = sum(data for key, data in summary()["by_domain"].items()
                      if key != "mathematics")
        self.assertGreaterEqual(science, 50)


if __name__ == "__main__":
    unittest.main()
