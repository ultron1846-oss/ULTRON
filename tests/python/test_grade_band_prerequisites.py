"""Tests for the curated grade-band prerequisite graph."""
import subprocess
import sys
import unittest
from pathlib import Path

from ultron_core.curriculum_prerequisites import load_grade_band_prerequisites


ROOT = Path(__file__).resolve().parents[1]


class GradeBandPrerequisiteTests(unittest.TestCase):
    def test_all_45_generator_catalog_topics_are_mapped(self):
        mapping = load_grade_band_prerequisites()
        self.assertEqual(mapping.source_topic_count, 45)
        self.assertEqual(mapping.mapped_topic_count, 45)
        self.assertEqual(len(mapping.topological_order), 45)
        self.assertEqual(len(mapping.coverage_fields), 12)
        positions = {topic: index for index, topic in enumerate(mapping.topological_order)}
        for topic, parents in mapping.prerequisites.items():
            self.assertNotIn(topic, parents)
            for parent in parents:
                self.assertIn(parent, mapping.prerequisites)
                self.assertLess(positions[parent], positions[topic])

    def test_namespaced_ids_disambiguate_duplicate_topic_names(self):
        mapping = load_grade_band_prerequisites()
        grade_7_8 = "g7_8:linear_equations"
        grade_8_9 = "g8_9:linear_equations"
        self.assertIn(grade_7_8, mapping.prerequisites)
        self.assertIn(grade_8_9, mapping.prerequisites)
        self.assertNotEqual(grade_7_8, grade_8_9)
        self.assertTrue(mapping.is_prerequisite(grade_7_8, grade_8_9))
        self.assertTrue(
            mapping.is_prerequisite(
                "g8_9:linear_equations", "g8_10:systems_of_equations"
            )
        )

    def test_cross_band_foundations_and_calculus_chain(self):
        mapping = load_grade_band_prerequisites()
        self.assertTrue(mapping.is_prerequisite("g1_2:counting", "g1_2:addition"))
        self.assertTrue(
            mapping.is_prerequisite("g3_4:fractions_basics", "g5_6:fraction_operations")
        )
        self.assertTrue(
            mapping.is_prerequisite("g5_6:fraction_operations", "g7_8:linear_equations")
        )
        self.assertTrue(
            mapping.is_prerequisite("g11_12:derivatives", "g11_12:definite_integrals")
        )

    def test_transitive_prerequisite_closure_is_topologically_ordered(self):
        mapping = load_grade_band_prerequisites()
        closure = mapping.prerequisite_closure("g11_12:definite_integrals")
        self.assertIn("g11_12:limits", closure)
        self.assertIn("g11_12:derivatives", closure)
        self.assertIn("g8_10:functions", closure)
        self.assertIn("g9_12:sequences_series", closure)
        self.assertNotIn("g11_12:definite_integrals", closure)
        positions = {topic: index for index, topic in enumerate(mapping.topological_order)}
        self.assertEqual(tuple(sorted(closure, key=positions.__getitem__)), closure)

    def test_registry_render_and_prerequisite_map_are_in_sync(self):
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/math_generators/build_grade_band_prerequisites.py"),
                "--check",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
        self.assertIn("45 namespaced grade-band topics", result.stdout)


if __name__ == "__main__":
    unittest.main()
