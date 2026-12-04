"""Tests for the compressed principles.

The failure that matters here is a *caption*: a statement that sounds like a rule
but is not demonstrated by the method beside it. So every concept is checked
twice - the prose must exist and be specific, and the method must actually
recompute a case of the kind the statement describes - and the build must refuse
any concept whose method contradicts a row it claims.
"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core import principles  # noqa: E402

# One case per method, written by hand rather than taken from the corpus, so the
# tests fail if a method is quietly replaced by a lookup table.
DEMONSTRATIONS = (
    ("column_addition", "What is 99 + 1?", "100"),
    ("column_addition", "What is 5225 - 1192?", "4033"),
    ("column_addition", "What is 1000 - 1?", "999"),
    ("column_addition", "Calculate 0.5 - -57708.", "57708.5"),
    ("partial_products", "Calculate 34*6.", "204"),
    ("partial_products", "Calculate 2*518.796.", "1037.592"),
    ("long_division", "Divide 3175 by -635.", "-5"),
    ("long_division", "Divide 7 by 2.", "7/2"),
    ("remainder", "Calculate the remainder when 1345264 is divided by 22053.", "31"),
    ("euclid", "Calculate the highest common factor of 1071 and 462.", "21"),
    ("lcm_from_gcd", "Calculate the common denominator of 29/9 and 5/8.", "72"),
    ("trial_division", "List the prime factors of 13433.", "7, 19, 101"),
    ("positional_notation", "What is the tens digit of 12?", "1"),
    ("rounding", "Round -6.605 to 1 dp.", "-6.6"),
    ("rounding", "What is 745939 rounded to the nearest one hundred thousand?", "700000"),
    ("base_notation", "300313 (base 4) to base 9", "4254"),
    ("base_carrying", "In base 2, what is 1 + 1?", "10"),
    ("base_carrying", "In base 16, what is -1 - 80c?", "-80d"),
    ("balancing", "Solve 244*v = -5150 + 514 for v.", "-19"),
    ("power_rule", "What is the derivative of 156*f**4 + 311?", "624*f**3"),
    ("without_replacement", "Two letters picked without replacement from bbbhh. "
                            "Give prob of sequence hh.", "1/10"),
    ("finite_differences", "What is next in 19, 31, 43?", "55"),
    ("clock_arithmetic", "What is 714 minutes after 6:06 AM?", "6:00 PM"),
    ("sort_by_comparison", "Sort -690, -1248, 4.", "-1248, -690, 4"),
    ("kth_by_comparison", "What is the biggest value in -24, 4, 6?", "6"),
    ("nearest_by_distance", "What is the nearest to 3 in 47, 0.4, 1?", "1"),
    ("collect_like_terms", "Collect the terms in 178*z - 85*z - 94*z.", "-1*z"),
    ("evaluate_by_horner", "Let b(u) = -u**3 + 30*u**2 - 87*u + 4844. What is b(32)?", "12"),
    ("remainder_test", "Is 33 a factor of 32622711?", "True"),
)


class CatalogueTests(unittest.TestCase):
    def test_every_concept_is_specific_enough_to_teach(self) -> None:
        seen = set()
        for concept in principles.CONCEPTS:
            with self.subTest(concept=concept.id):
                self.assertNotIn(concept.id, seen)
                seen.add(concept.id)
                self.assertGreaterEqual(len(concept.statement), 80)
                self.assertGreaterEqual(len(concept.rationale), 80)
                self.assertIn(concept.method, principles.METHODS)
                self.assertTrue(concept.modules)
                self.assertIn(concept.compares_as,
                              ("number", "number_list", "list", "text", "either", "polynomial"))

    def test_every_method_is_demonstrated(self) -> None:
        used = {concept.method for concept in principles.CONCEPTS}
        demonstrated = {name for name, _, _ in DEMONSTRATIONS}
        self.assertEqual(used - demonstrated, set())

    def test_no_concept_repeats_another(self) -> None:
        statements = [concept.statement for concept in principles.CONCEPTS]
        self.assertEqual(len(statements), len(set(statements)))


class MethodTests(unittest.TestCase):
    def test_each_method_recomputes_its_demonstration(self) -> None:
        for name, question, expected in DEMONSTRATIONS:
            with self.subTest(method=name, question=question):
                outcome = principles.METHODS[name](question)
                self.assertIsNotNone(outcome, f"{name} did not recognise {question!r}")
                produced, steps = outcome
                self.assertTrue(steps, "a method must be able to show its work")
                self.assertTrue(
                    principles._same(expected, produced, "number")
                    or principles._same(expected, produced, "text")
                    or principles._same(expected, produced, "either")
                    or principles._same(expected, produced, "polynomial"),
                    f"{name} produced {produced!r}, expected {expected!r}")

    def test_methods_ignore_questions_of_another_family(self) -> None:
        self.assertIsNone(principles.method_gcd("What is the tens digit of 12?"))
        self.assertIsNone(principles.method_rounding("Divide 4 by 2."))
        self.assertIsNone(principles.method_power_rule("Collect the terms in 2*x"))

    def test_column_addition_carries_and_borrows_digit_by_digit(self) -> None:
        # 9 + 1 carries into a new column; 1000 - 1 borrows across three zeros.
        self.assertEqual(principles.method_add_sub("What is 9 + 1?")[0], "10")
        self.assertEqual(principles.method_add_sub("What is 1000 - 1?")[0], "999")
        self.assertEqual(principles.method_add_sub("What is 0.1 + 0.2?")[0], "0.3")

    def test_carrying_uses_the_base_it_is_given(self) -> None:
        self.assertEqual(principles.method_base_arithmetic("In base 2, what is 1 + 1?")[0], "10")
        self.assertEqual(principles.method_base_arithmetic("In base 10, what is 1 + 1?")[0], "2")

    def test_decimal_places_are_aligned_not_floated(self) -> None:
        # 0.1 + 0.2 in binary floating point is 0.30000000000000004; here it is 0.3.
        self.assertEqual(principles.method_add_sub("What is 0.1 + 0.2?")[0], "0.3")
        self.assertEqual(principles.method_multiply("Calculate 1.1*1.1.")[0], "1.21")

    def test_a_division_by_zero_is_an_error_not_an_answer(self) -> None:
        with self.assertRaises(principles.ConceptError):
            principles.method_divide("Divide 5 by 0.")


class ReplayTests(unittest.TestCase):
    def _row(self, module: str, question: str, answer: str) -> dict:
        return {"module": module, "question": question, "answer": answer}

    def test_replay_counts_what_it_reproduces(self) -> None:
        concept = principles.CONCEPTS[0]  # addition by place value
        rows = [
            self._row("arithmetic__add_or_sub", "What is 99 + 1?", "100"),
            self._row("arithmetic__add_or_sub", "What is 5 + 5?", "10"),
            self._row("arithmetic__mul", "Calculate 3*4.", "12"),  # other family: ignored
        ]
        evidence = principles.replay(concept, rows)
        self.assertEqual(evidence["compared"], 2)
        self.assertEqual(evidence["reproduced"], 2)
        self.assertEqual(evidence["counterexamples"], [])

    def test_a_tampered_answer_becomes_a_counterexample(self) -> None:
        concept = principles.CONCEPTS[0]
        rows = [self._row("arithmetic__add_or_sub", "What is 99 + 1?", "101")]
        evidence = principles.replay(concept, rows)
        self.assertEqual(evidence["reproduced"], 0)
        self.assertEqual(evidence["counterexamples"][0]["recomputed"], "100")

    def test_the_build_refuses_a_concept_that_explains_nothing(self) -> None:
        with self.assertRaises(principles.ConceptError):
            principles.build([])

    def test_the_build_refuses_a_concept_that_contradicts_its_rows(self) -> None:
        rows = [self._row("arithmetic__add_or_sub", "What is 99 + 1?", "101")]
        with self.assertRaises(principles.ConceptError) as caught:
            principles.build(rows, require_all=False)
        self.assertIn("counterexample", str(caught.exception).lower())

    def test_the_build_writes_provenance_for_every_record(self) -> None:
        rows = [self._row("arithmetic__add_or_sub", "What is 99 + 1?", "100")]
        records, summary = principles.build(rows, require_all=False)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["evidence"], {"rows_compared": 1, "rows_reproduced": 1,
                                              "counterexamples": 0})
        self.assertIn("authored here", record["provenance"]["statement_origin"])
        self.assertEqual(record["provenance"]["rows"], "data/external/deepmind.jsonl")
        self.assertEqual(summary["counterexamples"], 0)


class RenderingTests(unittest.TestCase):
    def test_markdown_lists_every_concept_and_the_compression(self) -> None:
        rows = [{"module": "arithmetic__add_or_sub", "question": "What is 99 + 1?",
                 "answer": "100"}]
        records, summary = principles.build(rows, require_all=False)
        manifest = {"concepts": len(records), "rows_explained": summary["rows_explained"],
                    "rows_scanned": 1, "counterexamples": 0, "bytes": 1200,
                    "corpus_bytes": 120, "compression_ratio": 10.0}
        page = principles.render_markdown(records, manifest)
        self.assertIn("arithmetic/addition-by-place-value", page)
        self.assertIn("Worked example", page)
        self.assertIn("compression", page)


class CliTests(unittest.TestCase):
    def test_a_missing_corpus_exits_2(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "nope.jsonl"
            with redirect_stderr(io.StringIO()):
                self.assertEqual(principles.main(["--rows", str(missing)]), 2)

    def test_an_empty_corpus_exits_1_rather_than_writing_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            empty = Path(directory) / "empty.jsonl"
            empty.write_text("")
            with redirect_stderr(io.StringIO()) as errors:
                self.assertEqual(principles.main(["--rows", str(empty),
                                                "--out", str(Path(directory) / "out.jsonl")]), 1)
            self.assertIn("error", errors.getvalue())

    def test_a_check_refuses_a_corpus_that_leaves_concepts_unexercised(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text(json.dumps({"module": "arithmetic__add_or_sub",
                                        "question": "What is 99 + 1?",
                                        "answer": "100"}) + "\n")
            out = Path(directory) / "principles.jsonl"
            with redirect_stderr(io.StringIO()) as errors:
                code = principles.main(["--rows", str(path), "--out", str(out), "--check"])
            self.assertEqual(code, 1)  # a one-row corpus cannot exercise every concept
            self.assertIn("no row of", errors.getvalue())
            self.assertFalse(out.exists())

    def test_a_full_corpus_passes_the_check_and_prints_the_summary(self) -> None:
        # The real corpus is git-ignored, so this runs only when it is on disk.
        corpus = ROOT / "data/external/deepmind.jsonl"
        if not corpus.is_file():
            self.skipTest("data/external/deepmind.jsonl is not present")
        with redirect_stdout(io.StringIO()) as printed:
            self.assertEqual(principles.main(["--check"]), 0)
        summary = json.loads(printed.getvalue())
        self.assertEqual(summary["counterexamples"], 0)
        self.assertEqual(summary["concepts"], len(principles.CONCEPTS))
        self.assertGreater(summary["rows_explained"], 10_000)


if __name__ == "__main__":
    unittest.main()
