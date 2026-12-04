"""Tests for the open-source maths importer.

The importer widens the training data beyond what this repository generates, so
the tests are about *refusal*: a row with wrong arithmetic, a row that only
asserts an answer, a duplicate, and an unpinned source must all be kept out.
No test touches the network.
"""

import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import import_open_math_dataset as importer  # noqa: E402

GOOD_ROW = {
    "question": "Natalia sold clips to 48 friends in April, and half as many in May. How many altogether?",
    "answer": (
        "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
        "Natalia sold 48+24 = <<48+24=72>>72 clips altogether.\n"
        "#### 72"
    ),
}


def row(**overrides) -> dict:
    return {**GOOD_ROW, **overrides}


class ExactArithmeticTests(unittest.TestCase):
    def test_simple_arithmetic_is_exact(self) -> None:
        self.assertEqual(importer.exact_value("48+24"), 72)
        self.assertEqual(importer.exact_value("48/2"), 24)
        self.assertEqual(importer.exact_value("(3+4)*2"), 14)
        self.assertEqual(importer.exact_value("2.5+0.5"), 3)

    def test_unicode_operators_are_understood(self) -> None:
        self.assertEqual(importer.exact_value("6×7"), 42)
        self.assertEqual(importer.exact_value("10÷4"), importer.Fraction(5, 2))
        self.assertEqual(importer.exact_value("5−2"), 3)

    def test_rejects_code_and_names(self) -> None:
        for expression in ("__import__('os')", "2**8", "x+1", "len('ab')", "2 if 1 else 3"):
            self.assertIsNone(importer.exact_value(expression), expression)

    def test_division_by_zero_is_handled(self) -> None:
        self.assertIsNone(importer.exact_value("1/0"))

    def test_deeply_nested_expression_is_bounded(self) -> None:
        # Parentheses are not AST nodes, so nesting must come from operators.
        deep = "1+" * 40 + "1"
        self.assertIsNone(importer.exact_value(deep))

    def test_simple_parentheses_still_work(self) -> None:
        self.assertEqual(importer.exact_value("((48+24))"), 72)

    def test_non_string_and_oversize_inputs(self) -> None:
        self.assertIsNone(importer.exact_value(None))
        self.assertIsNone(importer.exact_value("1+" * 100 + "1"))


class Gsm8kVerificationTests(unittest.TestCase):
    def test_verified_row_produces_a_record(self) -> None:
        record, reason = importer.verify_gsm8k_row(GOOD_ROW)
        self.assertEqual(reason, "")
        self.assertEqual(record["answer"], "72")
        self.assertEqual(record["annotations"], 2)
        self.assertTrue(any("<<48/2=24>>" in step for step in record["steps"]))

    def test_wrong_annotation_arithmetic_is_refused(self) -> None:
        bad = row(answer="48/2 = <<48/2=25>>25\n#### 25")
        record, reason = importer.verify_gsm8k_row(bad)
        self.assertIsNone(record)
        self.assertEqual(reason, "annotation arithmetic is wrong")

    def test_final_answer_must_match_the_last_annotation(self) -> None:
        bad = row(answer="48/2 = <<48/2=24>>24\n#### 99")
        record, reason = importer.verify_gsm8k_row(bad)
        self.assertIsNone(record)
        self.assertEqual(reason, "final answer disagrees with the last annotation")

    def test_row_without_annotations_is_refused(self) -> None:
        record, reason = importer.verify_gsm8k_row(row(answer="The answer is 72.\n#### 72"))
        self.assertIsNone(record)
        self.assertEqual(reason, "no checkable annotations")

    def test_row_without_final_marker_is_refused(self) -> None:
        record, reason = importer.verify_gsm8k_row(row(answer="48/2 = <<48/2=24>>24"))
        self.assertIsNone(record)
        self.assertEqual(reason, "no final answer marker")

    def test_unparseable_annotation_is_refused(self) -> None:
        bad = row(answer="x = <<f(2)=3>>3\n#### 3")
        record, reason = importer.verify_gsm8k_row(bad)
        self.assertIsNone(record)
        self.assertEqual(reason, "unparseable annotation expression")

    def test_oversized_question_is_refused(self) -> None:
        record, reason = importer.verify_gsm8k_row(row(question="q" * (importer.MAX_QUESTION_CHARS + 1)))
        self.assertIsNone(record)
        self.assertEqual(reason, "question length")

    def test_non_object_is_refused(self) -> None:
        self.assertEqual(importer.verify_gsm8k_row(["not", "a", "row"])[1], "not an object")


class BuildRecordsTests(unittest.TestCase):
    def test_duplicates_are_dropped_and_counted(self) -> None:
        result = importer.build_records([GOOD_ROW, GOOD_ROW], source="gsm8k", commit="0" * 40)
        self.assertEqual(result["kept"], 1)
        self.assertEqual(result["rejected"]["duplicate question"], 1)

    def test_limit_stops_at_the_requested_count(self) -> None:
        rows = [
            row(question=f"Question number {index} asks something arithmetic?",
                answer="1+1 = <<1+1=2>>2\n#### 2")
            for index in range(10)
        ]
        result = importer.build_records(rows, source="gsm8k", commit="0" * 40, limit=3)
        self.assertEqual(result["kept"], 3)

    def test_records_carry_provenance_and_licence(self) -> None:
        result = importer.build_records([GOOD_ROW], source="gsm8k", commit="a" * 40)
        record = result["records"][0]
        self.assertEqual(record["license"], "MIT")
        self.assertEqual(record["source"], "gsm8k")
        self.assertTrue(record["provenance"].startswith("openai/grade-school-math@"))
        self.assertEqual(record["validation"], "arithmetic_annotations_verified")
        self.assertEqual(len(record["id"]), 64)

    def test_ids_are_stable_for_the_same_question(self) -> None:
        first = importer.build_records([GOOD_ROW], source="gsm8k", commit="a" * 40)
        second = importer.build_records([GOOD_ROW], source="gsm8k", commit="b" * 40)
        self.assertEqual(first["records"][0]["id"], second["records"][0]["id"])


class FetchTests(unittest.TestCase):
    """The fetch path is exercised against a synthetic archive, not the network."""

    def _archive(self, member: str, payload: bytes) -> bytes:
        buffer = io.BytesIO()
        info = tarfile.TarInfo(name="repo-sha/" + member)
        info.size = len(payload)
        with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
            archive.addfile(info, io.BytesIO(payload))
        return buffer.getvalue()

    def test_member_is_extracted_from_the_archive(self) -> None:
        member = "grade_school_math/data/train.jsonl"
        blob = self._archive(member, b'{"question": "q", "answer": "a"}\n')

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def opener(url, timeout=60):
            self.assertIn("codeload.github.com", url)
            self.assertIn("a" * 40, url)
            return Response(blob)

        payload = importer.fetch_member("openai/grade-school-math", "a" * 40, member, opener=opener)
        self.assertIn(b"question", payload)

    def test_missing_member_raises(self) -> None:
        blob = self._archive("other/file.txt", b"x")
        payload_opener = lambda url, timeout=60: io.BytesIO(blob)  # noqa: E731
        with self.assertRaises(importer.ImportError_):
            importer.fetch_member("o/r", "a" * 40, "wanted.jsonl", opener=payload_opener)

    def test_full_sha_is_accepted_without_a_network_call(self) -> None:
        def opener(url, timeout=60):  # pragma: no cover - must not be called
            raise AssertionError("resolved a SHA unnecessarily")

        self.assertEqual(importer.resolve_commit("o/r", "b" * 40, opener=opener), "b" * 40)


class WriteDatasetTests(unittest.TestCase):
    def test_rows_and_manifest_are_written_together(self) -> None:
        result = importer.build_records([GOOD_ROW], source="gsm8k", commit="c" * 40)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gsm8k.jsonl"
            manifest = importer.write_dataset(path, result, {"source": "gsm8k", "commit": "c" * 40})

            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(manifest["rows"], 1)
            self.assertEqual(manifest["dataset_sha256"], importer.sha256_of(path.read_bytes()))
            on_disk = json.loads(path.with_suffix(".jsonl.manifest.json").read_text())
            self.assertEqual(on_disk["validation"], "arithmetic_annotations_verified")
            self.assertEqual(on_disk["importer"], "tools/import_open_math_dataset.py")
            self.assertEqual(on_disk["commit"], "c" * 40)

    def test_cli_dry_run_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "in.jsonl"
            source.write_text(json.dumps(GOOD_ROW) + "\n", encoding="utf-8")
            out = Path(directory) / "out.jsonl"
            code = importer.main(["--from-file", str(source), "--out", str(out), "--dry-run"])
            self.assertEqual(code, 0)
            self.assertFalse(out.exists())

    def test_cli_missing_file_returns_2(self) -> None:
        self.assertEqual(importer.main(["--from-file", "/nonexistent/x.jsonl"]), 2)

    def test_cli_writes_when_not_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "in.jsonl"
            source.write_text(json.dumps(GOOD_ROW) + "\n", encoding="utf-8")
            out = Path(directory) / "out.jsonl"
            code = importer.main(["--from-file", str(source), "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertTrue(out.exists())


SVAMP_ROW = {
    "ID": "chal-1",
    "Body": "Each pack of dvds costs 76 dollars. If there is a discount of 25 dollars on each pack.",
    "Question": "How much do you have to pay to buy each pack?",
    "Equation": "( 76.0 - 25.0 )",
    "Answer": 51.0,
    "Type": "Subtraction",
}


class EquationVerificationTests(unittest.TestCase):
    """SVAMP-style rows are kept only when their own equation recomputes."""

    def test_row_with_a_consistent_equation_is_kept(self) -> None:
        record, reason = importer.verify_equation_row(SVAMP_ROW)
        self.assertEqual(reason, "")
        self.assertEqual(record["answer"], "51.0")
        self.assertEqual(record["steps"], [])
        self.assertEqual(record["equation"], "( 76.0 - 25.0 )")

    def test_equation_disagreeing_with_the_answer_is_refused(self) -> None:
        bad = dict(SVAMP_ROW, Answer=52.0)
        record, reason = importer.verify_equation_row(bad)
        self.assertIsNone(record)
        self.assertEqual(reason, "equation does not equal the stated answer")

    def test_unparseable_equation_is_refused(self) -> None:
        bad = dict(SVAMP_ROW, Equation="x + 1")
        self.assertEqual(importer.verify_equation_row(bad)[1], "unparseable equation")

    def test_unparseable_answer_is_refused(self) -> None:
        bad = dict(SVAMP_ROW, Answer="fifty-one")
        self.assertEqual(importer.verify_equation_row(bad)[1], "unparseable answer")

    def test_missing_fields_are_refused(self) -> None:
        bad = {"Body": "x", "Question": "y"}
        self.assertEqual(importer.verify_equation_row(bad)[1], "missing body/question/equation")

    def test_non_object_is_refused(self) -> None:
        self.assertEqual(importer.verify_equation_row("nope")[1], "not an object")

    def test_records_mark_that_no_steps_were_available(self) -> None:
        result = importer.build_records([SVAMP_ROW], source="svamp", commit="d" * 40)
        record = result["records"][0]
        self.assertFalse(record["has_steps"])
        self.assertEqual(record["license"], "MIT")
        self.assertIn("SVAMP", record["provenance"])
        self.assertEqual(record["source"], "svamp")


class SourceConfigTests(unittest.TestCase):
    def test_every_source_declares_licence_ref_and_member(self) -> None:
        for name, config in importer.SOURCES.items():
            self.assertIn("license", config, name)
            self.assertIn("attribution", config, name)
            self.assertIn("ref", config, name)
            self.assertIn("member", config, name)
            self.assertIn(config["format"], importer.VERIFIERS, name)

    def test_permitted_licences_only(self) -> None:
        for name, config in importer.SOURCES.items():
            self.assertIn(config["license"], ("MIT", "Apache-2.0", "BSD-3-Clause", "CC0-1.0"), name)


class LoadRowsTests(unittest.TestCase):
    def test_json_array_is_accepted(self) -> None:
        rows = importer.load_rows(b'[{"a": 1}, {"a": 2}]', "svamp")
        self.assertEqual(len(rows), 2)

    def test_jsonl_is_accepted(self) -> None:
        rows = importer.load_rows(b'{"a": 1}\n{"a": 2}\n', "gsm8k")
        self.assertEqual(len(rows), 2)

    def test_blank_input_is_empty(self) -> None:
        self.assertEqual(importer.load_rows(b"   \n", "gsm8k"), [])

    def test_single_object_is_read_as_one_jsonl_row(self) -> None:
        # A bare object is valid JSONL; only a JSON *array* takes the array path.
        self.assertEqual(importer.load_rows(b'{"a": 1}', "gsm8k"), [{"a": 1}])


if __name__ == "__main__":
    unittest.main()
