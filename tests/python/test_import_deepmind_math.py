"""Tests for the DeepMind maths importer, offline.

No network and no upstream checkout here: the tests cover the parts that decide
whether a written file can be trusted later — atomic writing, the manifest, and
the offline audit that re-derives every answer and refuses to believe the file's
own claims.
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

from tools import import_deepmind_math as importer  # noqa: E402

SAMPLE_ROWS = [
    {"id": None, "source": "deepmind_mathematics", "module": "arithmetic__add_or_sub",
     "question": "What is -7048 + 4?", "steps": [], "answer": "-7044",
     "checker": "expression_evaluation", "has_steps": False,
     "validation": "independently_recomputed", "license": "Apache-2.0",
     "attribution": importer.ATTRIBUTION, "provenance": "repo@sha:arithmetic__add_or_sub"},
    {"id": None, "source": "deepmind_mathematics", "module": "algebra__linear_1d",
     "question": "Solve 3578*j - 176670 = -348*j for j.", "steps": [], "answer": "45",
     "checker": "linear_equation", "has_steps": False,
     "validation": "independently_recomputed", "license": "Apache-2.0",
     "attribution": importer.ATTRIBUTION, "provenance": "repo@sha:algebra__linear_1d"},
    {"id": None, "source": "deepmind_mathematics", "module": "numbers__gcd",
     "question": "Calculate the highest common factor of 8016 and 15469544.", "steps": [],
     "answer": "1336", "checker": "greatest_common_divisor", "has_steps": False,
     "validation": "independently_recomputed", "license": "Apache-2.0",
     "attribution": importer.ATTRIBUTION, "provenance": "repo@sha:numbers__gcd"},
]


def _rows() -> list:
    rows = []
    for row in SAMPLE_ROWS:
        record = dict(row)
        record["id"] = importer._record_id(record["question"], record["module"])
        rows.append(record)
    return rows


def _result(rows=None) -> dict:
    rows = rows if rows is not None else _rows()
    return {"records": rows, "rejected": {}, "module_errors": {},
            "module_counts": {}, "checker_counts": {}, "kept": len(rows)}


class WriteAndAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "deepmind.jsonl"

    def test_write_then_audit_verifies_every_row(self) -> None:
        manifest = importer.write_dataset(self.path, _result(), {"commit": "d" * 40})
        self.assertEqual(manifest["rows"], 3)
        self.assertEqual(manifest["validation"], "independently_recomputed")
        report = importer.audit(self.path)
        self.assertEqual(report["failure_count"], 0)
        self.assertEqual(report["verified"], 3)
        self.assertEqual(report["checker_counts"]["linear_equation"], 1)

    def test_a_tampered_answer_is_caught_by_the_audit(self) -> None:
        importer.write_dataset(self.path, _result(), {"commit": "d" * 40})
        lines = self.path.read_text().splitlines()
        row = json.loads(lines[0])
        row["answer"] = "-7045"
        lines[0] = json.dumps(row)
        self.path.write_text("\n".join(lines) + "\n")
        report = importer.audit(self.path)
        self.assertEqual(report["failure_count"], 1)

    def test_a_relabelled_validation_is_caught(self) -> None:
        importer.write_dataset(self.path, _result(), {"commit": "d" * 40})
        lines = self.path.read_text().splitlines()
        row = json.loads(lines[0])
        row["validation"] = "trust_me"
        lines[0] = json.dumps(row)
        self.path.write_text("\n".join(lines) + "\n")
        self.assertEqual(importer.audit(self.path)["failure_count"], 1)

    def test_an_edited_question_breaks_the_id(self) -> None:
        importer.write_dataset(self.path, _result(), {"commit": "d" * 40})
        lines = self.path.read_text().splitlines()
        row = json.loads(lines[0])
        row["question"] = row["question"] + " "
        row["question"] = row["question"].replace("-7048", "-7049")
        lines[0] = json.dumps(row)
        self.path.write_text("\n".join(lines) + "\n")
        self.assertEqual(importer.audit(self.path)["failure_count"], 1)

    def test_an_empty_dataset_is_refused(self) -> None:
        with self.assertRaises(importer.ImportRefused):
            importer.write_dataset(self.path, _result([]), {})

    def test_auditing_a_missing_file_is_an_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            importer.audit(Path(self.directory.name) / "absent.jsonl")

    def test_cli_audit_exit_codes(self) -> None:
        importer.write_dataset(self.path, _result(), {"commit": "d" * 40})
        self.assertEqual(importer.main(["--audit", str(self.path)]), 0)
        self.path.write_text(self.path.read_text().replace('"answer": "45"', '"answer": "46"'))
        self.assertEqual(importer.main(["--audit", str(self.path)]), 1)
        self.assertEqual(importer.main(["--audit", str(self.path) + ".missing"]), 2)


class SourcePreparationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "checkout"
        (self.root / importer.DATASET_PACKAGE).mkdir(parents=True)
        self.patch_target = self.root / importer.NUMPY2_PATCH_TARGET
        self.patch_target.parent.mkdir(parents=True, exist_ok=True)
        self.patch_target.write_text(
            "coeffs.itemset(index, value)\n"
            "expanded_coefficients.itemset(power, coeffs)\n")

    def _write_license(self, text: str = "Apache License\nVersion 2.0\n") -> None:
        (self.root / "LICENSE").write_text(text)

    def test_a_missing_licence_refuses_the_import(self) -> None:
        with self.assertRaises(importer.ImportRefused) as caught:
            importer.prepare_source(from_dir=str(self.root), patch=False)
        self.assertIn("LICENSE", str(caught.exception))

    def test_a_non_apache_licence_refuses_the_import(self) -> None:
        self._write_license("All rights reserved. Academic use only.\n")
        with self.assertRaises(importer.ImportRefused):
            importer.prepare_source(from_dir=str(self.root), patch=False)

    def test_the_numpy2_patch_is_applied_and_its_digest_recorded(self) -> None:
        self._write_license()
        source = importer.prepare_source(from_dir=str(self.root), patch=True)
        self.assertEqual(len(source["patch_sha256"]), 64)
        self.assertEqual(len(source["patch_file_sha256"]), 64)
        self.assertEqual(source["patched_files"][:1], [importer.NUMPY2_PATCH_TARGET])
        patched = self.patch_target.read_text()
        self.assertNotIn("itemset", patched)
        self.assertIn("coeffs[index] = value", patched)

    def test_a_second_run_on_a_patched_checkout_still_records_the_patch(self) -> None:
        # A cached checkout is already patched; a re-import must not silently drop
        # the provenance of the bytes it reads.
        self._write_license()
        first = importer.prepare_source(from_dir=str(self.root), patch=True)
        second = importer.prepare_source(from_dir=str(self.root), patch=True)
        self.assertEqual(first["patch_sha256"], second["patch_sha256"])
        self.assertEqual(first["patch_file_sha256"], second["patch_file_sha256"])
        self.assertEqual(len(second["patch_sha256"]), 64)

    def test_a_checkout_the_patch_cannot_apply_to_is_refused(self) -> None:
        self._write_license()
        self.patch_target.write_text("coeffs.itemset = None\n")
        with self.assertRaises(importer.ImportRefused) as caught:
            importer.prepare_source(from_dir=str(self.root), patch=True)
        self.assertIn("neither applies nor is already applied", str(caught.exception))

    def test_a_missing_patch_target_is_refused(self) -> None:
        self._write_license()
        self.patch_target.unlink()
        with self.assertRaises(importer.ImportRefused):
            importer.prepare_source(from_dir=str(self.root), patch=True)

    def test_without_the_patch_the_checkout_is_untouched(self) -> None:
        self._write_license()
        source = importer.prepare_source(from_dir=str(self.root), patch=False)
        self.assertEqual(source["patch_sha256"], "")
        self.assertIn("itemset", self.patch_target.read_text())

    def test_a_directory_without_the_package_is_refused(self) -> None:
        empty = Path(self.directory.name) / "empty"
        empty.mkdir()
        with self.assertRaises(importer.ImportRefused):
            importer.prepare_source(from_dir=str(empty), patch=False)

    def test_a_tarball_cannot_escape_the_cache_directory(self) -> None:
        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w:gz") as archive:
            info = tarfile.TarInfo("evil/../../../etc/passwd")
            info.size = 4
            archive.addfile(info, io.BytesIO(b"pwnd"))
        payload.seek(0)
        with self.assertRaises(importer.ImportRefused):
            importer._safe_extract(payload.read(), Path(self.directory.name) / "cache")


class RecordBuildingTests(unittest.TestCase):
    def test_a_module_absent_upstream_is_reported_not_invented(self) -> None:
        result = importer.build_records({}, modules=("arithmetic__mul",), per_module=2)
        self.assertEqual(result["kept"], 0)
        self.assertIn("arithmetic__mul", result["module_errors"])

    def test_the_default_module_set_is_one_the_checkers_cover(self) -> None:
        # Every default module must have produced a verified row at import time;
        # this pins the list to modules the answer_checking layer understands.
        self.assertTrue(importer.DEFAULT_MODULES)
        for name in importer.DEFAULT_MODULES:
            with self.subTest(module=name):
                self.assertTrue(name.startswith((
                    "arithmetic__", "algebra__linear_", "algebra__sequence_",
                    "calculus__differentiate", "comparison__", "measurement__",
                    "numbers__", "polynomials__", "probability__swr_")))
        self.assertGreaterEqual(len(importer.DEFAULT_MODULES), 33)


if __name__ == "__main__":
    unittest.main()
