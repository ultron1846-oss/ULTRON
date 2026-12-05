"""Tests for the suite-splitting tool CI uses to run tests in parallel."""

import tempfile
import unittest
from pathlib import Path

from tools.shard_tests import (
    TEST_DIRECTORY,
    ShardError,
    discover,
    module_name,
    plan,
    run,
)


class DiscoverTest(unittest.TestCase):
    def test_the_real_suite_is_found(self):
        files = discover()
        self.assertGreater(len(files), 50)
        self.assertTrue(all(path.name.startswith("test_") for path in files))
        self.assertEqual(files, sorted(files))

    def test_a_missing_directory_is_an_error(self):
        with self.assertRaises(ShardError):
            discover(Path("/nonexistent/suite"))

    def test_an_empty_directory_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ShardError):
                discover(Path(directory))


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.files = discover()

    def test_every_file_lands_in_exactly_one_shard(self):
        for shards in (2, 3, 5):
            with self.subTest(shards=shards):
                buckets = plan(self.files, shards)
                self.assertEqual(len(buckets), shards)
                flat = [path for bucket in buckets for path in bucket]
                self.assertEqual(sorted(flat), sorted(self.files))
                self.assertEqual(len(flat), len(set(flat)))

    def test_the_plan_is_deterministic(self):
        self.assertEqual(plan(self.files, 3), plan(self.files, 3))

    def test_shards_are_balanced_by_size(self):
        buckets = plan(self.files, 2)
        loads = [sum(path.stat().st_size for path in bucket) for bucket in buckets]
        imbalance = max(loads) / min(loads)
        # Largest-first placement onto the lightest shard keeps this close to 1.
        self.assertLess(imbalance, 1.15, f"shard imbalance {imbalance:.3f}")

    def test_no_shard_is_empty(self):
        for bucket in plan(self.files, 4):
            self.assertTrue(bucket)

    def test_impossible_splits_are_refused(self):
        with self.assertRaises(ShardError):
            plan(self.files, 0)
        with self.assertRaises(ShardError):
            plan(self.files, len(self.files) + 1)
        with self.assertRaises(ShardError):
            plan([], 2)


class ModuleNameTest(unittest.TestCase):
    def test_names_are_bare_and_match_discover(self):
        self.assertEqual(module_name(TEST_DIRECTORY / "test_lm.py"), "test_lm")
        self.assertEqual(module_name(TEST_DIRECTORY / "sub" / "test_y.py"), "test_y")

    def test_files_outside_the_suite_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ShardError):
                module_name(Path(directory) / "test_x.py")
            with self.assertRaises(ShardError):
                module_name(TEST_DIRECTORY / "notes.txt")


class RunTest(unittest.TestCase):
    def test_an_empty_shard_is_refused(self):
        with self.assertRaises(ShardError):
            run([])

    def test_a_small_real_shard_runs_green(self):
        import io

        files = [TEST_DIRECTORY / "test_retry_fetch.py"]
        self.assertTrue(files[0].exists())
        stream = io.StringIO()
        code = run(files, verbosity=0, stream=stream)
        self.assertEqual(code, 0)
        self.assertIn("OK", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
