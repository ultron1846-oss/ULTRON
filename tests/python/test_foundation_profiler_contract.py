"""Safety and formula contracts for the opt-in foundation profiler."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ultron_core.config import count_parameters, count_total_parameters
from tools.profile_foundation_model import (
    DEFAULT_MAX_PARAMETERS,
    _model_and_counts,
)


class FoundationProfilerContractTests(unittest.TestCase):
    def test_foundation_formula_and_profile_cap_are_consistent_without_allocation(self):
        config, total, trainable = _model_and_counts()
        self.assertEqual(total, count_total_parameters(config))
        self.assertEqual(trainable, count_parameters(config))
        self.assertEqual(total, 63_400_451)
        self.assertEqual(trainable, 61_826_048)
        self.assertLessEqual(total, DEFAULT_MAX_PARAMETERS)
        self.assertGreaterEqual(trainable, 60_000_000)

    def test_full_size_profile_and_worker_modes_require_explicit_opt_in(self):
        commands = [
            ["--output", "profile.json"],
            ["--worker-mode", "case", "--batch-size", "1", "--sequence-length", "8"],
            ["--worker-mode", "checkpoint"],
        ]
        with tempfile.TemporaryDirectory() as directory:
            for extra_args in commands:
                output_path = str(Path(directory) / "profile.json")
                args = [sys.executable, "-m", "tools.profile_foundation_model"]
                args += extra_args
                if "--output" in extra_args:
                    args[args.index("--output") + 1] = output_path
                result = subprocess.run(
                    args,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                with self.subTest(args=extra_args):
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("--allow-full-size", result.stderr)
                    self.assertFalse(result.stdout.strip())


if __name__ == "__main__":
    unittest.main()
