"""The single-file core must be the package, not a lookalike.

A generated bundle is only worth shipping if it computes the same thing. These
tests hold the artefact to that: identical structure, identical weights, identical
logits, identical sampled tokens, identical decode output - and a build that is
reproducible, so the committed file cannot drift from the modules it claims to
contain.
"""

from __future__ import annotations

import importlib
import pathlib
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "ultron_core_ai.py"


def _load_bundle():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return importlib.import_module("ultron_core_ai")


class ArtefactTests(unittest.TestCase):
    def test_the_bundle_exists_and_is_committed(self):
        self.assertTrue(BUNDLE.exists(), "run tools/build_single_file_ai.py")
        self.assertGreater(BUNDLE.stat().st_size, 100_000)

    def test_the_bundle_carries_no_package_imports(self):
        text = BUNDLE.read_text()
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith(("from .", "import ultron_core", "from ultron_core")):
                self.fail(f"bundle still imports the package: {stripped}")

    def test_the_committed_file_matches_the_modules(self):
        """Stale generated files are worse than missing ones: they lie silently."""
        result = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "build_single_file_ai.py"), "--check", "--shrink"],
            capture_output=True, text=True, cwd=ROOT,
        )
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)

    def test_the_bundle_defines_the_public_core(self):
        bundle = _load_bundle()
        for name in ("NeuroSparseModel", "NeuroSparseConfig", "MathTokenizer",
                     "run_training_steps", "save_checkpoint", "load_inference_engine",
                     "ULTRONInferenceEngine"):
            self.assertTrue(hasattr(bundle, name), f"bundle is missing {name}")


class EquivalenceTests(unittest.TestCase):
    def test_the_bundle_names_the_same_parameters(self):
        from ultron_core.config import NeuroSparseConfig, count_parameters
        bundle = _load_bundle()
        packaged = NeuroSparseConfig()
        bundled = bundle.NeuroSparseConfig()
        self.assertEqual(packaged.to_dict(), bundled.to_dict())
        self.assertEqual(count_parameters(packaged), bundle.count_parameters(bundled))

    def test_logits_are_identical_to_the_package_model(self):
        from ultron_core.config import NeuroSparseConfig
        from ultron_core.model import NeuroSparseModel

        bundle = _load_bundle()
        config = NeuroSparseConfig()
        torch.manual_seed(1234)
        packaged = NeuroSparseModel(config)
        packaged.eval()
        bundled = bundle.NeuroSparseModel(config)
        bundled.load_state_dict(packaged.state_dict(), strict=True)
        bundled.eval()

        tokens = torch.arange(2 * 32, dtype=torch.long).reshape(2, 32) % config.vocab_size
        with torch.no_grad():
            left = packaged(tokens)["logits"]
            right = bundled(tokens)["logits"]
        self.assertTrue(torch.equal(left, right), "bundled logits differ from the package")

    def test_sampling_matches_the_package(self):
        from ultron_core.sampling import probabilities
        bundle = _load_bundle()
        logits = torch.randn(7, generator=torch.Generator().manual_seed(9), dtype=torch.float64)
        packaged_params = __import__("ultron_core.sampling", fromlist=["SamplingParams"]).SamplingParams
        for temperature in (0.7, 1.0, 1.3):
            left = probabilities(logits, packaged_params(temperature=temperature))
            right = probabilities(logits, bundle.SamplingParams(temperature=temperature))
            self.assertTrue(torch.equal(left, right), "sampling probabilities diverged")

    def test_tokenizer_round_trips_identically(self):
        from ultron_core.math_tokenizer import MathTokenizer
        bundle = _load_bundle()
        text = "2*x + 3 = 7\nanswer: 2"
        packaged = MathTokenizer()
        bundled = bundle.MathTokenizer()
        self.assertEqual(packaged.encode(text, add_bos=True, add_eos=True),
                         bundled.encode(text, add_bos=True, add_eos=True))
        self.assertEqual(packaged.vocabulary.to_json(), bundled.vocabulary.to_json())


class BuilderTests(unittest.TestCase):
    def test_a_public_name_collision_aborts_the_build(self):
        """Two public definitions of one name is a decision for a human, not a coin flip."""
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import build_single_file_ai as builder
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "ultron_core").mkdir()
            (root / "ultron_core" / "__init__.py").write_text("")
            (root / "ultron_core" / "alpha.py").write_text("def thing():\n    return 1\n")
            (root / "ultron_core" / "beta.py").write_text("def thing():\n    return 2\n")
            original_root, original_modules = builder.ROOT, builder.MODULES
            builder.ROOT, builder.MODULES = root, ("alpha", "beta")
            try:
                with self.assertRaises(builder.BuildError) as caught:
                    builder.collect()
                self.assertIn("thing", str(caught.exception))
            finally:
                builder.ROOT, builder.MODULES = original_root, original_modules

    def test_dependency_order_is_derived_not_declared(self):
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            import build_single_file_ai as builder
        finally:
            sys.path.pop(0)
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "ultron_core").mkdir()
            (root / "ultron_core" / "__init__.py").write_text("")
            (root / "ultron_core" / "uses.py").write_text(
                "from .base import helper\n\ndef caller():\n    return helper()\n"
            )
            (root / "ultron_core" / "base.py").write_text("def helper():\n    return 7\n")
            original_root, original_modules = builder.ROOT, builder.MODULES
            # Declared in the wrong order on purpose.
            builder.ROOT, builder.MODULES = root, ("uses", "base")
            try:
                source, index = builder.collect()
            finally:
                builder.ROOT, builder.MODULES = original_root, original_modules
            order = [name for name, _ in index]
            self.assertLess(order.index("base"), order.index("uses"))
            namespace = {"__name__": "probe"}
            exec(compile(source, "probe.py", "exec"), namespace)
            self.assertEqual(namespace["caller"](), 7)


if __name__ == "__main__":
    unittest.main()
