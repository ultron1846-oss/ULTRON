"""Package import-boundary regressions.

``ultron_core`` must remain importable without PyTorch so that non-model
tooling (evaluation infrastructure, curriculum data, exact rational
helpers) runs in torch-less environments, while torch-backed public names
still fail loudly instead of being faked. Each check runs in a fresh
interpreter with ``torch`` deliberately blocked.
"""
import subprocess
import sys
import textwrap
import unittest


def _run_without_torch(body: str) -> subprocess.CompletedProcess:
    script = (
        "import sys\n"
        "sys.modules['torch'] = None  # block torch for this interpreter\n"
        + textwrap.dedent(body)
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )


class PackageBoundaryTests(unittest.TestCase):
    def assertSucceeds(self, body: str) -> None:
        result = _run_without_torch(body)
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_package_and_pure_submodules_import_without_torch(self):
        self.assertSucceeds(
            """
            import ultron_core
            import ultron_core.evaluation
            import ultron_core.exact_rational
            import ultron_core.curriculum_prerequisites
            import ultron_core.math_solver_tool
            from ultron_core import NeuroSparseConfig, parse_math, run_math_solver
            assert NeuroSparseConfig is not None
            assert parse_math("1 + 1") is not None
            result = run_math_solver({"operation": "solve", "expression": "2x + 3 = 7"})
            assert result["status"] == "solved"
            """
        )

    def test_torch_backed_names_raise_import_error_not_fake_values(self):
        self.assertSucceeds(
            """
            import ultron_core
            for name in ("NeuroSparseModel", "load_inference_engine"):
                try:
                    getattr(ultron_core, name)
                except ImportError:
                    pass
                else:
                    raise AssertionError(f"{name} resolved without torch")
            try:
                from ultron_core import NeuroSparseModel
            except ImportError:
                pass
            else:
                raise AssertionError("NeuroSparseModel import without torch succeeded")
            """
        )

    def test_all_exports_resolve_to_real_objects_when_torch_present(self):
        # This interpreter has torch installed: every public name must resolve.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import ultron_core; "
                "[getattr(ultron_core, name) for name in ultron_core.__all__]; "
                "print('resolved', len(ultron_core.__all__))",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("resolved", result.stdout)


if __name__ == "__main__":
    unittest.main()
