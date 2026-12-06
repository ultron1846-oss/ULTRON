"""The index that lets an agent skip work: which tests a change touches, and what the repo
looks like in a thousand tokens.

Both answers are claims about the repository, and a wrong one is worse than a slow one: a
selector that misses a test turns a red gate green, and a map that ranks the wrong module
sends the agent to the wrong file. So the cases tested here are the ones that decide whether
the answers can be trusted - transitivity, the fallbacks, and the budget.
"""

from __future__ import annotations

import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ultron_core.agent_index import (  # noqa: E402
    AgentIndexError,
    Selection,
    affected_tests,
    build_index,
    imported_modules,
    module_name,
    repo_map,
)


def write(root: Path, relative: str, text: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


class Fixture(unittest.TestCase):
    """A three-layer tree: a base module, a middle module, a test, and a stray test."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        write(self.root, "pkg/__init__.py", "")
        write(self.root, "pkg/base.py", '''
            def helper():
                return 1
        ''')
        write(self.root, "pkg/middle.py", '''
            from pkg.base import helper


            def wrapper():
                return helper()
        ''')
        write(self.root, "pkg/unrelated.py", '''
            def other():
                return 2
        ''')
        write(self.root, "pkg/mixed_privates.py", '''
            def _internal_detail():
                return 3


            def public_surface():
                return _internal_detail()
        ''')
        write(self.root, "tests/python/test_middle.py", '''
            from pkg.middle import wrapper
        ''')
        write(self.root, "tests/python/test_unrelated.py", '''
            from pkg.unrelated import other
        ''')
        write(self.root, "tests/python/test_every_module.py", '''
            import pkgutil

            import pkg


            def every_module():
                return list(pkgutil.iter_modules(pkg.__path__))
        ''')
        self.index = build_index(self.root, packages=("pkg", "tests"))

    def tearDown(self) -> None:
        self._directory.cleanup()


class ModuleNameTests(unittest.TestCase):
    def test_a_module_path_becomes_a_dotted_name(self):
        self.assertEqual(module_name("pkg/base.py"), "pkg.base")

    def test_a_package_init_is_the_package_itself(self):
        self.assertEqual(module_name("pkg/__init__.py"), "pkg")

    def test_a_non_python_path_is_not_a_module(self):
        self.assertIsNone(module_name("docs/README.md"))


class ImportTests(unittest.TestCase):
    def test_a_plain_import_is_recorded(self):
        self.assertIn("pkg.base", imported_modules("import pkg.base"))

    def test_a_from_import_records_the_module_and_the_candidate_submodule(self):
        # helper may be a symbol or a module; the index filters. Guessing drops edges.
        self.assertEqual(imported_modules("from pkg.base import helper"),
                         {"pkg.base", "pkg.base.helper"})

    def test_a_from_import_of_a_module_records_both(self):
        self.assertEqual(imported_modules("from pkg import base"), {"pkg.base", "pkg"})

    def test_a_relative_import_resolves_against_the_package(self):
        self.assertEqual(imported_modules("from . import base", package="pkg"),
                         {"pkg", "pkg.base"})
        self.assertEqual(imported_modules("from .base import helper", package="pkg"),
                         {"pkg.base", "pkg.base.helper"})

    def test_third_party_imports_are_ignored_once_filtered(self):
        # The filter happens in build_index; the parser records the name.
        self.assertIn("torch", imported_modules("import torch"))


class IndexTests(Fixture):
    def test_the_index_records_imports_between_modules(self):
        self.assertIn("pkg.base", self.index["pkg.middle"].imports)

    def test_the_index_records_symbols_for_the_map(self):
        names = [symbol.name for symbol in self.index["pkg.middle"].symbols]
        self.assertIn("wrapper", names)


class SelectionTests(Fixture):
    def test_a_change_selects_the_test_that_imports_it(self):
        selection = affected_tests(self.index, ["pkg/unrelated.py"])
        self.assertIn("tests.python.test_unrelated", selection.tests)
        # A suite that scans the package for every module is always affected.
        self.assertIn("tests.python.test_every_module", selection.tests)

    def test_a_change_is_followed_through_an_intermediate_module(self):
        # test_middle imports pkg.middle, which imports pkg.base: a base change must select it.
        selection = affected_tests(self.index, ["pkg/base.py"])
        self.assertIn("tests.python.test_middle", selection.tests)

    def test_a_test_file_change_selects_itself(self):
        selection = affected_tests(self.index, ["tests/python/test_unrelated.py"])
        self.assertIn("tests.python.test_unrelated", selection.tests)

    def test_a_change_nothing_imports_selects_only_the_repo_scanning_tests(self):
        selection = affected_tests(self.index, ["pkg/__init__.py"])
        self.assertEqual(selection.tests, ["tests.python.test_every_module"])
        self.assertFalse(selection.full_suite)
        self.assertTrue(selection.explanation)

    def test_a_non_python_change_falls_back_to_everything(self):
        selection = affected_tests(self.index, ["docs/README.md"])
        self.assertTrue(selection.full_suite)
        self.assertIn("README", selection.explanation)

    def test_an_unindexed_python_file_falls_back_to_everything(self):
        # A brand-new module has no edges yet, and guessing "nothing imports it" would be
        # exactly the wrong answer for the file the agent just wrote.
        selection = affected_tests(self.index, ["pkg/new_module.py"])
        self.assertTrue(selection.full_suite)

    def test_an_empty_change_set_is_refused_rather_than_run(self):
        with self.assertRaises(AgentIndexError):
            affected_tests(self.index, [])

    def test_selection_is_sorted_and_deduplicated(self):
        selection = affected_tests(self.index, ["pkg/middle.py", "pkg/base.py"])
        self.assertEqual(selection.tests, sorted(set(selection.tests)))


class RepositoryScanningTests(Fixture):
    def test_a_test_that_enumerates_modules_is_marked_global(self):
        # The bug this rule exists for: a new module breaks test_module_exports, and the
        # import graph cannot see it because the test discovers modules at runtime.
        self.assertTrue(self.index["tests.python.test_every_module"].global_test)

    def test_an_ordinary_test_is_not_marked_global(self):
        self.assertFalse(self.index["tests.python.test_unrelated"].global_test)


class RepoMapTests(Fixture):
    def test_the_map_names_the_most_referenced_module_first(self):
        text = repo_map(self.index, budget_tokens=200)
        self.assertLess(text.index("pkg.base"), text.index("pkg.unrelated"))

    def test_the_map_shows_signatures_not_bodies(self):
        self.assertIn("def wrapper()", repo_map(self.index, budget_tokens=200))
        self.assertNotIn("return helper()", repo_map(self.index, budget_tokens=200))

    def test_a_tighter_budget_produces_a_shorter_map(self):
        tight = repo_map(self.index, budget_tokens=20)
        loose = repo_map(self.index, budget_tokens=400)
        self.assertLess(len(tight), len(loose))

    def test_focus_terms_promote_the_matching_module(self):
        text = repo_map(self.index, budget_tokens=200, focus=["unrelated"])
        self.assertLess(text.index("pkg.unrelated"), text.index("pkg.middle"))

    def test_private_definitions_stay_out_of_the_map(self):
        text = repo_map(self.index, budget_tokens=400)
        self.assertIn("def public_surface()", text)
        self.assertNotIn("_internal_detail", text)

    def test_a_zero_budget_is_refused(self):
        with self.assertRaises(AgentIndexError):
            repo_map(self.index, budget_tokens=0)


class SelectionShapeTests(unittest.TestCase):
    def test_a_selection_reports_why_it_is_running_what_it_runs(self):
        selection = Selection(tests=["a"], full_suite=False, explanation="because")
        self.assertEqual(selection.tests, ["a"])
        self.assertIn("because", selection.explanation)


if __name__ == "__main__":
    unittest.main()
