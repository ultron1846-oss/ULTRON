"""Tests for the development tooling.

The tools exist to catch mistakes faster than CI can, so what matters is that
they fail loudly on bad input and do not silently pass. The tests avoid running
the whole preflight (it shells out to builds), and instead exercise the decision
logic and one real check that is cheap.
"""

import contextlib
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# The tools directory is added unconditionally: ROOT being importable says
# nothing about whether tools/ is, and a conditional here silently skipped it.
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import preflight  # noqa: E402
import resync_pr  # noqa: E402


class PreflightTest(unittest.TestCase):
    def test_targets_exist(self):
        for target in preflight.PYFLAKES_TARGETS:
            self.assertTrue((ROOT / target).exists(), f"{target} is missing")

    def test_file_discovery_finds_sources(self):
        files = preflight._pyflakes_files()
        self.assertGreater(len(files), 100)
        self.assertTrue(all(path.endswith(".py") for path in files))

    def test_generated_bundle_is_excluded_from_linting(self):
        names = {pathlib.Path(path).name for path in preflight._pyflakes_files()}
        self.assertNotIn("ultron_core_ai.py", names)

    def test_coverage_check_passes(self):
        ok, detail = preflight.check_coverage()
        self.assertTrue(ok, detail)

    def test_checks_are_ordered_cheapest_first(self):
        names = [name for name, _ in preflight.CHECKS]
        self.assertEqual(names[0], "pyflakes")
        self.assertEqual(names[-1], "stats")

    def test_every_check_is_callable(self):
        for _, check in preflight.CHECKS:
            self.assertTrue(callable(check))


class ResyncTest(unittest.TestCase):
    def test_protected_branches(self):
        self.assertIn("main", resync_pr.PROTECTED_BRANCHES)
        self.assertIn("master", resync_pr.PROTECTED_BRANCHES)

    def test_plan_has_the_expected_steps(self):
        steps = resync_pr.plan("feature")
        self.assertEqual(len(steps), 8)
        self.assertIn("patch", steps[1])
        self.assertIn("reset --hard", steps[3])
        self.assertTrue(steps[-1].startswith("git push --force-with-lease"))

    def test_plan_is_branch_specific(self):
        self.assertIn("example-branch", resync_pr.plan("example-branch")[-1])

    @contextlib.contextmanager
    def _scratch_repository(self):
        """A throwaway repo with origin/main, a feature branch ahead of it, and a commit.

        The dry-run property used to be tested against whatever checkout the test
        happened to run in, which made it pass on a developer branch and fail in
        CI, where actions/checkout leaves a detached HEAD and the tool correctly
        refuses to run. Building the repository here tests the tool rather than
        the caller's environment.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)

            def git(*args: str) -> None:
                subprocess.run(["git", *args], cwd=root, check=True,
                               capture_output=True, text=True)

            git("init", "-q", "-b", "main")
            git("config", "user.email", "test@example.com")
            git("config", "user.name", "test")
            (root / "base.txt").write_text("base\n")
            git("add", "base.txt")
            git("commit", "-q", "-m", "base")
            git("update-ref", "refs/remotes/origin/main", "HEAD")
            git("checkout", "-q", "-b", "feature")
            (root / "ahead.txt").write_text("ahead\n")
            git("add", "ahead.txt")
            git("commit", "-q", "-m", "ahead of main")
            yield root

    def test_dry_run_does_not_touch_the_repository(self):
        with self._scratch_repository() as root:
            before = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                    capture_output=True, text=True, check=True).stdout
            code = resync_pr.main(["--dry-run", "--allow-dirty", "--repo", str(root)])
            after = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                                   capture_output=True, text=True, check=True).stdout
            self.assertEqual(code, 0)
            self.assertEqual(after, before)
            self.assertEqual(subprocess.run(["git", "status", "--porcelain"], cwd=root,
                                            capture_output=True, text=True).stdout, "")

    def test_dry_run_is_not_blocked_by_untracked_files(self):
        with self._scratch_repository() as root:
            (root / "scratch.tmp").write_text("untracked\n")
            self.assertEqual(
                resync_pr.main(["--dry-run", "--allow-dirty", "--repo", str(root)]), 0
            )

    def test_dirty_tree_is_refused(self):
        with self._scratch_repository() as root:
            (root / "scratch.tmp").write_text("untracked\n")
            self.assertEqual(resync_pr.main(["--dry-run", "--repo", str(root)]), 1)

    def test_detached_head_is_refused(self):
        with self._scratch_repository() as root:
            subprocess.run(["git", "checkout", "-q", "--detach"], cwd=root,
                           check=True, capture_output=True)
            self.assertEqual(
                resync_pr.main(["--dry-run", "--allow-dirty", "--repo", str(root)]), 1
            )

    def test_commits_ahead_is_zero_for_a_missing_ref(self):
        self.assertEqual(resync_pr.commits_ahead("no-such-branch-xyz"), 0)


if __name__ == "__main__":
    unittest.main()
