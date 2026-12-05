"""Rebase the working branch over a squash-merged main, reproducibly.

Every squash merge rewrites the branch commit under a new hash, so the next push
sees the old commit and ``main`` as divergent. The recovery is always the same
six steps, and doing it by hand seven times in one session is seven chances to
reorder them. This script does them in one order, checks the result, and refuses
to push unless the tree still builds.

The steps:

1. tag the current commit so nothing is lost (``resync-backup/<sha>``);
2. export the branch commit as a patch;
3. hard reset to ``origin/main``;
4. apply the patch;
5. regenerate the generated artifacts (bundle, statistics) and verify them;
6. amend so the commit sits directly on the new base, then
   ``push --force-with-lease``.

Safety properties: it refuses to run on ``main``, refuses a dirty tree unless
told otherwise, verifies the patch applied cleanly, and runs the full preflight
before pushing. ``--dry-run`` prints the plan and touches nothing.

Usage::

    python tools/resync_pr.py --dry-run
    python tools/resync_pr.py
    python tools/resync_pr.py --allow-dirty      # keep untracked files only
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROTECTED_BRANCHES = {"main", "master"}


class ResyncError(RuntimeError):
    """The repository is not in a state where a resync is safe."""


def git(*args: str, check: bool = True, repo: pathlib.Path | None = None) -> str:
    """Run a git command against ``repo`` (default: the repository holding this file).

    ``repo`` exists so the safety rules can be tested against a throwaway
    repository. Without it, the only repository this function could ever inspect
    was the caller's own checkout, which made the tests depend on whether CI had
    left a detached HEAD rather than on whether the tool was correct.
    """
    completed = subprocess.run(
        ["git", *args], cwd=repo or ROOT, capture_output=True, text=True
    )
    if check and completed.returncode != 0:
        raise ResyncError(
            f"git {' '.join(args)} failed: {completed.stderr.strip() or completed.stdout.strip()}"
        )
    return completed.stdout.strip()


def python(*args: str, check: bool = True) -> str:
    completed = subprocess.run(
        [sys.executable, *args], cwd=ROOT, capture_output=True, text=True
    )
    if check and completed.returncode != 0:
        raise ResyncError(
            f"python {' '.join(args)} failed: "
            f"{(completed.stdout + completed.stderr).strip()[-800:]}"
        )
    return (completed.stdout + completed.stderr).strip()


def current_branch(repo: pathlib.Path | None = None) -> str:
    return git("rev-parse", "--abbrev-ref", "HEAD", repo=repo)


def ensure_safe(allow_dirty: bool, repo: pathlib.Path | None = None) -> str:
    branch = current_branch(repo)
    if branch in PROTECTED_BRANCHES:
        raise ResyncError(f"refusing to rewrite {branch!r}")
    if not branch or branch == "HEAD":
        raise ResyncError("detached HEAD; check out the branch first")
    status = git("status", "--porcelain", repo=repo)
    if status and not allow_dirty:
        raise ResyncError(
            "working tree is dirty; commit or stash first (or pass --allow-dirty "
            "if the changes are untracked files you intend to keep)"
        )
    return branch


def commits_ahead(base: str, repo: pathlib.Path | None = None) -> int:
    count = git("rev-list", "--count", f"origin/{base}..HEAD", check=False, repo=repo)
    return int(count) if count.isdigit() else 0


def plan(branch: str) -> list[str]:
    return [
        "tag the current commit as resync-backup/<short sha>",
        "export the branch commit as a patch",
        "git fetch origin main",
        "git reset --hard origin/main",
        "apply the patch",
        "rebuild the single-file bundle and refresh statistics",
        "git commit --amend --no-edit",
        f"git push --force-with-lease origin {branch}",
    ]


def resync(branch: str, base: str = "main") -> None:
    head = git("rev-parse", "HEAD")
    tag = f"resync-backup/{head[:12]}"
    if not git("tag", "--list", tag):
        git("tag", tag, head)
    print(f"backup tag: {tag}")

    patch_dir = pathlib.Path(tempfile.mkdtemp(prefix="resync-"))
    try:
        git("format-patch", "-1", "HEAD", "-o", str(patch_dir))
        patches = sorted(patch_dir.glob("*.patch"))
        if len(patches) != 1:
            raise ResyncError(f"expected one patch, found {len(patches)}")

        git("fetch", "origin", base)
        git("reset", "--hard", f"origin/{base}")
        git("am", str(patches[0]))
        print("patch applied cleanly")

        # Generated artifacts must be regenerated: the bundle embeds the module
        # list and line counts, and statistics embed file counts, so both change
        # whenever the base does.
        print(python("tools/build_single_file_ai.py").splitlines()[-1])
        python("tools/build_single_file_ai.py", "--check")
        python("tools/topic_coverage.py", "--check")
        script = ROOT / "tools" / "code-stats.mjs"
        if script.exists() and shutil.which("node"):
            subprocess.run(
                ["node", str(script), "--output", "code-stats.json"],
                cwd=ROOT, capture_output=True, text=True,
            )
        git("add", "-A")
        if git("status", "--porcelain"):
            git("commit", "--amend", "--no-edit")
        print("commit amended")
    finally:
        shutil.rmtree(patch_dir, ignore_errors=True)

    python("tools/preflight.py", "--quiet")
    print("preflight clean")
    git("push", "--force-with-lease", "origin", branch)
    print(f"pushed {branch}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print the plan only")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="tolerate a dirty tree (untracked files)")
    parser.add_argument("--base", default="main", help="base branch (default main)")
    parser.add_argument("--repo", default=None,
                        help="repository to operate on (default: the one holding this tool)")
    args = parser.parse_args(argv)
    repo = pathlib.Path(args.repo) if args.repo else None

    try:
        branch = ensure_safe(args.allow_dirty, repo)
        if commits_ahead(args.base, repo) == 0:
            print(f"{branch} is not ahead of {args.base}; nothing to resync")
            return 0
        if args.dry_run:
            print(f"would resync {branch} onto origin/{args.base}:")
            for index, step in enumerate(plan(branch), start=1):
                print(f"  {index}. {step}")
            return 0
        resync(branch, args.base)
    except ResyncError as error:
        print(f"resync refused: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
