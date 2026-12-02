#!/usr/bin/env python3
"""Generate the transitive dependency license inventory (SBOM review aid).

Usage:
    python tools/dependency_licenses.py            # write docs/DEPENDENCY_LICENSES.md
    python tools/dependency_licenses.py --check    # fail if the committed file is stale

Scope: the Python dependency trees declared by requirements-ai.txt and
requirements-test.txt as installed in the running interpreter, plus the npm
tree declared by package-lock.json. requirements-seed.txt is listed
separately because its packages are optional tooling and are not installed
in a review environment by default.

Run it in a clean virtual environment created only from requirements-ai.txt
and requirements-test.txt so review tooling (pip-audit) and bootstrap
packages (pip/setuptools/wheel) do not pollute the inventory. The output is
deterministic (sorted, timestamp-free) and --check mirrors npm run
code:stats:check. This inventory informs the owner's license decision; it
does not choose a project license and makes no distribution claim.
"""
from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import distributions
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "docs" / "DEPENDENCY_LICENSES.md"

# Bootstrap and review-only tooling: present in a venv but not part of the
# audited application dependency trees.
EXCLUDED_DISTRIBUTIONS = {"pip", "setuptools", "wheel", "pip-audit"}

# Optional tooling declared in requirements-seed.txt; not installed in the
# review environment, so licenses are verified at install time instead.
SEED_REQUIREMENTS = ("datasets", "fsspec", "huggingface_hub")

SEED_REVIEW_NOTE = (
    "Not installed in the review environment; verify the license at install "
    "time (pip-audit covers the version floors in requirements-seed.txt)."
)


def _license_of(metadata) -> str:
    expression = (metadata.get("License-Expression") or "").strip()
    if expression:
        return expression
    legacy = (metadata.get("License") or "").strip()
    if legacy:
        return legacy.splitlines()[0].strip()
    classifiers = metadata.get_all("Classifier") or []
    for classifier in classifiers:
        if classifier.startswith("License ::"):
            return classifier.split("::")[-1].strip()
    return "UNKNOWN"


def python_rows() -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for dist in distributions():
        metadata = dist.metadata
        name = (metadata.get("Name") or "UNKNOWN").strip()
        if name.lower() in EXCLUDED_DISTRIBUTIONS:
            continue
        rows.append((name, dist.version, _license_of(metadata)))
    return sorted(rows, key=lambda row: row[0].lower())


def npm_rows() -> list[tuple[str, str, str]]:
    lock = json.loads((REPO_ROOT / "package-lock.json").read_text(encoding="utf-8"))
    seen: dict[tuple[str, str], str] = {}
    for path, meta in lock.get("packages", {}).items():
        if not path:
            continue
        name = path.split("node_modules/")[-1]
        license_value = meta.get("license") or "UNKNOWN"
        if isinstance(license_value, dict):
            license_value = license_value.get("type") or "UNKNOWN"
        seen[(name, str(meta.get("version") or "UNKNOWN"))] = str(license_value)
    return sorted((name, version, license_value)
                  for (name, version), license_value in seen.items())


def render() -> str:
    python = python_rows()
    npm = npm_rows()
    review_required = [row for row in python if row[2] == "UNKNOWN"]
    lines = [
        "# Transitive dependency license inventory",
        "",
        "**Scope:** Python trees from `requirements-ai.txt` + `requirements-test.txt` as",
        "installed in the review environment, and the npm tree from `package-lock.json`.",
        "`requirements-seed.txt` is listed separately (optional tooling, not installed).",
        "Bootstrap packages (`pip`, `setuptools`, `wheel`) and review tooling",
        "(`pip-audit`) are excluded by design.",
        "",
        "**Purpose:** evidence for the Phase 14 owner gate item 'transitive dependency",
        "license/SBOM review'. This document does not choose the project license and",
        "makes no distribution or release claim.",
        "",
        "**Regenerate:** `python tools/dependency_licenses.py` (check mode: `--check`).",
        "Use a clean venv created only from `requirements-ai.txt` and",
        "`requirements-test.txt` so review tooling stays out of the inventory.",
        "",
        f"## Python distributions ({len(python)})",
        "",
        "| Distribution | Version | License |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {name} | {version} | {license} |" for name, version, license in python]
    lines += [
        "",
        f"## npm packages ({len(npm)})",
        "",
        "| Package | Version | License |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {name} | {version} | {license} |" for name, version, license in npm]
    lines += [
        "",
        "## requirements-seed.txt (not installed in review environment)",
        "",
        "| Requirement | Note |",
        "| --- | --- |",
    ]
    lines += [f"| {name} | {SEED_REVIEW_NOTE} |" for name in SEED_REQUIREMENTS]
    lines += [
        "",
        "## Owner review required",
        "",
    ]
    if review_required:
        lines += [
            "The following installed distributions expose no license metadata",
            "(`UNKNOWN` above); confirm their licenses before any release:",
            "",
        ]
        lines += [f"- `{name}` {version}" for name, version, _ in review_required]
    else:
        lines.append("None: every installed distribution exposed license metadata.")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="exit non-zero if the committed inventory is stale")
    args = parser.parse_args()
    rendered = render()
    if args.check:
        try:
            current = OUTPUT_PATH.read_text(encoding="utf-8")
        except FileNotFoundError:
            print(f"Missing {OUTPUT_PATH}; run: python tools/dependency_licenses.py",
                  file=sys.stderr)
            return 1
        if current != rendered:
            print("Dependency license inventory is stale. Run: "
                  "python tools/dependency_licenses.py", file=sys.stderr)
            return 1
        print(f"Dependency license inventory verified ({len(rendered.splitlines())} lines).")
        return 0
    OUTPUT_PATH.write_text(rendered, encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH.relative_to(REPO_ROOT)} "
          f"({len(rendered.splitlines())} lines).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
