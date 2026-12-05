"""Check the curriculum taxonomy against the generators that actually exist.

`ultron_core.curriculum` claims that certain topics are covered by certain
generators. This tool is what stops that claim from drifting into wishful
thinking: it reads every registry under ``tools/math_generators``, and any topic
claim that cannot be found there fails the check.

Usage::

    python tools/topic_coverage.py            # human-readable report
    python tools/topic_coverage.py --json     # machine-readable
    python tools/topic_coverage.py --check    # exit 1 if a claim is unsupported

The report deliberately leads with what is *missing*, because a coverage report
that opens with "263 generator topics" is a report about the generator library,
not about the curriculum.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultron_core.curriculum import (  # noqa: E402
    DOMAINS,
    TIERS,
    TOPICS,
    CurriculumError,
    summary,
    topological_order,
)

GENERATORS = ROOT / "tools" / "math_generators"
CORE = ROOT / "ultron_core"
BUILDER = ROOT / "tools" / "build_single_file_ai.py"


def load_registries() -> dict[str, dict]:
    """Every topic declared by every registry, keyed by topic name.

    Both the mathematics libraries (``tools/math_generators``) and the science
    ones (``tools/science_generators``) are read: a topic's data counts wherever
    it came from, and until this globbed both, a science generator could exist and
    still be invisible to the coverage report.
    """
    available: dict[str, dict] = {}
    roots = sorted(ROOT.glob("tools/*_generators"))
    paths: list[pathlib.Path] = []
    for root in roots:
        # A library may keep one registry at its root (science) or one per grade
        # band in subdirectories (mathematics); both shapes are valid.
        paths.extend(sorted(root.glob("registry.json")))
        paths.extend(sorted(root.glob("*/registry.json")))
    paths.extend(sorted(GENERATORS.glob("*/registry.json")))
    for path in paths:
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError as error:  # pragma: no cover - corrupt file
            raise SystemExit(f"{path}: not valid JSON ({error})")
        entries = payload.get("topics", [])
        band = path.parent.name
        # The library is the "*_generators" directory the registry lives under,
        # so a root-level registry and a per-band one report the same thing.
        library = next(
            (part for part in reversed(path.parts) if part.endswith("_generators")),
            path.parent.name,
        )
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            name = entry.get("topic") or entry.get("generator_topic")
            if not name:
                continue
            available.setdefault(name, {"band": band, "library": library, **entry})
    return available


def bundled_modules() -> set[str]:
    """Module names listed in the single-file builder, as a set."""
    text = BUILDER.read_text()
    start = text.index("MODULES = (")
    # Find the closing line of the tuple, not the first ")" - comments inside the
    # tuple can contain parentheses, and stopping there silently truncated the
    # list to a third of its modules.
    end = text.index("\n)\n", start)
    body = text[start:end]
    return set(re.findall(r'^\s*"([\w/]+)",', body, re.M))


def load_module_claims() -> dict:
    """Check every module a topic names: does it exist, and is it in the bundle?"""
    available = {path.stem for path in CORE.glob("*.py")}
    bundled = bundled_modules()
    missing: list[dict] = []
    not_bundled: list[dict] = []
    for entry in TOPICS:
        for name in entry.modules:
            if name not in available:
                missing.append({"topic": entry.name, "module": name})
            elif name not in bundled:
                not_bundled.append({"topic": entry.name, "module": name})
    return {
        "missing_modules": missing,
        "modules_not_in_bundle": not_bundled,
        "topics_with_modules": sum(1 for entry in TOPICS if entry.modules),
    }


def audit() -> dict:
    """Compare the taxonomy's claims with the registries."""
    available = load_registries()
    unsupported: list[dict] = []
    covered: list[dict] = []
    missing: list[dict] = []

    for entry in TOPICS:
        missing_claims = [name for name in entry.generators if name not in available]
        if missing_claims:
            unsupported.append({"topic": entry.name, "claimed": missing_claims})
        found = [name for name in entry.generators if name in available]
        record = {
            "topic": entry.name,
            "domain": entry.domain,
            "tier": entry.tier,
            "generators_found": found,
            "independent_validation": sorted({
                available[name].get("independent_validation_status", "unknown")
                for name in found
            }),
        }
        (covered if found else missing).append(record)

    modules = load_module_claims()
    return {
        "curriculum": summary(),
        "modules": modules,
        "registry_topic_count": len(available),
        "unsupported_claims": unsupported,
        "covered": covered,
        "without_generators": missing,
        "ordering": list(topological_order()),
        "claim": (
            "covered means a generator exists; it does not mean the topic is "
            "learned, benchmarked, or taught well. "
            f"{len(missing)} of {len(TOPICS)} topics have no generator at all and "
            "therefore no training data."
        ),
    }


def render(report: dict) -> str:
    curriculum = report["curriculum"]
    lines = [
        "ULTRON curriculum coverage",
        "=" * 68,
        f"topics on the curriculum : {curriculum['topic_count']}",
        f"with at least one generator: {curriculum['topics_with_generators']}",
        f"without any generator    : {curriculum['topics_without_generators']}",
        f"with a checking module   : {curriculum['topics_with_checkers']}",
        f"generator topics in registries: {report['registry_topic_count']}",
        "",
        "by verification tier:",
    ]
    for tier in TIERS:
        lines.append(f"  {tier:11} {curriculum['by_tier'][tier]:3}")
    lines.append("")
    lines.append("by domain:")
    for domain in DOMAINS:
        lines.append(f"  {domain:16} {curriculum['by_domain'][domain]:3}")
    lines.append("")

    modules = report["modules"]
    if modules["missing_modules"]:
        lines.append("MISSING MODULES (a topic names a checker that does not exist):")
        for item in modules["missing_modules"]:
            lines.append(f"  {item['topic']}: ultron_core/{item['module']}.py")
        lines.append("")
    if modules["modules_not_in_bundle"]:
        lines.append("MODULES NOT IN THE SINGLE FILE (a checker the bundle cannot reach):")
        for item in modules["modules_not_in_bundle"]:
            lines.append(f"  {item['topic']}: {item['module']}")
        lines.append("")

    if report["unsupported_claims"]:
        lines.append("UNSUPPORTED CLAIMS (a topic names a generator that does not exist):")
        for item in report["unsupported_claims"]:
            lines.append(f"  {item['topic']}: {', '.join(item['claimed'])}")
        lines.append("")

    lines.append("topics with no generator (no training data exists for these):")
    for item in report["without_generators"]:
        lines.append(f"  {item['tier']:11} {item['topic']}")
    lines.append("")
    lines.append("covered topics by tier:")
    for tier in TIERS:
        members = [item["topic"] for item in report["covered"] if item["tier"] == tier]
        if members:
            lines.append(f"  {tier:11} {len(members):2}  {', '.join(members)}")
    lines.append("")
    lines.append(report["claim"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    parser.add_argument("--check", action="store_true",
                        help="fail if any claimed generator is missing")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    try:
        report = audit()
    except CurriculumError as error:
        print(f"curriculum is inconsistent: {error}", file=sys.stderr)
        return 1

    if args.json:
        payload = json.dumps(report, indent=2, sort_keys=True)
    else:
        payload = render(report)

    if args.out:
        args.out.write_text(payload + "\n")
    else:
        print(payload)

    failures = []
    if report["unsupported_claims"]:
        failures.append(
            f"{len(report['unsupported_claims'])} topic(s) claim a generator "
            "that is not in any registry"
        )
    if report["modules"]["missing_modules"]:
        failures.append(
            f"{len(report['modules']['missing_modules'])} topic(s) claim a module "
            "that does not exist"
        )
    if report["modules"]["modules_not_in_bundle"]:
        failures.append(
            f"{len(report['modules']['modules_not_in_bundle'])} checker module(s) "
            "are missing from the single-file bundle"
        )
    if args.check and failures:
        for line in failures:
            print(line, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
