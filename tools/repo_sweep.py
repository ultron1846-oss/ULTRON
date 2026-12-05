"""Sweep the repository for spaghetti code and report it, with no opinions.

"Spaghetti" is not a vibe; it is a small number of measurable shapes. This tool
looks for the ones that actually predict maintenance cost in this repository:

    structure   module too long; function too long; nesting too deep; too many
                parameters; too many branches in one function
    duplication identical normalised function bodies in two places - the classic
                copy-paste that later diverges and is then "fixed" in one place
    errors      a bare ``except``; an ``except`` that swallows everything and
                returns nothing; ``except: pass``
    hazards     a mutable default argument; a wildcard import; ``print()`` in
                library code; a module-level ``sys.path`` edit outside tests
    debt        TODO/FIXME/XXX/HACK markers, counted per module

Everything is decided from the AST, not from regular expressions over raw text,
so a string literal containing the word "TODO" is not debt and a function body
inside a comment is not a function.

Severity is deliberate:

* **error** - something that is almost certainly a bug waiting to happen (bare
  except, mutable default, wildcard import in library code). ``--check`` exits
  non-zero on these, so CI can block on them.
* **warning** - structural cost that may be justified (a 70-line function can be
  the clearest way to write a parser). ``--check`` reports these but does not
  fail, and the scheduled workflow annotates the worst ones every run.

There is no autofix. A tool that rewrites code it does not understand is a tool
that hides spaghetti rather than removing it; the sweep's job is to make the pile
visible in ten minutes, every ten minutes.

Usage::

    python tools/repo_sweep.py                 # full report, human readable
    python tools/repo_sweep.py --check         # exit 1 if any error finding
    python tools/repo_sweep.py --json report.json
    python tools/repo_sweep.py --top 20        # worst offenders first
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import pathlib
import tokenize

ROOT = pathlib.Path(__file__).resolve().parent.parent

#: Directories that are never reviewed: vendored code, build output, caches.
SKIP_DIRS = {
    "node_modules", "__pycache__", ".git", ".venv", "build", "dist", "out",
    ".mypy_cache", ".pytest_cache", ".ruff_cache",
}

#: The single-file core is a generated concatenation of reviewed modules; sweeping
#: it would report every finding twice and attribute it to the wrong file.
GENERATED = {"ultron_core_ai.py"}

MAX_FUNCTION_LINES = 60
MAX_MODULE_LINES = 800
MAX_NESTING = 4
MAX_PARAMETERS = 6
MAX_BRANCHES = 15
MIN_DUPLICATE_LINES = 8
MAX_FINDINGS_PER_KIND = 40

BRANCH_NODES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try,
                ast.With, ast.AsyncWith, ast.Assert, ast.BoolOp)
NESTING_NODES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try,
                 ast.With, ast.AsyncWith, ast.Match)

DEBT_MARKERS = ("TODO", "FIXME", "XXX", "HACK")


class Finding:
    """One reviewable fact about one place in the code."""

    __slots__ = ("kind", "severity", "path", "line", "detail")

    def __init__(self, kind: str, severity: str, path: str, line: int, detail: str):
        self.kind = kind
        self.severity = severity
        self.path = path
        self.line = line
        self.detail = detail

    def as_dict(self) -> dict:
        return {"kind": self.kind, "severity": self.severity, "path": self.path,
                "line": self.line, "detail": self.detail}

    def __str__(self) -> str:
        return f"{self.severity:7s} {self.path}:{self.line} [{self.kind}] {self.detail}"


def iter_sources(root: pathlib.Path) -> list[pathlib.Path]:
    """Every Python file under review, in a stable order."""
    found = []
    for path in root.rglob("*.py"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.name in GENERATED:
            continue
        found.append(path)
    return sorted(found)


def relative(path: pathlib.Path, root: pathlib.Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def nesting_depth(node: ast.AST, depth: int = 0) -> int:
    """The deepest chain of nested control flow inside ``node``.

    An ``elif`` is an ``If`` sitting in the ``orelse`` of another ``If``, so a
    forty-branch dispatch chain would report forty levels of nesting. It is flat
    code, and the whole point of this detector is to find the genuinely nested
    kind, so the ``orelse`` leg does not add a level.
    """
    deepest = depth
    for name, value in ast.iter_fields(node):
        children = value if isinstance(value, list) else [value]
        for child in children:
            if not isinstance(child, ast.AST):
                continue
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, ast.If) and name == "orelse":
                step = 0
            else:
                step = 1 if isinstance(child, NESTING_NODES) else 0
            deepest = max(deepest, nesting_depth(child, depth + step))
    return deepest


def branch_count(node: ast.AST) -> int:
    return sum(1 for child in ast.walk(node) if isinstance(child, BRANCH_NODES))


def normalised_body(node: ast.AST) -> str:
    """A hash of a function's structure, with names and constants blanked out.

    Two functions with the same shape but different identifiers hash the same,
    which is what copy-paste looks like after the variables are renamed.
    """
    clone = ast.parse(ast.unparse(node)).body[0]
    clone.name = "_"
    clone.returns = None

    class Blank(ast.NodeTransformer):
        def visit_Name(self, inner):  # noqa: N802 - ast API
            return ast.copy_location(ast.Name(id="_", ctx=inner.ctx), inner)

        def visit_arg(self, inner):  # noqa: N802 - ast API
            inner.arg = "_"
            inner.annotation = None
            return inner

        def visit_Constant(self, inner):  # noqa: N802 - ast API
            return ast.copy_location(ast.Constant(value=0), inner)

    return ast.dump(Blank().visit(clone), annotate_fields=False)


def _is_library(path: pathlib.Path, root: pathlib.Path) -> bool:
    rel = relative(path, root)
    return rel.startswith("ultron_core/")


def _is_test(path: pathlib.Path, root: pathlib.Path) -> bool:
    rel = relative(path, root)
    return rel.startswith("tests/") or path.name.startswith("test_")


def scan_file(path: pathlib.Path, root: pathlib.Path) -> tuple[list[Finding], int]:
    """All findings for one file, plus its line count."""
    rel = relative(path, root)
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)
    except (SyntaxError, UnicodeDecodeError) as error:
        return [Finding("unparseable", "error", rel, 0, f"{type(error).__name__}: {error}")], 0

    lines = source.count("\n") + 1
    findings: list[Finding] = []

    library = _is_library(path, root)
    structural = "warning" if not _is_test(path, root) else "info"

    if lines > MAX_MODULE_LINES:
        findings.append(Finding(
            "module-too-long", structural, rel, 1,
            f"{lines} lines (limit {MAX_MODULE_LINES})",
        ))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
            line = node.lineno
            try:
                length = (node.end_lineno or node.lineno) - node.lineno + 1
            except AttributeError:  # pragma: no cover - 3.7 and older
                length = 1
            if length > MAX_FUNCTION_LINES:
                findings.append(Finding(
                    "function-too-long", structural, rel, line,
                    f"{name}() is {length} lines (limit {MAX_FUNCTION_LINES})",
                ))
            depth = nesting_depth(node)
            if depth > MAX_NESTING:
                findings.append(Finding(
                    "deep-nesting", structural, rel, line,
                    f"{name}() nests {depth} levels (limit {MAX_NESTING})",
                ))
            argument_count = len(node.args.args) + len(node.args.kwonlyargs)
            if argument_count > MAX_PARAMETERS:
                findings.append(Finding(
                    "too-many-parameters", structural, rel, line,
                    f"{name}() takes {argument_count} parameters "
                    f"(limit {MAX_PARAMETERS})",
                ))
            branches = branch_count(node)
            if branches > MAX_BRANCHES:
                findings.append(Finding(
                    "high-branch-count", structural, rel, line,
                    f"{name}() has {branches} branch points (limit {MAX_BRANCHES})",
                ))
            defaults = list(node.args.defaults) + [
                default for default in node.args.kw_defaults if default is not None
            ]
            for default in defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    findings.append(Finding(
                        "mutable-default", "error", rel, line,
                        f"{name}() has a mutable default argument",
                    ))
            unused = _unused_parameters(node)
            if unused and not _is_test(path, root):
                findings.append(Finding(
                    "unused-parameter", structural, rel, line,
                    f"{name}() never uses {', '.join(sorted(unused))}",
                ))

        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                findings.append(Finding(
                    "bare-except", "error", rel, node.lineno,
                    "catches everything, including KeyboardInterrupt",
                ))
            else:
                swallow = _swallow_severity(node)
                if swallow:
                    findings.append(Finding(
                        "silent-except", swallow, rel, node.lineno,
                        "catches an exception and discards it without a trace",
                    ))

        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" for alias in node.names):
                findings.append(Finding(
                    "wildcard-import", "error" if library else "warning", rel,
                    node.lineno, f"from {node.module or '.'} import *",
                ))

        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "print" and library and not _has_main_guard(tree):
                findings.append(Finding(
                    "print-in-library", "warning", rel, node.lineno,
                    "library code prints; return the value or use logging",
                ))

    # Module-level sys.path editing outside tests is a packaging smell: it means
    # the module only imports correctly when run from a particular directory.
    if library:
        for node in tree.body:
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
                        and inner.func.attr in {"insert", "append"}
                        and isinstance(inner.func.value, ast.Attribute)
                        and inner.func.value.attr == "path"):
                    findings.append(Finding(
                        "sys-path-edit", "warning", rel, inner.lineno,
                        "module edits sys.path at import time",
                    ))

    for line_number, text in _comment_lines(path):
        for marker in DEBT_MARKERS:
            if marker in text:
                findings.append(Finding(
                    "debt-marker", "warning", rel, line_number,
                    f"{marker} left in a comment",
                ))
                break

    return findings, lines


def _comment_lines(path: pathlib.Path) -> list[tuple[int, str]]:
    """Comment tokens only, so a docstring mentioning TODO is not counted as debt."""
    try:
        with path.open("rb") as handle:
            tokens = list(tokenize.tokenize(handle.readline))
    except (tokenize.TokenError, SyntaxError, OSError):
        return []
    return [(tok.start[0], tok.string) for tok in tokens if tok.type == tokenize.COMMENT]


def _has_main_guard(tree: ast.Module) -> bool:
    """Whether the module ends in ``if __name__ == "__main__":``.

    Such a module is a command-line tool with a library attached, and printing
    from its ``main()`` is how it reports results. A module without one is a
    library, and a library that prints is using stdout as its return channel.
    """
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                and test.left.id == "__name__"):
            return True
    return False


def _unused_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Parameters that never appear in the body, ignoring dunder and _-prefixed."""
    parameters = {
        argument.arg
        for argument in (
            list(node.args.args) + list(node.args.kwonlyargs) + list(node.args.posonlyargs)
        )
    }
    parameters.discard("self")
    parameters.discard("cls")
    parameters = {name for name in parameters if not name.startswith("_")}
    if not parameters:
        return set()
    used = {
        child.id for child in ast.walk(node)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
    }
    used |= {
        child.attr for child in ast.walk(node) if isinstance(child, ast.Attribute)
    }
    # A parameter passed by **kwargs or *args shows up as a bare name too, so the
    # loads check above already covers it; anything left really is unused.
    return parameters - used


def _swallow_severity(handler: ast.ExceptHandler) -> str | None:
    """How bad it is that this handler discards its exception.

    ``except X: pass`` is a warning: the failure leaves no trace at all, which is
    how a bug survives for months. ``except X: return None`` is only information -
    a parser that reports "no result" through ``None`` is a legitimate contract,
    and flagging every one of them would train the reader to ignore the report.
    """
    if len(handler.body) != 1:
        return None
    statement = handler.body[0]
    if isinstance(statement, ast.Pass):
        return "warning"
    if not isinstance(statement, ast.Return):
        return None
    if statement.value is None:
        return "info"
    if isinstance(statement.value, ast.Constant) and statement.value.value is None:
        return "info"
    return None


def find_duplicates(root: pathlib.Path, sources: list[pathlib.Path]) -> list[Finding]:
    """Functions whose normalised bodies coincide, beyond a trivial size."""
    seen: dict[str, list[tuple[str, int, str]]] = collections.defaultdict(list)
    for path in sources:
        if _is_test(path, root):
            continue
        rel = relative(path, root)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            body_lines = (node.end_lineno or node.lineno) - node.lineno + 1
            if body_lines < MIN_DUPLICATE_LINES:
                continue
            digest = hashlib.sha1(normalised_body(node).encode()).hexdigest()
            seen[digest].append((rel, node.lineno, node.name))

    findings = []
    for digest, places in seen.items():
        if len(places) < 2:
            continue
        first_path, first_line, first_name = places[0]
        others = ", ".join(f"{p}:{l} {n}()" for p, l, n in places[1:])
        findings.append(Finding(
            "duplicate-function", "warning", first_path, first_line,
            f"{first_name}() duplicates {others}",
        ))
    return findings


def sweep(root: pathlib.Path = ROOT) -> dict:
    """Run every detector and return a report."""
    sources = iter_sources(root)
    findings: list[Finding] = []
    total_lines = 0
    for path in sources:
        file_findings, lines = scan_file(path, root)
        findings.extend(file_findings)
        total_lines += lines
    findings.extend(find_duplicates(root, sources))

    by_severity = collections.Counter(finding.severity for finding in findings)
    by_kind = collections.Counter(finding.kind for finding in findings)
    return {
        "files": len(sources),
        "lines": total_lines,
        "findings": [finding.as_dict() for finding in findings],
        "by_severity": dict(sorted(by_severity.items())),
        "by_kind": dict(sorted(by_kind.items())),
    }


def render(report: dict, top: int = 15) -> str:
    lines = [
        f"scanned {report['files']} files, {report['lines']:,} lines",
        "severity: " + ", ".join(f"{k}={v}" for k, v in report["by_severity"].items()),
        "kinds: " + ", ".join(f"{k}={v}" for k, v in report["by_kind"].items()),
    ]
    errors = [f for f in report["findings"] if f["severity"] == "error"]
    warnings = [f for f in report["findings"] if f["severity"] == "warning"]
    infos = [f for f in report["findings"] if f["severity"] == "info"]
    if errors:
        lines.append("")
        lines.append(f"ERRORS ({len(errors)}):")
        for finding in errors[:MAX_FINDINGS_PER_KIND]:
            lines.append(
                f"  {finding['path']}:{finding['line']} [{finding['kind']}] "
                f"{finding['detail']}"
            )
    if warnings:
        lines.append("")
        worst = sorted(warnings, key=lambda f: (f["kind"], f["path"]))
        lines.append(f"WARNINGS ({len(warnings)}, showing {min(top, len(worst))}):")
        for finding in worst[:top]:
            lines.append(
                f"  {finding['path']}:{finding['line']} [{finding['kind']}] "
                f"{finding['detail']}"
            )
    if infos:
        lines.append("")
        lines.append(f"info ({len(infos)}, tests and generated code - reported, not scored)")
    if not errors and not warnings:
        lines.append("clean: no findings in library code")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="exit 1 when any error-severity finding exists")
    parser.add_argument("--json", metavar="PATH", help="write the full report as JSON")
    parser.add_argument("--top", type=int, default=15, help="warnings to print")
    parser.add_argument("--root", default=str(ROOT), help="repository root")
    args = parser.parse_args(argv)

    root = pathlib.Path(args.root)
    report = sweep(root)
    print(render(report, args.top))

    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nreport written to {args.json}")

    if args.check and report["by_severity"].get("error", 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
