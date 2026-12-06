"""What an agent needs to know before it reads anything.

Two facts decide whether a coding agent is fast: which files a change can break, and where
the important code lives. Both are in the repository already - in imports and definitions -
and both cost a full scan to rediscover, which is exactly what a slow session spends its
turns on.

* ``affected_tests`` walks the reverse import graph from the changed files to the tests that
  can observe them, so an iteration runs the relevant 5% instead of all of it. It refuses
  to guess: a change it cannot reason about - a data file, a brand-new module, a file
  outside the indexed packages - selects the whole suite with the reason attached.
* ``repo_map`` ranks modules by PageRank over the same graph and prints their signatures
  inside a token budget, so a prompt can carry the shape of the repository in about a
  thousand tokens instead of a folder listing.

The ideas are borrowed: reverse-graph test selection is what ``vitest-affected`` and
``ast-graph`` do for agents, and the ranked, token-budgeted map is aider's. This is the
standard-library version - no tree-sitter, no cache database - because both jobs only need
``ast`` and the import graph that this repository already keeps clean.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

__all__ = [
    "AgentIndexError",
    "CHARS_PER_TOKEN",
    "AgentIndex",
    "Module",
    "Selection",
    "Symbol",
    "affected_tests",
    "build_index",
    "imported_modules",
    "module_name",
    "repo_map",
    "scans_repository",
]

#: Characters per token. The usual English estimate; code sits close enough to it that a
#: map trimmed by this rule stays inside the budget it promises.
CHARS_PER_TOKEN = 4


class AgentIndexError(ValueError):
    """The index was asked for an answer it cannot give honestly."""


@dataclass(frozen=True)
class Symbol:
    """One definition line, as the map prints it."""

    name: str
    kind: str
    line: int
    signature: str


@dataclass
class Module:
    """One source file, its dependencies, and what it defines."""

    name: str
    path: Path
    imports: frozenset[str] = frozenset()
    symbols: tuple[Symbol, ...] = ()
    error: str = ""
    global_test: bool = False

    @property
    def is_test(self) -> bool:
        return self.name.startswith("tests.")


@dataclass
class AgentIndex:
    """Every indexed module, by dotted name."""

    root: Path
    modules: dict[str, Module] = field(default_factory=dict)

    def __contains__(self, name: str) -> bool:
        return name in self.modules

    def __getitem__(self, name: str) -> Module:
        return self.modules[name]

    def __len__(self) -> int:
        return len(self.modules)


@dataclass(frozen=True)
class Selection:
    """Which tests to run, and the reason - printed, so a wrong selection is visible."""

    tests: list[str]
    full_suite: bool
    explanation: str


def module_name(relative: str | Path) -> str | None:
    """``pkg/base.py`` -> ``pkg.base``; a package ``__init__`` is the package itself."""
    path = Path(relative)
    if path.suffix != ".py":
        return None
    parts = list(path.with_suffix("").parts)
    if not parts:
        return None
    if parts[-1] == "__init__":
        parts.pop()
    if not parts:
        return None
    return ".".join(parts)


def imported_modules(source: str, package: str = "") -> set[str]:
    """Every module a source file imports, resolved as far as the source allows.

    ``from pkg import base`` is recorded as both ``pkg`` and ``pkg.base``, and
    ``from pkg.base import helper`` as both ``pkg.base`` and ``pkg.base.helper``: which of
    those names is a module depends on the tree, so ``build_index`` keeps only the ones that
    exist. Guessing here would be how an import edge goes missing.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".") if package else []
                if node.level > 1:
                    parts = parts[: len(parts) - (node.level - 1)]
                base = ".".join([*parts, base]) if base else ".".join(parts)
            if base:
                names.add(base)
            for alias in node.names:
                if alias.name == "*":
                    continue
                names.add(f"{base}.{alias.name}" if base else alias.name)
    return names


#: Source markers of a test that discovers modules at runtime. Such a test is affected by
#: every module that exists, which no import edge can express.
_SCANNING_MARKERS = ("pkgutil", "iter_modules", "walk_packages", "rglob(", "glob.glob",
                     "os.walk")


def scans_repository(source: str) -> bool:
    """True when a test walks the tree instead of importing what it tests."""
    return any(marker in source for marker in _SCANNING_MARKERS)


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> str:
    if isinstance(node, ast.ClassDef):
        bases = ", ".join(ast.unparse(base) for base in node.bases)
        return f"class {node.name}({bases})" if bases else f"class {node.name}"
    arguments = ast.unparse(node.args)
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix} {node.name}({arguments}){returns}"


def _symbols(tree: ast.Module, source: str) -> tuple[Symbol, ...]:
    """Top-level definitions only: the map is a table of contents, not a transcript."""
    symbols = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append(Symbol(node.name, type(node).__name__, node.lineno,
                                  _signature(node)))
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id.isupper():
                symbols.append(Symbol(target.id, "constant", node.lineno,
                                      f"{target.id} = ..."))
    return tuple(symbols)


def build_index(root: Path | str, packages: Sequence[str] = ("ultron_core", "tools", "tests"),
                tests_prefix: str = "tests") -> AgentIndex:
    """Index every ``.py`` file under ``packages`` that parses, and skip the rest.

    A file that does not parse is kept with its error rather than dropped: an index that
    silently forgets a module would under-select tests on exactly the change that broke it.
    """
    root = Path(root).resolve()
    index = AgentIndex(root=root)
    for package in packages:
        for path in sorted((root / package).rglob("*.py")):
            relative = path.relative_to(root)
            name = module_name(relative)
            if name is None:
                continue
            try:
                source = path.read_text(encoding="utf-8")
            except OSError as error:
                index.modules[name] = Module(name, path, error=str(error))
                continue
            try:
                tree = ast.parse(source)
            except SyntaxError as error:
                index.modules[name] = Module(name, path, error=f"line {error.lineno}: {error.msg}")
                continue
            parent = name if relative.name == "__init__.py" else name.rpartition(".")[0]
            index.modules[name] = Module(name, path,
                                         frozenset(imported_modules(source, package=parent)),
                                         _symbols(tree, source),
                                         global_test=(name.startswith("tests.")
                                                      and scans_repository(source)))
    _prune_to_index(index)
    return index


def _prune_to_index(index: AgentIndex) -> None:
    for name, module in index.modules.items():
        index.modules[name] = Module(name, module.path,
                                     frozenset(dep for dep in module.imports
                                               if dep in index.modules),
                                     module.symbols, module.error, module.global_test)


def _closure(index: AgentIndex, name: str, seen: set[str] | None = None) -> set[str]:
    """Everything ``name`` imports, transitively, including the package parents."""
    seen = set() if seen is None else seen
    if name in seen or name not in index:
        return seen
    seen.add(name)
    for dependency in index.modules[name].imports:
        _closure(index, dependency, seen)
    return seen


def affected_tests(index: AgentIndex, changed: Iterable[str | Path],
                   tests_prefix: str = "tests.") -> Selection:
    """The tests that can observe a change, or the whole suite and the reason why.

    The fallbacks are deliberate and are the reason this can be trusted as a gate: anything
    the graph cannot reason about - a data file, a brand-new module, a module outside the
    indexed packages - runs everything. Under-selecting is how a broken change ships.
    """
    changed = [Path(path) for path in changed]
    if not changed:
        raise AgentIndexError("no changed files given; refusing to select nothing")
    always = {name for name, module in index.modules.items()
              if module.is_test and module.global_test}
    selected: set[str] = set(always)
    for path in changed:
        name = module_name(path)
        if name is None:
            return Selection([], True, f"{path} is not Python; the import graph cannot "
                                       "speak for it, so the whole suite runs")
        if name not in index:
            return Selection([], True, f"{path} is not in the index (new or outside the "
                                       "indexed packages); the whole suite runs")
        if name.startswith(tests_prefix):
            selected.add(name)
        selected.update(test for test in index.modules
                        if test.startswith(tests_prefix) and name in _closure(index, test))
    ordered = sorted(selected)
    scanning = f", including {len(always)} suite(s) that scan the whole package"
    return Selection(ordered, False,
                     f"{len(ordered)} test module(s) reach the changed file(s){scanning}")


def _pagerank(index: AgentIndex, focus: Sequence[str], iterations: int = 40,
              damping: float = 0.85) -> dict[str, float]:
    """PageRank over the import graph. A module many others import is a module worth naming."""
    names = sorted(index.modules)
    rank = {name: 1.0 / len(names) for name in names}
    focus_terms = [term.lower() for term in focus if term]

    def boost(name: str) -> float:
        if not focus_terms:
            return 1.0
        haystack = name.lower()
        return 3.0 if any(term in haystack for term in focus_terms) else 0.5

    weights = {name: boost(name) for name in names}
    for _ in range(iterations):
        updated = {name: (1.0 - damping) * weights[name] for name in names}
        total_weight = sum(weights.values())
        for name in names:
            dependencies = index.modules[name].imports
            if not dependencies:
                continue
            share = damping * rank[name] / len(dependencies)
            for dependency in dependencies:
                updated[dependency] += share
        total = sum(updated.values()) or 1.0
        rank = {name: value / total * total_weight for name, value in updated.items()}
    return rank


def repo_map(index: AgentIndex, budget_tokens: int = 1_000,
             focus: Sequence[str] = (), packages: Sequence[str] | None = None,
             include_tests: bool = False) -> str:
    """A token-budgeted table of contents, best-ranked module first.

    Signatures only, and whole modules are added while the budget lasts rather than a
    module being cut in half: a truncated signature reads like the real thing and is not.
    Private definitions are dropped - an agent editing this repository needs the public
    surface first, and the internals are what a targeted read is for afterwards.
    """
    if budget_tokens <= 0:
        raise AgentIndexError("a map needs a positive token budget")
    budget = budget_tokens * CHARS_PER_TOKEN
    rank = _pagerank(index, focus)
    wanted = list(packages) if packages is not None else None
    candidates = [name for name in rank
                  if (wanted is None or any(name.startswith(f"{package}.") or name == package
                                            for package in wanted))
                  and (include_tests or not index.modules[name].is_test)]
    candidates.sort(key=lambda name: (-rank[name], name))
    blocks: list[str] = []
    used = 0
    for name in candidates:
        module = index.modules[name]
        if module.error:
            block = f"{name}: unparseable ({module.error})"
        else:
            public = [symbol for symbol in module.symbols if not symbol.name.startswith("_")]
            shown = (public or list(module.symbols))[:40]
            lines = [f"{name}:"] + [f"  {symbol.signature}" for symbol in shown]
            block = "\n".join(lines)
        cost = len(block) + 1
        if used + cost > budget:
            break
        blocks.append(block)
        used += cost
    return "\n".join(blocks)
