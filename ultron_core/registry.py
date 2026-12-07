"""A registry of published numbers, and the means to check them.

Every claim this project makes is a number produced by a command. A number without its
command is an assertion; a number with its command is a measurement someone can repeat.
This module holds the record - name, value, unit, the command that regenerates it, the
checkpoint it was measured on, the git revision it was measured at - and the checks that
make the record worth having:

* the command's script must exist in the repository;
* the names must be unique and the values finite;
* a checkpoint that records held-out questions must not have trained on any of them.

``verify`` never runs anything: it is fast enough to run on every commit. ``reproduce``
runs one benchmark and compares the fresh value with the recorded one, which is the only
check that can catch a number that was true once.
"""

from __future__ import annotations

import json
import math
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    "Benchmark",
    "Registry",
    "RegistryError",
    "contamination",
    "extract",
    "load_or_empty",
    "summarise_problems",
]


class RegistryError(ValueError):
    """A record that cannot be stored, or a value that cannot be read."""


@dataclass(frozen=True)
class Benchmark:
    """One published number, with everything needed to doubt it."""

    name: str
    value: float
    unit: str
    command: str
    key: str
    out: str
    revision: str
    checkpoint: str | None = None
    notes: str = ""
    tolerance: float = 0.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise RegistryError("a benchmark needs a name")
        if not math.isfinite(self.value):
            raise RegistryError(f"{self.name}: value must be finite")
        if not self.command.strip():
            raise RegistryError(f"{self.name}: a benchmark needs a command")
        if not self.key.strip():
            raise RegistryError(f"{self.name}: needs a key into the result file")
        if self.tolerance < 0:
            raise RegistryError(f"{self.name}: tolerance cannot be negative")

    def matches(self, fresh: float) -> bool:
        return abs(fresh - self.value) <= max(self.tolerance, 1e-12)


def extract(payload: Any, key: str) -> float:
    """Read ``a.b.0.c`` out of a JSON payload, with list indices allowed."""
    if not key.strip():
        raise RegistryError("key cannot be empty")
    current = payload
    for part in key.split("."):
        if isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError) as error:
                raise RegistryError(f"key {key!r}: no index {part!r}") from error
        elif isinstance(current, dict):
            if part not in current:
                raise RegistryError(f"key {key!r}: no field {part!r}")
            current = current[part]
        else:
            raise RegistryError(f"key {key!r}: {part!r} indexes a {type(current).__name__}")
    try:
        return float(current)
    except (TypeError, ValueError) as error:
        raise RegistryError(f"key {key!r} is not a number: {current!r}") from error


def contamination(metrics: Path) -> list[str]:
    """Problems with a checkpoint's claim that its held-out questions are unseen.

    A fine-tuning run records the exact questions it withheld. Those questions must not
    appear in the task's full example set *minus* the withheld ones - which is what the
    training set was built from - or the held-out number is measuring memorisation.
    """
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    held = payload.get("held_out_by_task")
    if not isinstance(held, dict) or not held:
        return [f"{metrics}: no held_out_by_task, so contamination cannot be ruled out"]
    problems: list[str] = []
    try:
        from .arithmetic_tasks import examples as task_examples
    except ImportError:  # the bundle: the task definitions may not ship
        return []
    for task, items in held.items():
        withheld = {str(item["prompt"]) for item in items}
        try:
            everything = {example.prompt for example in task_examples(task)}
        except Exception:  # noqa: BLE001 - an unknown task is a problem, not a crash
            problems.append(f"{task}: not a task this build knows")
            continue
        if not withheld <= everything:
            problems.append(f"{task}: withheld prompts are not in the task's example set")
        if len(withheld) >= len(everything):
            problems.append(f"{task}: every example is withheld, nothing was trained on")
    return problems


@dataclass
class Registry:
    """Every published number, keyed by name."""

    benchmarks: list[Benchmark] = field(default_factory=list)

    def add(self, benchmark: Benchmark) -> None:
        if any(existing.name == benchmark.name for existing in self.benchmarks):
            raise RegistryError(f"duplicate benchmark {benchmark.name!r}")
        self.benchmarks.append(benchmark)

    def get(self, name: str) -> Benchmark:
        for benchmark in self.benchmarks:
            if benchmark.name == name:
                return benchmark
        raise RegistryError(f"no benchmark named {name!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"format": 1, "benchmarks": [
            {**benchmark.__dict__} for benchmark in self.benchmarks]}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Registry":
        if payload.get("format") != 1:
            raise RegistryError(f"unsupported registry format {payload.get('format')!r}")
        registry = cls()
        for row in payload.get("benchmarks", []):
            registry.add(Benchmark(**row))
        if not registry.benchmarks:
            raise RegistryError("registry is empty")
        return registry

    @classmethod
    def load(cls, path: str | Path) -> "Registry":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    def verify(self, *, repository: Path, revision: str | None = None) -> list[str]:
        """Structural and contamination problems. Never runs a benchmark."""
        repository = Path(repository)
        problems: list[str] = []
        seen: set[str] = set()
        for benchmark in self.benchmarks:
            if benchmark.name in seen:
                problems.append(f"{benchmark.name}: duplicate name")
            seen.add(benchmark.name)
            script = benchmark.command.split()[0]
            if Path(script).suffix == ".py" and not (repository / script).is_file():
                problems.append(f"{benchmark.name}: command script {script} is missing")
            if benchmark.checkpoint and not Path(benchmark.checkpoint).exists():
                problems.append(f"warn: {benchmark.name}: checkpoint "
                                f"{benchmark.checkpoint} is not on this machine")
            metrics = Path(benchmark.checkpoint or "") / "metrics.json"
            if benchmark.checkpoint and metrics.is_file():
                found = contamination(metrics)
                problems.extend(f"{benchmark.name}: {problem}" for problem in found)
                if not found:
                    payload = json.loads(metrics.read_text(encoding="utf-8"))
                    count = sum(len(v) for v in payload.get("held_out_by_task", {}).values())
                    problems.append(f"warn: {benchmark.name}: {count} withheld questions "
                                    f"checked disjoint from training")
            if revision is not None and benchmark.revision != revision:
                problems.append(f"warn: {benchmark.name}: measured at "
                                f"{benchmark.revision}, repository is at {revision}")
        return problems

    def reproduce(self, name: str, *, repository: Path, timeout: float = 900.0) -> str:
        """Run one benchmark and compare its fresh value with the recorded one."""
        benchmark = self.get(name)
        repository = Path(repository)
        command = benchmark.command.replace("{out}", benchmark.out)
        # The recorded command names the script and its arguments; the interpreter is
        # this one, so a record reproduces on the machine running the check rather than
        # on whichever python3 happened to be first in the original PATH.
        try:
            completed = subprocess.run([sys.executable, *shlex.split(command)], cwd=repository,
                                       capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"{name}: FAILED, timed out after {timeout:g}s"
        if completed.returncode != 0:
            tail = " ".join((completed.stderr or completed.stdout).splitlines()[-3:])
            return f"{name}: FAILED to run ({completed.returncode}): {tail}"
        result = Path(benchmark.out) / "metrics.json"
        if not result.is_file():
            return f"{name}: FAILED, no {result} after the run"
        try:
            payload = json.loads(result.read_text(encoding="utf-8"))
            fresh = extract(payload, benchmark.key)
        except (OSError, json.JSONDecodeError, RegistryError) as error:
            return f"{name}: FAILED, could not read {benchmark.key!r}: {error}"
        verdict = "matches" if benchmark.matches(fresh) else "DIFFERS"
        return (f"{name}: {verdict} (recorded {benchmark.value:g}{benchmark.unit}, "
                f"fresh {fresh:g}{benchmark.unit})")


def load_or_empty(path: Path) -> Registry:
    return Registry.load(path) if path.is_file() else Registry(benchmarks=[])


def summarise_problems(problems: Sequence[str]) -> str:
    errors = [problem for problem in problems if not problem.startswith("warn:")]
    warnings = [problem for problem in problems if problem.startswith("warn:")]
    lines = [f"{len(errors)} problem(s), {len(warnings)} warning(s)"]
    lines.extend(f"  {problem}" for problem in problems)
    return "\n".join(lines)
