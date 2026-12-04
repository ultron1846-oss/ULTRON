"""Worked traces that carry the axiom licensing each step, and a trace scorer.

Why this module exists
----------------------
``ultron_core.axioms`` can *check* a step, but nothing produced steps for it to
check: ``generate_examples`` returns an answer and no working. So the checker had
no training-side source, and evaluation could only ask "is the final answer
right" - which a model passes by guessing, and by writing a derivation that looks
right and is not.

A trace here is a *checked object*, not a string. ``AxiomTrace.__post_init__``
re-audits its own steps through ``check_equation_step`` and re-derives the answer
from the prompt with ``solve_linear``. A row you cannot construct, you cannot
store.

What the axiom label is for
---------------------------
The label is metadata, not supervision. ``render_target`` emits the model's
training text **without** axiom names: a 61.8M model can learn to write
"distributivity" beside a line that is not a distribution, and that is recitation,
not logic. ``render_labelled`` adds the names for humans and for curriculum
ordering (additive-only traces before multiplicative ones).

Scope, stated plainly
---------------------
Two topics have a template: ``linear_equations`` (via ``worked_linear_trace``)
and ``arithmetic`` (a single ``arithmetic_evaluation`` step). Every other topic
**raises**. There is no best-effort trace, because a plausible-looking trace is
exactly the failure mode this module exists to prevent.

Reading back
------------
``read_trace_dataset`` re-audits every row it loads and ignores the stored
``verified`` flag. A file edited on disk to claim a false step is rejected on
read, with the step number and the axiom mismatch named.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from . import axioms
from .data_generation import GENERATOR_VERSION, MathExample, generate_examples

TRACE_FORMAT_VERSION = 1

# Reuses the prefix tools/curriculum_bridge.py already trains on, so a trace
# target and a reasoning target are the same shape for the tokenizer.
STEP_PREFIX = "step: "
ANSWER_PREFIX = "answer:"

# Valid, but no single law could be isolated (e.g. "-3*x = 0" -> "x = 0", where
# scaling by -1/3 is unobservable because one side is already zero). Reported
# as-is rather than dressed up as a congruence.
UNATTRIBUTED = "equivalence_preserving_rewrite"

TRACE_TOPICS = ("linear_equations", "arithmetic")

MAX_PROMPT_CHARS = axioms.MAX_INPUT_CHARS
MAX_LINE_CHARS = axioms.MAX_INPUT_CHARS
MAX_STEPS = 8
MAX_TEXT_CHARS = 4000
MANIFEST_SUFFIX = ".manifest.json"


class TraceError(ValueError):
    """A trace was refused: unverifiable, out of scope, or tampered with."""


# --------------------------------------------------------------------------- #
# the object
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TraceStep:
    """One equation, plus the law that licenses reaching it."""

    equation: str
    axiom: str

    def __post_init__(self) -> None:
        if not isinstance(self.equation, str) or not self.equation.strip():
            raise TraceError("a step needs a non-empty equation")
        if len(self.equation) > MAX_LINE_CHARS:
            raise TraceError(f"step of {len(self.equation)} chars exceeds {MAX_LINE_CHARS}")
        if self.equation.count("=") != 1:
            raise TraceError(f"a step must contain exactly one '=': {self.equation!r}")
        if not isinstance(self.axiom, str) or not self.axiom:
            raise TraceError("a step must name the axiom that licenses it")
        if self.axiom not in axioms.AXIOMS and self.axiom != UNATTRIBUTED:
            raise TraceError(f"{self.axiom!r} is not a declared axiom")

    def to_dict(self) -> dict:
        return {"equation": self.equation, "axiom": self.axiom}


@dataclass(frozen=True)
class AxiomTrace:
    """A prompt, a checked chain of steps, and the answer re-derived from it."""

    trace_id: str
    prompt: str
    steps: tuple[TraceStep, ...]
    answer: str
    topic: str
    seed: int
    index: int
    generator_version: str = GENERATOR_VERSION
    provenance: str = (
        "ultron_core.axiom_traces; every step re-audited by "
        "ultron_core.axioms.check_equation_step"
    )

    def __post_init__(self) -> None:
        if not isinstance(self.trace_id, str) or len(self.trace_id) != 64:
            raise TraceError("trace_id must be a SHA-256 hex digest")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise TraceError("a trace needs a prompt")
        if len(self.prompt) > MAX_PROMPT_CHARS:
            raise TraceError(f"prompt of {len(self.prompt)} chars exceeds {MAX_PROMPT_CHARS}")
        if not isinstance(self.steps, tuple) or not 1 <= len(self.steps) <= MAX_STEPS:
            raise TraceError(f"a trace must have 1..{MAX_STEPS} steps")
        if any(not isinstance(step, TraceStep) for step in self.steps):
            raise TraceError("steps must be TraceStep instances")
        if not isinstance(self.answer, str) or not self.answer.strip():
            raise TraceError("a trace needs an answer")
        if self.topic not in TRACE_TOPICS:
            raise TraceError(
                f"no trace template for topic {self.topic!r}; refusing to invent one"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TraceError("seed must be an integer")
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
            raise TraceError("index must be a non-negative integer")
        verify_trace(self)

    # -- views ------------------------------------------------------------- #

    @property
    def axiom_names(self) -> tuple[str, ...]:
        return tuple(step.axiom for step in self.steps)

    def equations(self) -> tuple[str, ...]:
        return tuple(step.equation for step in self.steps)

    def to_dict(self) -> dict:
        return {
            "trace_format_version": TRACE_FORMAT_VERSION,
            "trace_id": self.trace_id,
            "prompt": self.prompt,
            "topic": self.topic,
            "steps": [step.to_dict() for step in self.steps],
            "answer": self.answer,
            "seed": self.seed,
            "index": self.index,
            "generator_version": self.generator_version,
            "provenance": self.provenance,
            "verified": True,
        }


# --------------------------------------------------------------------------- #
# verification: the only way in
# --------------------------------------------------------------------------- #


def audit_chain(prompt: str, equations) -> tuple[TraceStep, ...]:
    """Walk the chain from the prompt and build the labelled steps, or raise."""
    previous = prompt
    steps: list[TraceStep] = []
    for position, equation in enumerate(equations, start=1):
        verdict = axioms.check_equation_step(previous, equation)
        if verdict["verdict"] != "valid":
            raise TraceError(
                f"step {position} ({previous!r} -> {equation!r}) is not valid: "
                f"{verdict.get('reason', verdict['verdict'])}"
            )
        steps.append(TraceStep(equation=equation, axiom=verdict["axiom"]))
        previous = equation
    return tuple(steps)


def _verify_arithmetic(prompt: str, steps: tuple[TraceStep, ...]) -> None:
    if len(steps) != 1:
        raise TraceError("an arithmetic trace carries exactly one evaluation step")
    step = steps[0]
    left, right = (part.strip() for part in step.equation.split("="))
    if axioms.equivalent(left, right) is not True:
        raise TraceError(f"arithmetic step {step.equation!r} does not evaluate")
    if axioms._has_variable(axioms.parse_expression(left).body):  # noqa: PLC2701
        raise TraceError("an arithmetic trace must not contain a variable")
    if step.axiom != "arithmetic_evaluation":
        raise TraceError(f"a numeric step is arithmetic_evaluation, not {step.axiom!r}")


def verify_trace(trace: AxiomTrace) -> dict:
    """Re-derive everything from the prompt; return what was proven.

    This is the gate for construction *and* for reading a stored row. It never
    trusts ``answer``, the stored labels, or any stored ``verified`` flag.
    """
    if trace.topic == "linear_equations":
        replayed = audit_chain(trace.prompt, trace.equations())
        if replayed != trace.steps:
            raise TraceError(
                "stored step labels disagree with a fresh audit: stored "
                f"{[step.axiom for step in trace.steps]} vs audited "
                f"{[step.axiom for step in replayed]}"
            )
        solution = axioms.solve_linear(trace.prompt)
        if solution["kind"] != "unique":
            raise TraceError(f"{trace.prompt!r} has no unique solution to trace")
        expected = axioms._format_number(solution["value"])  # noqa: PLC2701
        if trace.answer != expected:
            raise TraceError(f"answer {trace.answer!r} != re-derived {expected!r}")
    elif trace.topic == "arithmetic":
        _verify_arithmetic(trace.prompt, trace.steps)
        left = trace.steps[0].equation.split("=")[0].strip()
        if axioms.equivalent(left, trace.answer) is not True:
            raise TraceError(f"answer {trace.answer!r} does not evaluate from {left!r}")
    else:  # pragma: no cover - guarded by __post_init__
        raise TraceError(f"no trace template for topic {trace.topic!r}")
    return {"verified": True, "steps": len(trace.steps),
            "axioms": list(trace.axiom_names)}


# --------------------------------------------------------------------------- #
# building traces from the deterministic generators
# --------------------------------------------------------------------------- #


def _trace_id(prompt: str, steps: tuple[TraceStep, ...], answer: str) -> str:
    """Content-addressed: same prompt, steps and answer => same id (dedupes)."""
    payload = {
        "format": TRACE_FORMAT_VERSION,
        "prompt": prompt,
        "steps": [[step.equation, step.axiom] for step in steps],
        "answer": answer,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_trace(example: MathExample) -> AxiomTrace:
    """Turn one checked core example into a trace, or raise.

    The answer is not copied from the example: it is re-derived from the prompt
    and must agree, so a tampered example cannot smuggle a trace past the gate.
    """
    if not isinstance(example, MathExample):
        raise TraceError("build_trace needs a MathExample")
    if example.validation_status != "semantically_checked":
        raise TraceError(f"{example.example_id} was already rejected by the generator")

    if example.topic == "linear_equations":
        worked = axioms.worked_linear_trace(example.input_text)
        steps = audit_chain(example.input_text,
                            tuple(step["equation"] for step in worked["steps"]))
        answer = axioms._format_number(  # noqa: PLC2701
            axioms.solve_linear(example.input_text)["value"])
        if answer != example.target_text:
            raise TraceError(
                f"generator answer {example.target_text!r} != re-derived {answer!r}"
            )
    elif example.topic == "arithmetic":
        line = f"{example.input_text} = {example.target_text}"
        verdict = axioms.audit_step(line)
        if verdict["verdict"] != "valid":
            raise TraceError(f"arithmetic example does not evaluate: {line!r}")
        steps = (TraceStep(equation=line, axiom=verdict["axioms"][0]),)
        answer = example.target_text
    else:
        raise TraceError(
            f"no trace template for topic {example.topic!r}; refusing to invent one"
        )

    return AxiomTrace(
        trace_id=_trace_id(example.input_text, steps, answer),
        prompt=example.input_text,
        steps=steps,
        answer=answer,
        topic=example.topic,
        seed=example.seed,
        index=example.index,
    )


def generate_traces(count: int, *, topics=("linear_equations",), seed: int = 7) -> tuple[AxiomTrace, ...]:
    """Deterministically generate ``count`` traced examples for the given topics."""
    topics = tuple(topics)
    unknown = [topic for topic in topics if topic not in TRACE_TOPICS]
    if unknown:
        raise TraceError(f"no trace template for {unknown}; choose from {list(TRACE_TOPICS)}")
    if not topics:
        raise ValueError("topics must not be empty")
    return tuple(
        build_trace(example)
        for example in generate_examples(seed=seed, count=count, topics=topics)
    )


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #


def render_target(trace: AxiomTrace) -> str:
    """The training text: worked steps and the answer, no axiom names."""
    lines = [f"{STEP_PREFIX}{step.equation}" for step in trace.steps]
    lines.append(f"{ANSWER_PREFIX} {trace.answer}")
    return "\n".join(lines)


def render_labelled(trace: AxiomTrace) -> str:
    """The same trace with ``[axiom]`` suffixes - for humans, not for training."""
    lines = [f"{STEP_PREFIX}{step.equation}    [{step.axiom}]" for step in trace.steps]
    lines.append(f"{ANSWER_PREFIX} {trace.answer}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# dataset rows: write, read back, re-audit
# --------------------------------------------------------------------------- #


def to_row(trace: AxiomTrace) -> dict:
    return trace.to_dict()


def from_row(row) -> AxiomTrace:
    """Rebuild a trace from a stored row; re-audit it before it is returned."""
    if not isinstance(row, dict):
        raise TraceError("a trace row must be a mapping")
    if row.get("trace_format_version") != TRACE_FORMAT_VERSION:
        raise TraceError(
            f"unsupported trace format {row.get('trace_format_version')!r}; "
            f"this reader speaks {TRACE_FORMAT_VERSION}"
        )
    raw_steps = row.get("steps")
    if not isinstance(raw_steps, list):
        raise TraceError("trace row has no step list")
    steps = []
    for position, item in enumerate(raw_steps, start=1):
        if not isinstance(item, dict):
            raise TraceError(f"step {position} is not a mapping")
        steps.append(TraceStep(equation=item.get("equation"), axiom=item.get("axiom")))
    trace = AxiomTrace(
        trace_id=row.get("trace_id"),
        prompt=row.get("prompt"),
        steps=tuple(steps),
        answer=row.get("answer"),
        topic=row.get("topic"),
        seed=row.get("seed"),
        index=row.get("index"),
        generator_version=row.get("generator_version") or GENERATOR_VERSION,
        provenance=row.get("provenance") or "re-read from a trace dataset",
    )
    expected_id = _trace_id(trace.prompt, trace.steps, trace.answer)
    if trace.trace_id != expected_id:
        raise TraceError(
            f"trace_id {trace.trace_id[:12]}... does not match its contents "
            f"({expected_id[:12]}...); the row was edited after it was written"
        )
    return trace


def trace_manifest(traces, *, path: str | None = None) -> dict:
    """Everything a reader needs to check the file was not touched."""
    items = tuple(traces)
    digest = hashlib.sha256()
    for trace in items:
        digest.update(json.dumps(to_row(trace), sort_keys=True).encode("utf-8"))
        digest.update(b"\n")
    counts: dict[str, int] = {}
    axioms_used: dict[str, int] = {}
    for trace in items:
        counts[trace.topic] = counts.get(trace.topic, 0) + 1
        for name in trace.axiom_names:
            axioms_used[name] = axioms_used.get(name, 0) + 1
    return {
        "trace_format_version": TRACE_FORMAT_VERSION,
        "generator_version": GENERATOR_VERSION,
        "path": path,
        "trace_count": len(items),
        "per_topic": dict(sorted(counts.items())),
        "axioms_used": dict(sorted(axioms_used.items(), key=lambda kv: -kv[1])),
        "unattributed_steps": axioms_used.get(UNATTRIBUTED, 0),
        "rows_sha256": digest.hexdigest(),
        "all_steps_verified": True,
        "note": (
            "every step was re-audited by ultron_core.axioms.check_equation_step at "
            "write time and again at read time; the digest covers the rows in order"
        ),
    }


def write_trace_dataset(path, traces) -> dict:
    """Write JSONL + manifest atomically; return the manifest."""
    items = tuple(traces)
    if not items:
        raise ValueError("refusing to write an empty trace dataset")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(to_row(trace), sort_keys=True) for trace in items) + "\n"
    manifest = trace_manifest(items, path=str(target))
    with tempfile.TemporaryDirectory(dir=str(target.parent)) as staging:
        staged = Path(staging) / "rows.jsonl"
        staged.write_text(body, encoding="utf-8")
        read_back = _read_rows(staged)
        if len(read_back) != len(items):
            raise TraceError("staged trace file did not read back whole")
        staged.replace(target)
    Path(str(target) + MANIFEST_SUFFIX).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _read_rows(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TraceError(f"line {number} is not JSON: {exc}") from exc
        rows.append(row)
    return rows


def read_trace_dataset(path) -> tuple[AxiomTrace, ...]:
    """Load and re-audit a trace dataset. Stored ``verified`` flags are ignored."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"trace dataset not found: {source}")
    rows = _read_rows(source)
    traces = tuple(from_row(row) for row in rows)
    manifest_path = Path(str(source) + MANIFEST_SUFFIX)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fresh = trace_manifest(traces, path=manifest.get("path"))
        if manifest.get("rows_sha256") != fresh["rows_sha256"]:
            raise TraceError("trace dataset does not match its manifest digest")
    return traces


# --------------------------------------------------------------------------- #
# scoring a trace the model wrote
# --------------------------------------------------------------------------- #


def extract_trace(text: str) -> tuple[list[str], str | None]:
    """Split model output into checkable step lines and the trailing answer."""
    if not isinstance(text, str):
        raise TraceError("trace text must be a string")
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS]
    answer: str | None = None
    steps: list[str] = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        lowered = line.lower()
        if lowered.startswith(ANSWER_PREFIX):
            answer = line[len(ANSWER_PREFIX):].strip() or None
            continue
        if lowered.startswith(STEP_PREFIX):
            line = line[len(STEP_PREFIX):].strip()
        if line:
            steps.append(line)
    return steps, answer


def _answer_key(text: str | None):
    if text is None:
        return None
    value = " ".join(text.split()).lower()
    if value.startswith("x ="):
        value = value[3:].strip()
    try:
        return ("exact", Fraction(value))
    except (ValueError, ZeroDivisionError):
        return ("text", value)


def score_trace_text(text: str, *, expected_answer: str | None = None,
                     prompt: str | None = None) -> dict:
    """Score a trace by the validity of its steps, not only its last line.

    ``prompt`` switches to chain mode: step *i* is checked against step *i-1*
    (starting from the prompt), which is the claim a solution actually makes -
    "this equation has the same solutions as that one". Without a prompt each
    line is checked as a standalone ``left = right`` claim.

    ``fully_justified`` is true only when there is at least one step, every step
    is parseable, every step is licensed by a **named** law, and the answer is
    correct. Two things are deliberately excluded:

    * A trace that claims nothing is not vacuously justified.
    * Jumping straight from the prompt to the answer preserves the solution set
      (``check_equation_step`` says *valid*) but isolates no law, so it is
      counted as ``unattributed`` and does **not** earn full justification.
      Otherwise "show your work" would be scored by a model that does not.
    """
    steps, answer = extract_trace(text)
    detail: list[dict] = []
    previous = prompt.strip() if isinstance(prompt, str) and prompt.strip() else None
    mode = "chain" if previous else "standalone"
    restatements = 0
    for line in steps:
        if previous is not None and " ".join(line.split()) == " ".join(previous.split()):
            # A restated equation is not a move: nothing changed, so nothing is
            # justified and nothing is broken. Counting it as "valid" would let a
            # model pad a trace with the prompt and look like it showed work.
            detail.append({"line": line, "verdict": "restatement", "axioms": [],
                           "reason": "restates the previous equation", "mode": mode})
            restatements += 1
            continue
        if previous is not None:
            verdict = axioms.check_equation_step(previous, line)
            if verdict["verdict"] != "unparsed":
                entry = {"line": line, "verdict": verdict["verdict"],
                         "axioms": [verdict["axiom"]] if verdict.get("axiom") else [],
                         "reason": verdict.get("reason", ""), "mode": "chain"}
            else:
                standalone = axioms.audit_step_any(line)
                entry = {"line": line, "verdict": standalone["verdict"],
                         "axioms": standalone.get("axioms", []),
                         "reason": standalone.get("reason", ""), "mode": "equality"}
            previous = line
        else:
            standalone = axioms.audit_step_any(line)
            entry = {"line": line, "verdict": standalone["verdict"],
                     "axioms": standalone.get("axioms", []),
                     "reason": standalone.get("reason", ""), "mode": "equality"}
        detail.append(entry)

    named_axioms = axioms.AXIOMS
    for item in detail:
        item["named"] = any(name in named_axioms for name in item.get("axioms") or ())

    valid = [item for item in detail if item["verdict"] == "valid"]
    invalid = [item for item in detail if item["verdict"] == "invalid"]
    unparsed = [item for item in detail
                if item["verdict"] not in ("valid", "invalid", "restatement")]
    used: dict[str, int] = {}
    for item in valid:
        for name in item["axioms"]:
            used[name] = used.get(name, 0) + 1

    answer_correct: bool | None = None
    if expected_answer is not None:
        answer_correct = _answer_key(answer) is not None and (
            _answer_key(answer) == _answer_key(expected_answer))

    unattributed = [item for item in valid if not item["named"]]

    fully_justified = bool(
        valid and not invalid and not unparsed and not unattributed
        and answer_correct is True
    )
    return {
        "steps": len(detail),
        "valid": len(valid),
        "invalid": len(invalid),
        "unparsed": len(unparsed),
        "restatements": restatements,
        "unattributed": len(unattributed),
        "first_invalid": invalid[0] if invalid else None,
        "axioms_used": dict(sorted(used.items(), key=lambda kv: -kv[1])),
        "answer": answer,
        "answer_correct": answer_correct,
        "fully_justified": fully_justified,
        "mode": mode,
        "detail": detail,
    }


def summarize_scores(scores) -> dict:
    """Aggregate per-prediction trace scores into one citable block."""
    items = [score for score in scores if isinstance(score, dict)]
    steps = sum(item.get("steps", 0) for item in items)
    valid = sum(item.get("valid", 0) for item in items)
    unattributed = sum(item.get("unattributed", 0) for item in items)
    invalid = sum(item.get("invalid", 0) for item in items)
    unparsed = sum(item.get("unparsed", 0) for item in items)
    justified = sum(1 for item in items if item.get("fully_justified") is True)
    with_steps = sum(1 for item in items if item.get("steps", 0) > 0)
    used: dict[str, int] = {}
    for item in items:
        for name, count in (item.get("axioms_used") or {}).items():
            used[name] = used.get(name, 0) + count
    return {
        "predictions": len(items),
        "predictions_with_steps": with_steps,
        "steps": steps,
        "valid_steps": valid,
        "invalid_steps": invalid,
        "unparsed_steps": unparsed,
        "unattributed_steps": unattributed,
        "step_validity_rate": (valid / steps) if steps else None,
        "fully_justified": justified,
        "fully_justified_rate": (justified / len(items)) if items else None,
        "axioms_used": dict(sorted(used.items(), key=lambda kv: -kv[1])),
        "reading": (
            "a step counts as valid only when a named law (or exact equivalence) "
            "licenses it; a right answer with an invalid step is not fully justified"
        ),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _print_trace(trace: AxiomTrace) -> None:
    print(f"prompt: {trace.prompt}    [{trace.topic}, seed={trace.seed}, index={trace.index}]")
    for line in render_labelled(trace).splitlines():
        print(f"  {line}")
    print(f"  trace_id {trace.trace_id[:12]}...  verified\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate axiom-labelled traces, re-audit them, or score a trace."
    )
    parser.add_argument("--generate", type=int, default=0,
                        help="generate this many traced examples")
    parser.add_argument("--topic", default="linear_equations",
                        help=f"one of {list(TRACE_TOPICS)} (default: linear_equations)")
    parser.add_argument("--seed", type=int, default=7, help="generator seed (default: 7)")
    parser.add_argument("--out", default="", help="write JSONL + manifest here")
    parser.add_argument("--audit", default="", help="re-audit an existing trace dataset")
    parser.add_argument("--show", type=int, default=0, help="print the first N traces")
    parser.add_argument("--score", default="", help="score a trace text file")
    parser.add_argument("--prompt", default="", help="with --score: the problem the trace solves")
    parser.add_argument("--expected", default="", help="with --score: the correct answer")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.audit:
            traces = read_trace_dataset(args.audit)
            manifest = trace_manifest(traces, path=args.audit)
            print(f"audited {len(traces)} traces: every step re-derived, all valid")
            print(f"topics: {manifest['per_topic']}")
            print(f"axioms: {manifest['axioms_used']}")
            if args.show:
                for trace in traces[:args.show]:
                    _print_trace(trace)
            return 0

        if args.score:
            text = Path(args.score).read_text(encoding="utf-8")
            score = score_trace_text(text, expected_answer=args.expected or None,
                                     prompt=args.prompt or None)
            for item in score["detail"]:
                tick = {"valid": "ok ", "invalid": "BAD",
                        "restatement": "-- "}.get(item["verdict"], "?? ")
                axioms_text = ",".join(item["axioms"]) or item.get("reason", "")
                print(f"  [{tick}] {item['line']}  ->  {axioms_text}")
            print(f"steps={score['steps']} valid={score['valid']} "
                  f"invalid={score['invalid']} unparsed={score['unparsed']} "
                  f"restatements={score['restatements']} "
                  f"unattributed={score['unattributed']} "
                  f"answer_correct={score['answer_correct']} "
                  f"fully_justified={score['fully_justified']}")
            sound = score["invalid"] == 0 and score["unparsed"] == 0
            if score["answer_correct"] is not None:
                sound = sound and score["answer_correct"]
            return 0 if sound else 1

        if args.generate <= 0:
            build_parser().print_help()
            return 2
        traces = generate_traces(args.generate, topics=(args.topic,), seed=args.seed)
        manifest = trace_manifest(traces)
        print(f"generated {len(traces)} traces: {manifest['per_topic']}")
        print(f"axioms: {manifest['axioms_used']}")
        for trace in traces[: args.show or 2]:
            _print_trace(trace)
        if args.out:
            written = write_trace_dataset(args.out, traces)
            print(f"wrote {written['trace_count']} rows to {args.out} (+ {MANIFEST_SUFFIX})")
        return 0
    except (TraceError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1 if isinstance(exc, TraceError) else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
