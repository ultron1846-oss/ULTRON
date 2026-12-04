#!/usr/bin/env python3
"""Registry-driven validation: turn generator-verified topics into training data.

The audit measured the wall (docs/AUDIT_2026-12-03_BINDING_CONSTRAINT.md):

    119 usable topics, 8 accepted by the training validator, 111 refused every row

The eight were a literal tuple in ``ultron_core.data_generation``. This module
replaces "a hand-written allowlist" with "the registry plus each generator's own
verifier", which is option B1 of that audit.

Why this is not just "accept everything"
----------------------------------------
Every generator in ``tools/math_generators`` already ships a ``verify(sample)``
that re-derives the answer from the recorded ``ingredients`` and rejects a
mismatch; generation raises rather than emit a bad row. The bridge does not
trust that implicitly - it calls ``verify`` on every row it admits, plus
structural checks on the text and answer. A row enters training only if an
independent recomputation agrees with the stated answer.

Known limits, stated rather than hidden:
  * ``verify`` lives beside the generator, so a *systematically* wrong generator
    and its verifier can agree. The bridge narrows that risk (it also checks the
    answer is well formed and non-trivially related to the prompt) but does not
    eliminate it. Independent answer keys are a separate, larger piece of work.
  * Admission says a row is *storable and self-consistent*, never that a model
    can learn it.

Usage
-----
    python3 tools/curriculum_bridge.py --report
    python3 tools/curriculum_bridge.py --topic fraction_operations --samples 5
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:  # pragma: no cover - script import shim
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ultron_core.data_generation import (  # noqa: E402  (torch-free modules)
    GENERATOR_VERSION,
    MathExample,
    example_identity_digest,
    register_bridged_topics,
)

BRIDGE_VERSION = "1.0.0"

# Same module list the readiness tool uses; kept here so the bridge owns its
# own contract instead of importing a report tool.
GENERATOR_MODULES = (
    "tools.math_generators.grade1_4.generators",
    "tools.math_generators.grade5_8.generators",
    "tools.math_generators.grade8_12.generators",
    "tools.math_generators.university.generators",
)

MAX_PROMPT_CHARS = 400
MAX_ANSWER_CHARS = 64
MIN_PROMPT_CHARS = 3

# Reasoning targets. The model is not given a "thinking mode"; it is trained to
# emit the worked steps the generator already produced, then the answer, and the
# last line is what gets scored. Nothing here invents reasoning the generator
# did not state, and nothing is accepted that the verifier has not re-derived.
REASONING_STEP_PREFIX = "step: "
REASONING_ANSWER_PREFIX = "answer:"
MAX_REASONING_STEPS = 6
MAX_STEP_CHARS = 200
STYLES = ("answer", "reasoning")


def _load_modules() -> tuple[dict, dict, list[str]]:
    """Return ({topic: factory}, {topic: verifier}, import failures)."""
    factories: dict = {}
    verifiers: dict = {}
    failures: list[str] = []
    for module_name in GENERATOR_MODULES:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # pragma: no cover - defensive
            failures.append(f"{module_name}: {type(exc).__name__}: {exc}")
            continue
        generators = getattr(module, "GENERATORS", None)
        verifier = getattr(module, "verify", None)
        if not isinstance(generators, dict) or not callable(verifier):
            failures.append(f"{module_name}: missing GENERATORS or verify()")
            continue
        for topic, factory in generators.items():
            factories.setdefault(topic, factory)
            verifiers.setdefault(topic, verifier)
    return factories, verifiers, failures


def _sample(factory, seed: int, difficulty: int) -> dict:
    try:
        return factory(seed=seed, difficulty=difficulty)
    except TypeError:
        return factory(seed)


def validate_sample(topic: str, sample: object, verifier) -> list[str]:
    """Return the reasons this row must not enter training (empty means accepted)."""
    errors: list[str] = []
    if not isinstance(sample, dict):
        return ["sample is not a mapping"]
    if sample.get("topic") != topic:
        errors.append(f"sample topic {sample.get('topic')!r} != {topic!r}")
    problem = sample.get("problem")
    answer = sample.get("answer")
    if not isinstance(problem, str) or not isinstance(answer, str):
        return errors + ["problem and answer must be strings"]
    problem, answer = problem.strip(), answer.strip()
    if not MIN_PROMPT_CHARS <= len(problem) <= MAX_PROMPT_CHARS:
        errors.append(f"prompt length {len(problem)} outside {MIN_PROMPT_CHARS}..{MAX_PROMPT_CHARS}")
    if not answer or len(answer) > MAX_ANSWER_CHARS:
        errors.append(f"answer length {len(answer)} outside 1..{MAX_ANSWER_CHARS}")
    if answer.casefold() == problem.casefold():
        errors.append("answer is the prompt")
    if not sample.get("verifier"):
        errors.append("sample does not name a verifier")
    if not isinstance(sample.get("steps"), list) or not sample["steps"]:
        errors.append("sample has no worked steps")
    # The generator's own independent recomputation. This is the gate that
    # matters: a tampered answer makes verify() return False.
    try:
        if not verifier(sample):
            errors.append("generator verifier rejected the sample")
    except Exception as exc:  # pragma: no cover - verifier is defensive itself
        errors.append(f"verifier raised {type(exc).__name__}: {exc}")
    return errors


def reasoning_target(sample: dict) -> str:
    """Compose ``step: ...`` lines followed by ``answer: <exact answer>``.

    The steps are the generator's own; the answer line is the verified answer.
    Raises rather than emit a trace that could not be parsed back.
    """
    steps = [str(item).strip() for item in (sample.get("steps") or [])]
    steps = [item for item in steps if item]
    if not steps:
        raise ValueError("sample has no worked steps to learn from")
    if len(steps) > MAX_REASONING_STEPS:
        raise ValueError(f"{len(steps)} steps exceeds the {MAX_REASONING_STEPS}-step budget")
    for step in steps:
        if len(step) > MAX_STEP_CHARS:
            raise ValueError(f"step of {len(step)} chars exceeds {MAX_STEP_CHARS}")
    answer = str(sample.get("answer", "")).strip()
    if not answer:
        raise ValueError("sample has no answer")
    lines = [f"{REASONING_STEP_PREFIX}{step}" for step in steps]
    lines.append(f"{REASONING_ANSWER_PREFIX} {answer}")
    return "\n".join(lines)


def parse_final_answer(text: str) -> str | None:
    """Read the answer out of a reasoning trace, strictly.

    Only the last non-empty line counts, and it must start with ``answer:``.
    A trace that never reaches an answer returns None - which scores as
    unanswered, not as correct, and never as "close enough".
    """
    if not isinstance(text, str):
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    last = lines[-1]
    if not last.lower().startswith(REASONING_ANSWER_PREFIX):
        return None
    value = last[len(REASONING_ANSWER_PREFIX):].strip()
    return value or None


def _to_example(topic: str, sample: dict, *, seed: int, index: int, verifier_name: str,
                style: str = "answer") -> MathExample:
    row = {
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "index": index,
        "topic": topic,
        "input_text": sample["problem"].strip(),
        "target_text": (sample["answer"].strip() if style == "answer"
                        else reasoning_target(sample)),
        "generation_parameters": (
            ("bridge", BRIDGE_VERSION),
            ("difficulty", int(sample.get("difficulty", 1))),
            ("seed", seed),
            ("style", style),
            ("verifier", verifier_name),
        ),
    }
    return MathExample(
        example_id=example_identity_digest(row),
        generator_version=GENERATOR_VERSION,
        topic=topic,
        difficulty=int(sample.get("difficulty", 1)),
        input_text=row["input_text"],
        # The target the model learns to emit; the answer the scorer compares
        # against. They are the same string in "answer" style and differ in
        # "reasoning" style, where the target carries the worked steps.
        target_text=row["target_text"],
        exact_answer=str(sample["answer"]).strip(),
        seed=seed,
        index=index,
        generation_parameters=row["generation_parameters"],
        validation_status="semantically_checked",
        provenance=f"tools.math_generators:{verifier_name}",
    )


def bridgeable_topics() -> tuple[str, ...]:
    """Topics with both a generator and a verifier, excluding the core eight.

    ``linear_equations`` exists twice: as a core topic and as a G7-8 word-problem
    generator. The core implementation owns that name, so the graded duplicate is
    not a bridge candidate and must not be reported as a rejection.
    """
    from ultron_core.data_generation import SUPPORTED_TOPICS

    factories, verifiers, _ = _load_modules()
    candidates = set(factories) & set(verifiers)
    return tuple(sorted(candidates - set(SUPPORTED_TOPICS)))


def build_examples(topics, count: int, seed: int, difficulty: int = 1,
                   style: str = "answer") -> tuple[MathExample, ...]:
    """Generate, verify and convert rows. Raises rather than admit a bad row.

    ``style="reasoning"`` trains the model to show the generator's worked steps
    and then the answer. ``style="answer"`` keeps the original prompt->answer
    task. The stored ``exact_answer`` is the verified answer either way, so
    scoring stays exact-match.
    """
    if count < 1:
        raise ValueError("count must be at least 1")
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; choose one of {list(STYLES)}")
    factories, verifiers, failures = _load_modules()
    if failures:
        raise ValueError("generator modules failed to import: " + "; ".join(failures))
    wanted = tuple(topics)
    if not wanted:
        raise ValueError("topics must be non-empty")
    unknown = [topic for topic in wanted if topic not in factories or topic not in verifiers]
    if unknown:
        raise ValueError(f"topics without a generator+verifier: {sorted(unknown)}")

    # Admit these topics to the example contract. Additive on purpose: a caller
    # generating two families must not silently un-register the first.
    from ultron_core.data_generation import BRIDGED_TOPICS

    register_bridged_topics(set(BRIDGED_TOPICS) | set(wanted))

    examples: list[MathExample] = []
    for topic in wanted:
        factory, verifier = factories[topic], verifiers[topic]
        for index in range(count):
            row_seed = seed + index
            sample = _sample(factory, row_seed, difficulty)
            errors = validate_sample(topic, sample, verifier)
            if errors:
                raise ValueError(f"{topic} seed {row_seed} rejected: {'; '.join(errors)}")
            examples.append(
                _to_example(topic, sample, seed=row_seed, index=index,
                            verifier_name=str(sample.get("verifier")), style=style)
            )
    return tuple(examples)


def report(samples: int = 2, seed: int = 1) -> dict:
    """How many topics the bridge can actually turn into training rows."""
    topics = bridgeable_topics()
    accepted, rejected = [], {}
    for topic in topics:
        try:
            build_examples((topic,), count=samples, seed=seed)
            accepted.append(topic)
        except ValueError as exc:
            rejected[topic] = str(exc)[:200]
    return {
        "bridge_version": BRIDGE_VERSION,
        "generator_version": GENERATOR_VERSION,
        "bridgeable_topics": len(topics),
        "accepted_topics": len(accepted),
        "rejected_topics": len(rejected),
        "rejected_detail": dict(sorted(rejected.items())[:10]),
        "samples_per_topic": samples,
        "accepted": accepted,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert generator-verified curriculum topics into training rows."
    )
    parser.add_argument("--report", action="store_true", help="summarise bridgeable topics")
    parser.add_argument("--topic", default="", help="inspect one topic")
    parser.add_argument("--samples", type=int, default=2, help="rows per topic (default 2)")
    parser.add_argument("--seed", type=int, default=1, help="base seed (default 1)")
    parser.add_argument("--json-out", default="", help="write the report here")
    args = parser.parse_args(argv)

    if args.topic:
        examples = build_examples((args.topic,), count=args.samples, seed=args.seed)
        for example in examples:
            print(json.dumps({"topic": example.topic, "prompt": example.input_text,
                              "answer": example.exact_answer,
                              "provenance": example.provenance}, ensure_ascii=False))
        return 0

    payload = report(samples=args.samples, seed=args.seed)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    summary = {key: value for key, value in payload.items() if key != "accepted"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
