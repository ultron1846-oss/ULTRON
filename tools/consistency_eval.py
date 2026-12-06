"""What self-consistency is worth when no verifier exists.

Every guard in this repository leans on an exact checker. That checker is a luxury: it
exists for arithmetic and for tests, and for most questions there is nothing to run. This
tool measures the substitute - agreement among independent samples - against the verifier on
the same draws, so the cost of not having a verifier is a number rather than a worry.

Policies, all fed the same n samples per question:

* **greedy** - one deterministic decode, no guard at all (the control);
* **verifier** - answer with the first sample the exact checker confirms (Gen 1);
* **consensus k** - answer with the majority only when at least k of n agree;
* **union k** - the verifier's answer if it has one, otherwise consensus at k.

    python3 tools/consistency_eval.py --checkpoint /tmp/ultron-mixed --n 5

The greedy control is a real greedy decode, not ``samples[0]``: a sampled first draw is a
weaker baseline than the model actually is, and comparing agreement against it flatters
every other policy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.arithmetic_tasks import final_integer  # noqa: E402
from ultron_core.sft import exact_match  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_time_eval as harness  # noqa: E402


@dataclass
class Draw:
    """One question: its greedy answer, its samples, and the reference value."""

    question: str
    reference: str
    greedy: str
    samples: list[str]
    task: str = ""


def _numeric_key(value: str) -> tuple[int, str]:
    """Sort extracted values numerically when they are numbers, lexically otherwise."""
    try:
        return int(value), value
    except ValueError:
        return 0, value


def majority(samples: list[str]) -> tuple[str, int]:
    """The most common extracted value and its count.

    Ties break on the smallest value (numerically) rather than on insertion order, so the same samples
    always produce the same answer however the generator happened to emit them.
    """
    values = [final_integer(sample) for sample in samples]
    counts = Counter(value for value in values if value)
    if not counts:
        return "", 0
    best = max(counts.values())
    tied = [value for value, count in counts.items() if count == best]
    return min(tied, key=_numeric_key), best


def verified_answer(question: str, samples: list[str]) -> str:
    """The first sample the exact checker recomputes and confirms, or an empty string."""
    for sample in samples:
        if not sample.strip():
            continue
        verdict = harness.arithmetic_verifier(question, sample)
        if verdict.checked and verdict.correct:
            return final_integer(sample)
    return ""


def score(answered: list[tuple[str, str]]) -> dict[str, float | int]:
    correct = sum(1 for answer, reference in answered if exact_match(answer, reference))
    return {"answered": len(answered), "correct": correct,
            "precision": correct / len(answered) if answered else 0.0}


def greedy_answer(draw: Draw) -> str:
    return final_integer(draw.greedy)


def verifier_answer(draw: Draw) -> str:
    return verified_answer(draw.question, draw.samples)


def consensus_answer(k: int):
    def policy(draw: Draw) -> str:
        value, count = majority(draw.samples)
        return value if count >= k else ""
    return policy


def union_answer(k: int):
    """Verifier first, then agreement: the verifier's guarantee is kept, not diluted."""
    def policy(draw: Draw) -> str:
        answer = verified_answer(draw.question, draw.samples)
        if answer:
            return answer
        value, count = majority(draw.samples)
        return value if count >= k else ""
    return policy


def policies_for(n: int) -> dict[str, object]:
    policies: dict[str, object] = {"greedy": greedy_answer, "verifier": verifier_answer}
    for k in range(2, n + 1):
        policies[f"consensus_{k}"] = consensus_answer(k)
    for k in (3, 4):
        if k <= n:
            policies[f"union_{k}"] = union_answer(k)
    return policies


def apply_policies(draws: list[Draw], policies: dict) -> dict[str, dict]:
    """Run every policy over every draw, once, and report coverage and precision.

    A policy that answers nothing is not skipped: it is reported at coverage zero, because
    a silent omission and a deliberate refusal mean very different things to a reader.
    """
    totals = Counter(draw.task for draw in draws)
    results: dict[str, dict] = {}
    for name, policy in policies.items():
        answered: list[tuple[str, str]] = []
        answered_by_task: Counter = Counter()
        correct_by_task: Counter = Counter()
        for draw in draws:
            answer = policy(draw)
            if not answer:
                continue
            answered.append((answer, draw.reference))
            answered_by_task[draw.task] += 1
            if exact_match(answer, draw.reference):
                correct_by_task[draw.task] += 1
        results[name] = {
            **score(answered),
            "coverage": len(answered) / len(draws),
            "by_task": {task: {"coverage": answered_by_task[task] / totals[task],
                               "correct": correct_by_task[task]} for task in totals},
        }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--out", default="/tmp/ultron-consistency")
    parser.add_argument("--separate-greedy", action="store_true",
                        help="pay a second pass for the control (the pre-generation-13 path)")
    args = parser.parse_args(argv)

    directory = Path(args.checkpoint)
    model, tokenizer = harness.load_model(directory)
    held = harness.held_out_sets(directory / "metrics.json")
    questions = [(task, question, reference)
                 for task, items in held.items() for question, reference in items]
    many = harness.make_many_solver(model, tokenizer, seed=0)
    both = harness.make_control_and_samples(model, tokenizer, seed=0)
    greedy_solver = harness.make_solver(model, tokenizer, seed=0)

    started = time.monotonic()
    draws: list[Draw] = []
    for task, question, reference in questions:
        if args.separate_greedy:
            samples = many(question, args.n, args.temperature)
            greedy = greedy_solver(question, 0.0)
        else:
            greedy, samples = both(question, args.n, args.temperature)
        draws.append(Draw(question, reference, greedy, samples, task))
    sampling = time.monotonic() - started

    total = len(draws)
    report: dict[str, object] = {"checkpoint": str(directory), "n": args.n,
                                 "temperature": args.temperature, "questions": total,
                                 "sampling_seconds": round(sampling, 2), "policies": {}}

    report["policies"] = apply_policies(draws, policies_for(args.n))

    print(f"{'policy':<14}{'coverage':>10}{'precision':>11}{'answered':>10}")
    for name, row in report["policies"].items():
        print(f"{name:<14}{row['coverage']:>10.3f}{row['precision']:>11.3f}"
              f"{row['answered']:>10}")
    print(f"sampled {args.n} answers for {total} questions in {sampling:.2f}s")
    for name, row in report["policies"].items():
        tasks = ", ".join(f"{task} {data['coverage']:.2f}"
                          for task, data in sorted(row["by_task"].items()))
        print(f"  {name:<13}{tasks}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
