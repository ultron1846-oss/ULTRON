"""Measure whether spending more inference compute actually buys accuracy.

Three conditions on the same questions, same model, same verifier:

1. **greedy** - one sample at temperature 0, the usual baseline;
2. **best-of-N** - N samples, each checked by the exact arithmetic verifier, stopping at
   the first verified answer;
3. **oracle pass@N** - how often *any* of the N samples was correct. This is the ceiling
   best-of-N can reach with a perfect selector, so the gap between it and (2) measures the
   verifier, and the gap between (1) and it measures the sampling.

Two task sets are scored on purpose:

* single-digit addition, which the fine-tuned checkpoint was trained on for *other* pairs,
  so there is headroom;
* two-digit addition, which it has never seen. Test-time compute cannot create capability
  that is absent - if every sample is wrong, every condition is zero. Reporting that
  control is the difference between a measurement and an advertisement.

Usage
-----
    python tools/test_time_eval.py --checkpoint /tmp/ultron-sft --n 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from ultron_core.bpe import BPETokenizer  # noqa: E402
from ultron_core.lm import LMConfig, UltronLM  # noqa: E402
from ultron_core.sft import ChatFormat, exact_match  # noqa: E402
from ultron_core.test_time import (  # noqa: E402
    CallBudget,
    Verdict,
    arithmetic_verifier,
    best_of_n,
)

CHAT = ChatFormat()


def load_model(directory: Path) -> tuple[UltronLM, BPETokenizer]:
    tokenizer = BPETokenizer.load(directory / "tokenizer.json")
    payload = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=False)
    model = UltronLM(LMConfig(**payload["lm_config"]))
    model.load_state_dict(payload["model"])
    model.eval()
    return model, tokenizer


def make_solver(model: UltronLM, tokenizer: BPETokenizer, seed: int):
    """A (question, temperature) -> text callable that samples from the model."""

    def solve(question: str, temperature: float) -> str:
        prompt_ids = tokenizer.encode(CHAT.prompt_text(_Example(question, "")))
        budget = min(4, model.config.context - len(prompt_ids))
        if budget < 1:
            return ""
        generator = torch.Generator().manual_seed(seed + len(question) if temperature else seed)
        produced = model.generate(
            prompt_ids,
            max_new_tokens=budget,
            temperature=temperature,
            top_k=40 if temperature else None,
            eos_token_id=tokenizer.special_id(CHAT.end_tag),
            generator=generator if temperature else None,
        )
        return tokenizer.decode(produced, skip_special_tokens=True)

    return solve


class _Example:
    """The two fields the chat format reads; a full InstructionExample would validate."""

    def __init__(self, prompt: str, answer: str):
        self.prompt = prompt
        self.answer = answer


TASKS = {
    # name: (label, the operand tuples, how a question is asked)
    "single": ("single-digit pairs", [(a, b) for a in range(10) for b in range(10)]),
    "double": ("two-digit pairs (control)", [(a, b) for a in range(100) for b in range(100)]),
    "triple": ("three single-digit terms", [(a, b, c) for a in range(10) for b in range(10)
                                            for c in range(10)]),
}


def questions_for(task: str, held_out: int, seed: int) -> list[tuple[str, str]]:
    """A fixed sample of questions for one task shape."""
    if task not in TASKS:
        raise SystemExit(f"unknown task {task!r}; choose from {sorted(TASKS)}")
    label, operands = TASKS[task]
    del label
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(operands), generator=generator).tolist()[:held_out]
    questions = []
    for index in order:
        values = operands[index]
        expression = " + ".join(str(value) for value in values)
        questions.append((f"What is {expression}?", str(sum(values))))
    return questions


def score(predictions: list[str], references: list[str]) -> float:
    if len(predictions) != len(references):
        raise SystemExit("prediction and reference counts differ")
    if not predictions:
        raise SystemExit("nothing to score")
    return sum(1 for prediction, reference in zip(predictions, references)
               if exact_match(prediction, reference)) / len(predictions)


def evaluate(questions: list[tuple[str, str]], solve, *, n: int, early_exit: bool,
             temperature: float = 0.8):
    """Run one condition and return its accuracy plus the bookkeeping a report needs."""
    predictions: list[str] = []
    references: list[str] = []
    verdicts: list[Verdict] = []
    oracle = 0
    calls = 0
    started = time.monotonic()
    for index, (question, reference) in enumerate(questions):
        outcome = best_of_n(
            question, solve, n=n, temperature=temperature,
            verifier=arithmetic_verifier, budget=CallBudget(limit=max(n, 1)),
            early_exit=early_exit,
        )
        predictions.append(outcome.answer)
        references.append(reference)
        calls += outcome.calls
        oracle += int(outcome.oracle_pass)
        verdicts.extend(candidate.verdict for candidate in outcome.candidates)
        del index
    elapsed = time.monotonic() - started
    checked = [verdict for verdict in verdicts if verdict.checked]
    return {
        "accuracy": score(predictions, references),
        "oracle_pass": oracle / len(questions),
        "mean_calls": calls / len(questions),
        "verifier_coverage": (len(checked) / len(verdicts)) if verdicts else 0.0,
        "seconds": elapsed,
        "predictions": predictions[:8],
        "references": references[:8],
    }


def greedy(model, tokenizer, questions, seed: int) -> dict:
    """One greedy sample per question: the baseline every claim is measured against."""
    solve = make_solver(model, tokenizer, seed)
    started = time.monotonic()
    predictions, references, calls = [], [], 0
    for question, reference in questions:
        predictions.append(solve(question, 0.0))
        references.append(reference)
        calls += 1
    return {
        "accuracy": score(predictions, references),
        "mean_calls": calls / len(questions),
        "seconds": time.monotonic() - started,
        "predictions": predictions[:8],
        "references": references[:8],
    }


def held_out_questions(path: Path) -> list[tuple[str, str]]:
    """The exact questions a fine-tuning run withheld, from its metrics file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    examples = payload.get("held_out_set")
    if not isinstance(examples, list) or not examples:
        raise SystemExit(f"{path} does not record its held-out examples")
    return [(str(item["prompt"]), str(item["answer"])) for item in examples]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-sft")
    parser.add_argument("--pairs-from", default=None,
                        help="metrics.json from sft_demo: score only its held-out examples")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="sampling temperature for the best-of-N conditions")
    parser.add_argument("--held-out", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="/tmp/ultron-test-time")
    args = parser.parse_args(argv)

    model, tokenizer = load_model(Path(args.checkpoint))
    solve = make_solver(model, tokenizer, args.seed)
    report: dict[str, object] = {
        "checkpoint": str(args.checkpoint),
        "parameters": model.parameter_count(),
        "n": args.n,
        "conditions": {},
    }
    if args.pairs_from:
        withheld = held_out_questions(Path(args.pairs_from))
        print(f"\nscoring {len(withheld)} examples the fine-tuning run never saw")
    for task in ("single", "triple", "double"):
        label = TASKS[task][0]
        if task == "single" and args.pairs_from:
            questions = withheld
            label = "single-digit pairs (exactly the held-out set)"
        else:
            questions = questions_for(task, args.held_out, seed=args.seed + len(task))
        baseline = greedy(model, tokenizer, questions, seed=args.seed + len(task))
        sampled = evaluate(questions, solve, n=args.n, early_exit=True,
                           temperature=args.temperature)
        ceiling = evaluate(questions, solve, n=args.n, early_exit=False,
                           temperature=args.temperature)
        report["conditions"][task] = {
            "label": label,
            "questions": len(questions),
            "greedy": baseline,
            "best_of_n": sampled,
            "oracle_pass_at_n": ceiling,
        }
        print(f"\n{label}: {len(questions)} questions")
        print(f"  greedy            accuracy {baseline['accuracy']:.3f}  calls {baseline['mean_calls']:.1f}")
        print(f"  best-of-{args.n} (+verifier) accuracy {sampled['accuracy']:.3f}  "
              f"calls {sampled['mean_calls']:.2f}  verifier coverage {sampled['verifier_coverage']:.2f}")
        print(f"  oracle pass@{args.n}       accuracy {ceiling['oracle_pass']:.3f}  "
              f"calls {ceiling['mean_calls']:.1f}  (ceiling for this model)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
