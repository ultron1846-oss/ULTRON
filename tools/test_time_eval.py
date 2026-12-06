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
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from ultron_core.arithmetic_tasks import TASKS as TASK_SPECS, examples  # noqa: E402
from ultron_core.bpe import BPETokenizer  # noqa: E402
from ultron_core.lm import LMConfig, UltronLM  # noqa: E402
from ultron_core.sft import ChatFormat, exact_match  # noqa: E402
from ultron_core.test_time import (  # noqa: E402
    Verdict,
    arithmetic_verifier,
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
    """A (question, temperature) -> text callable that samples from the model.

    Each call draws a different sample. The generator seed mixes the question, the sample
    index and the base seed: seeding from the question alone made every "sample" in a
    best-of-N batch identical, which silently turned best-of-N into a single sample and
    made the oracle ceiling equal to it by construction.
    """
    counter = {"call": 0}

    def solve(question: str, temperature: float) -> str:
        prompt_ids = encode_prompt(tokenizer, question)
        budget = min(6, model.config.context - len(prompt_ids))
        if budget < 1:
            return ""
        counter["call"] += 1
        sample_seed = (seed * 1_000_003 + len(question) * 7919 + counter["call"]
                       if temperature else seed)
        generator = torch.Generator().manual_seed(sample_seed)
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


def _batched_rows(model: UltronLM, tokenizer: BPETokenizer, seed: int, question: str,
                  n: int, temperature: float, include_greedy: bool = False,
                  top_k: int | None = 40) -> list[list[int]]:
    """One batched draw for a question, optionally with the greedy control as row 0."""
    prompt_ids = tokenizer.encode(CHAT.prompt_text(_Example(question, "")))
    budget = min(6, model.config.context - len(prompt_ids))
    if budget < 1 or n < 1:
        return []
    generator = torch.Generator().manual_seed(seed * 1_000_003 + len(question) * 7919)
    return model.sample_batch(prompt_ids, n, temperature=temperature,
                              max_new_tokens=budget, top_k=top_k,
                              eos_token_id=tokenizer.special_id(CHAT.end_tag),
                              generator=generator, include_greedy=include_greedy)


def make_many_solver(model: UltronLM, tokenizer: BPETokenizer, seed: int):
    """A (question, n, temperature) -> list of texts callable backed by one batched draw.

    Same distribution as ``make_solver`` at the same temperature, but the n samples share
    a prefill and are decoded together. The generator is seeded from the question and the
    base seed only, so a question always receives the same set of samples: a benchmark
    that redraws differently between arms is not comparing arms.
    """
    def many(question: str, n: int, temperature: float) -> list[str]:
        rows = _batched_rows(model, tokenizer, seed, question, n, temperature)
        return [tokenizer.decode(row, skip_special_tokens=True) for row in rows]

    return many


def make_control_and_samples(model: UltronLM, tokenizer: BPETokenizer, seed: int):
    """A (question, n, temperature) -> (greedy text, sample texts) callable, one pass.

    The control used to cost its own prefill and decode even though it shares the prompt
    with the samples; ``sample_batch(include_greedy=True)`` makes it row 0 of the draw.
    The samples are bit-identical to ``make_many_solver``'s, which is what lets a
    benchmark swap one for the other.
    """
    def both(question: str, n: int, temperature: float) -> tuple[str, list[str]]:
        rows = _batched_rows(model, tokenizer, seed, question, n, temperature,
                             include_greedy=True)
        if not rows:
            return "", []
        texts = [tokenizer.decode(row, skip_special_tokens=True) for row in rows]
        return texts[0], texts[1:]

    return both


def encode_prompt(tokenizer: BPETokenizer, question: str) -> list[int]:
    """The token ids of the chat-formatted question, in one place.

    Every harness in this directory rendered the same template inline, which is how a
    measurement ends up comparing two slightly different prompts.
    """
    return tokenizer.encode(CHAT.prompt_text(_Example(question, "")))


def greedy_with_ids(model: UltronLM, tokenizer: BPETokenizer,
                    question: str) -> tuple[str, list[int]]:
    """The greedy answer and the ids it was made of.

    Calibration needs the ids: the text alone cannot be scored without re-tokenising it,
    and re-tokenising a decoded continuation is not guaranteed to give back the tokens the
    model actually chose.
    """
    prompt_ids = encode_prompt(tokenizer, question)
    budget = min(6, model.config.context - len(prompt_ids))
    if budget < 1:
        return "", []
    produced = model.generate(prompt_ids, max_new_tokens=budget,
                              eos_token_id=tokenizer.special_id(CHAT.end_tag))
    return tokenizer.decode(produced, skip_special_tokens=True), produced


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
    """A fixed sample of questions for one shared arithmetic task."""
    if task not in TASK_SPECS:
        raise SystemExit(f"unknown task {task!r}; choose from {sorted(TASK_SPECS)}")
    items = examples(task)
    order = random.Random(seed).sample(range(len(items)), min(held_out, len(items)))
    return [(items[index].prompt, items[index].answer) for index in order]


def score(predictions: list[str], references: list[str]) -> float:
    if len(predictions) != len(references):
        raise SystemExit("prediction and reference counts differ")
    if not predictions:
        raise SystemExit("nothing to score")
    return sum(1 for prediction, reference in zip(predictions, references)
               if exact_match(prediction, reference)) / len(predictions)


def evaluate(questions: list[tuple[str, str]], solve, *, n: int, early_exit: bool,
             temperature: float = 0.8, solve_many=None):
    """Score best-of-N and the oracle ceiling on one shared set of samples.

    Both conditions must read the *same* draws, or they are not comparable: an early exit
    spends fewer samples and shifts every later draw, so a separately measured ceiling can
    come out above a selection that had the same information. Samples are therefore drawn
    once per question, and the early-exit call count is recorded rather than acted on.
    """
    predictions: list[str] = []
    references: list[str] = []
    verdicts: list[Verdict] = []
    oracle = 0
    calls = 0
    started = time.monotonic()
    for question, reference in questions:
        # One prefill and one batched decode per token when the caller can draw a batch;
        # otherwise n separate calls. Both paths hand the *same* number of samples to the
        # verifier, so best-of-N and the ceiling are computed from comparable draws.
        if solve_many is not None and n > 1:
            samples = list(solve_many(question, n, temperature))[:n]
        else:
            samples = [solve(question, temperature) for _ in range(max(n, 1))]
        accepted: str | None = None
        for text in samples:
            verdict = arithmetic_verifier(question, text)
            verdicts.append(verdict)
            if verdict.checked and verdict.correct and text.strip() and accepted is None:
                accepted = text
        predictions.append(accepted if accepted is not None else "")
        references.append(reference)
        # Every condition reads the same draws; the early-exit figure is what the
        # search *would* have spent, not a shorter sample set.
        calls += (next(index + 1 for index, text in enumerate(samples)
                       if arithmetic_verifier(question, text).checked
                       and arithmetic_verifier(question, text).correct)
                  if early_exit and accepted is not None else max(n, 1))
        oracle += int(any(exact_match(sample, reference) for sample in samples))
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


def held_out_sets(path: Path) -> dict[str, list[tuple[str, str]]]:
    """The exact questions a fine-tuning run withheld, per task it trained on."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    by_task = payload.get("held_out_by_task")
    if not isinstance(by_task, dict) or not by_task:
        raise SystemExit(f"{path} does not record held-out examples per task")
    sets: dict[str, list[tuple[str, str]]] = {}
    for task, items in by_task.items():
        if task not in TASK_SPECS:
            raise SystemExit(f"{path} names an unknown task {task!r}")
        if not isinstance(items, list) or not items:
            raise SystemExit(f"{path} records no held-out examples for {task!r}")
        sets[task] = [(str(item["prompt"]), str(item["answer"])) for item in items]
    return sets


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
    parser.add_argument("--batched", action="store_true",
                        help="draw the n samples in one batched pass")
    parser.add_argument("--out", default="/tmp/ultron-test-time")
    args = parser.parse_args(argv)

    model, tokenizer = load_model(Path(args.checkpoint))
    solve = make_solver(model, tokenizer, args.seed)
    solve_many = make_many_solver(model, tokenizer, args.seed) if args.batched else None
    report: dict[str, object] = {
        "checkpoint": str(args.checkpoint),
        "parameters": model.parameter_count(),
        "n": args.n,
        "batched": bool(args.batched),
        "conditions": {},
    }
    withheld: dict[str, list[tuple[str, str]]] = {}
    if args.pairs_from:
        withheld = held_out_sets(Path(args.pairs_from))
        print("\nscoring the questions the fine-tuning run never saw: "
              + ", ".join(f"{task} {len(items)}" for task, items in withheld.items()))
    for task in ("single", "no-carry", "triple", "double"):
        label = TASK_SPECS[task].description
        if task in withheld:
            questions = withheld[task]
            label = f"{label} (exactly the held-out set)"
        else:
            questions = questions_for(task, args.held_out, seed=args.seed + len(task))
        baseline = greedy(model, tokenizer, questions, seed=args.seed + len(task))
        sampled = evaluate(questions, solve, n=args.n, early_exit=True,
                           temperature=args.temperature, solve_many=solve_many)
        ceiling = evaluate(questions, solve, n=args.n, early_exit=False,
                           temperature=args.temperature, solve_many=solve_many)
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
