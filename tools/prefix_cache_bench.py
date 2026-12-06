"""What a shared prefix costs when you recompute it, and what it costs when you do not.

A serving loop that puts a system prompt in front of every question pays for those tokens
once per question. Caching them is only worth anything if the answers do not move, so this
benchmark reports tokens/second **and** checks the cached answers against the uncached ones,
question by question.

    python3 tools/prefix_cache_bench.py --checkpoint /tmp/ultron-mixed --questions 100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_time_eval as harness  # noqa: E402

#: 18 tokens on this tokenizer, against a 48-token context and a 16-token question: the
#: prefix has to leave room for both the question and its six-token answer.
SYSTEM_PROMPT = "Answer in numbers."


def encode_prefix(tokenizer) -> list[int]:
    tokens = tokenizer.encode(SYSTEM_PROMPT)
    if len(tokens) > 20:
        raise SystemExit(f"the prefix grew to {len(tokens)} tokens; it must leave room for a "
                         "question and its answer inside the model context")
    return tokens


def answer_ids(model, tokenizer, prompt_ids: list[int], budget: int,
               prefix_caches=None) -> list[int]:
    return model.generate(prompt_ids, max_new_tokens=budget,
                          eos_token_id=tokenizer.special_id(harness.CHAT.end_tag),
                          prefix_caches=prefix_caches)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--questions", type=int, default=100)
    parser.add_argument("--out", default="/tmp/ultron-prefix-cache")
    args = parser.parse_args(argv)

    directory = Path(args.checkpoint)
    model, tokenizer = harness.load_model(directory)
    held = harness.held_out_sets(directory / "metrics.json")
    questions = [question for items in held.values() for question, _ in items][:args.questions]
    prefix = encode_prefix(tokenizer)

    started = time.monotonic()
    prefix_caches = model.prefill(prefix)
    prefill_seconds = time.monotonic() - started

    # Uncached: the prefix is part of the prompt and is prefilled again for every question.
    uncached_tokens = 0
    uncached_answers = []
    started = time.monotonic()
    for question in questions:
        prompt_ids = prefix + harness.encode_prompt(tokenizer, question)
        budget = min(6, model.config.context - len(prompt_ids))
        produced = answer_ids(model, tokenizer, prompt_ids, budget)
        uncached_answers.append(produced)
        uncached_tokens += len(prompt_ids) + len(produced)
    uncached_seconds = time.monotonic() - started

    # Cached: the prefix is prefilled once and copied per question.
    cached_tokens = 0
    cached_answers = []
    started = time.monotonic()
    for question in questions:
        prompt_ids = harness.encode_prompt(tokenizer, question)
        budget = min(6, model.config.context - len(prefix) - len(prompt_ids))
        produced = answer_ids(model, tokenizer, prompt_ids, budget,
                              prefix_caches=prefix_caches)
        cached_answers.append(produced)
        cached_tokens += len(prefix) + len(prompt_ids) + len(produced)
    cached_seconds = time.monotonic() - started

    # Where the saving lives: the prefill alone, without the decode steps that dominate a
    # six-token answer and are identical in both arms.
    started = time.monotonic()
    for question in questions:
        prompt_ids = prefix + harness.encode_prompt(tokenizer, question)
        with torch.no_grad():
            model.forward(torch.as_tensor([prompt_ids], dtype=torch.long))
    prefill_uncached = time.monotonic() - started

    started = time.monotonic()
    for question in questions:
        prompt_ids = harness.encode_prompt(tokenizer, question)
        with torch.no_grad():
            model.forward(torch.as_tensor([prompt_ids], dtype=torch.long),
                          caches=model.copy_caches(prefix_caches),
                          positions=torch.arange(len(prefix), len(prefix) + len(prompt_ids)))
    prefill_cached = time.monotonic() - started

    identical = sum(1 for a, b in zip(uncached_answers, cached_answers) if a == b)
    report = {
        "checkpoint": str(directory),
        "questions": len(questions),
        "prefix_tokens": len(prefix),
        "prefill_seconds": round(prefill_seconds, 4),
        "uncached": {"seconds": round(uncached_seconds, 3),
                     "tokens": uncached_tokens,
                     "tokens_per_second": round(uncached_tokens / uncached_seconds, 1)},
        "cached": {"seconds": round(cached_seconds, 3), "tokens": cached_tokens,
                   "tokens_per_second": round(cached_tokens / cached_seconds, 1),
                   "excludes_prefill": True},
        "prefill_only": {"uncached_seconds": round(prefill_uncached, 3),
                         "cached_seconds": round(prefill_cached, 3),
                         "speedup": round(prefill_uncached / prefill_cached, 2)
                         if prefill_cached else 0.0},
        "identical_answers": identical,
        "all_identical": identical == len(questions),
    }

    print(f"{'mode':<10}{'questions':>10}{'tokens':>8}{'seconds':>9}{'tokens/s':>11}")
    for mode in ("uncached", "cached"):
        row = report[mode]
        print(f"{mode:<10}{len(questions):>10}{row['tokens']:>8}{row['seconds']:>9.2f}"
              f"{row['tokens_per_second']:>11.0f}")
    speedup = uncached_seconds / cached_seconds if cached_seconds else 0.0
    print(f"\n{speedup:.2f}x on the decode loop, prefix of {len(prefix)} tokens prefilled "
          f"once in {prefill_seconds * 1000:.1f} ms")
    prefill = report["prefill_only"]
    print(f"prefill alone: {prefill['uncached_seconds']:.2f}s uncached vs "
          f"{prefill['cached_seconds']:.2f}s cached ({prefill['speedup']:.2f}x) - the decode "
          "steps are the same work in both arms and dominate this workload")
    print(f"identical answers: {identical}/{len(questions)}")
    if identical != len(questions):
        print("the cached path is not the same model; the timing is not printable")
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
