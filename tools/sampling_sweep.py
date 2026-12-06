"""What temperature and top-k are worth at a fixed sample budget.

Five samples a question, 426 withheld questions, every cell of a small grid. The number that
matters is not accuracy at one setting - it is how much of the model's ceiling the sampler can
reach for the same spend, because the budget is what a serving loop actually pays.

    python3 tools/sampling_sweep.py --checkpoint /tmp/ultron-mixed
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_time_eval as harness  # noqa: E402
from ultron_core.arithmetic_tasks import final_integer  # noqa: E402
from ultron_core.sft import exact_match  # noqa: E402


def cell(model, tokenizer, questions, temperature: float, top_k: int | None,
         n: int) -> dict[str, object]:
    solver = harness.make_many_solver(model, tokenizer, seed=0)
    first_correct = 0
    any_correct = 0
    distinct = 0
    started = time.monotonic()
    for _, question, reference in questions:
        samples = harness._batched_rows(model, tokenizer, 0, question, n, temperature,
                                        top_k=top_k)
        texts = [tokenizer.decode(row, skip_special_tokens=True) for row in samples]
        values = {final_integer(text) for text in texts if final_integer(text)}
        distinct += len(values)
        hits = [1 if exact_match(value, reference) else 0 for value in
                (final_integer(text) for text in texts)]
        first_correct += hits[0] if hits else 0
        any_correct += 1 if any(hits) else 0
    elapsed = time.monotonic() - started
    total = len(questions)
    del solver
    return {"temperature": temperature, "top_k": top_k, "questions": total,
            "first_sample_accuracy": first_correct / total,
            "any_of_n_accuracy": any_correct / total,
            "mean_distinct_answers": distinct / total,
            "seconds": round(elapsed, 2)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--temperatures", nargs="*", type=float,
                        default=[0.3, 0.8, 1.2])
    parser.add_argument("--top-k", nargs="*", type=int, default=[10, 40])
    parser.add_argument("--out", default="/tmp/ultron-sampling")
    args = parser.parse_args(argv)

    directory = Path(args.checkpoint)
    model, tokenizer = harness.load_model(directory)
    held = harness.held_out_sets(directory / "metrics.json")
    questions = [(task, question, reference)
                 for task, items in held.items() for question, reference in items]

    rows = [cell(model, tokenizer, questions, temperature, top_k, args.n)
            for temperature in args.temperatures for top_k in args.top_k]

    print(f"{'temp':>6}{'top_k':>7}{'first':>9}{'any of ' + str(args.n):>10}{'distinct':>10}")
    for row in rows:
        print(f"{row['temperature']:>6.1f}{row['top_k']:>7}{row['first_sample_accuracy']:>9.3f}"
              f"{row['any_of_n_accuracy']:>10.3f}{row['mean_distinct_answers']:>10.2f}")
    best = max(rows, key=lambda row: (row["any_of_n_accuracy"], row["first_sample_accuracy"]))
    print(f"\nbest ceiling: temperature {best['temperature']}, top_k {best['top_k']} at "
          f"{best['any_of_n_accuracy']:.3f} any-of-{args.n}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps({"n": args.n, "cells": rows}, indent=2),
                                      encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
