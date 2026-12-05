"""Measure precision at a stated coverage for verifier-gated answering.

Sampling a model and checking every answer with the exact engine gives a system that
either answers correctly or refuses. The interesting number is not accuracy alone but the
pair: how often it answers, and how often an answer is right.

    python3 tools/selective_eval.py --checkpoint /tmp/ultron-2digit-8k \
        --pairs-from /tmp/ultron-2digit-8k/metrics.json --n 5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.selective import (  # noqa: E402
    answer_with_engine,
    answer_with_guarantee,
    repair_loop,
    risk_coverage,
)
from ultron_core.test_time import CallBudget  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_time_eval as harness  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pairs-from", required=True,
                        help="metrics.json from the run that produced the checkpoint")
    parser.add_argument("--task", default=None,
                        help="which held-out set to score; defaults to every recorded task")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--strategy", choices=("guarantee", "repair", "engine"),
                        default="guarantee",
                        help="guarantee: verified sampling; repair: avoids refuted answers; "
                             "engine: exact engine first")
    parser.add_argument("--batched-greedy", action="store_true",
                        help="generate every greedy draft in one batched pass")
    parser.add_argument("--no-greedy", action="store_true",
                        help="skip the greedy first attempt, so n samples are always drawn")
    parser.add_argument("--batched", action="store_true",
                        help="draw the n candidates in one batched pass instead of "
                             "calling the model sample by sample")
    parser.add_argument("--out", default="/tmp/ultron-selective")
    args = parser.parse_args(argv)

    directory = Path(args.checkpoint)
    model, tokenizer = harness.load_model(directory)
    solve = harness.make_solver(model, tokenizer, seed=0)
    solve_many = harness.make_many_solver(model, tokenizer, seed=0) if args.batched else None
    withheld = harness.held_out_sets(Path(args.pairs_from))
    tasks = [args.task] if args.task else sorted(withheld)
    unknown = [task for task in tasks if task not in withheld]
    if unknown:
        raise SystemExit(f"{args.pairs_from} records no held-out set for {unknown}")

    report: dict[str, object] = {"checkpoint": str(directory), "n": args.n,
                                 "strategy": args.strategy,
                                 "temperature": args.temperature, "conditions": {}}
    answerer = {"engine": answer_with_engine, "repair": repair_loop,
                "guarantee": answer_with_guarantee}[args.strategy]
    drafts = None
    if args.batched_greedy and not args.no_greedy:
        questions = [question for task in tasks for question, _ in withheld[task]]
        prompts = [tokenizer.encode(harness.CHAT.prompt_text(harness._Example(q, "")))
                   for q in questions]
        rows = model.generate_batch(prompts, max_new_tokens=6,
                                    eos_token_id=tokenizer.special_id(harness.CHAT.end_tag))
        decoded = [tokenizer.decode(row, skip_special_tokens=True) for row in rows]
        drafts = dict(zip(questions, decoded))
        print(f"batched {len(drafts)} greedy drafts")
    extra = ({"solve_many": solve_many}
             if solve_many is not None and args.strategy == "guarantee" else {})
    if args.no_greedy:
        extra["greedy_first"] = False
    started = time.monotonic()
    for task in tasks:
        results = []
        for question, reference in withheld[task]:
            per_question = dict(extra)
            if drafts is not None:
                per_question["draft"] = drafts.get(question)
            answer = answerer(
                question, solve, n=args.n, temperature=args.temperature,
                budget=CallBudget(limit=args.n), **per_question)
            results.append((answer, reference))
        scores = risk_coverage(results)
        calls = sum(answer.calls for answer, _ in results) / len(results)
        report["conditions"][task] = {**scores, "mean_calls": calls}
        print(f"\n{task}: {len(results)} held-out questions")
        print(f"  coverage  {scores['coverage']:.3f}  ({scores['answered']}/{scores['total']} answered)")
        print(f"  precision {scores['precision']:.3f}  ({scores['correct']}/{scores['answered']} of answers correct)")
        print(f"  accuracy if refusals count as wrong: {scores['accuracy']:.3f}")
        print(f"  mean calls {calls:.2f}")

    report["seconds"] = round(time.monotonic() - started, 2)
    report["batched"] = bool(args.batched)
    print(f"\ntotal {report['seconds']}s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
