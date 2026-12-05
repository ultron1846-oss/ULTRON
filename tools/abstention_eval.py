"""The risk-coverage frontier: how much coverage a fixed precision buys per sample.

Generation 10's criterion is "coverage rises at fixed 100% precision". With an exact
verifier that is a statement about how many samples a question is allowed before the
system gives up, so this tool sweeps the per-question budget and reports, for each value,
the coverage, the precision among answered questions and the mean number of samples
actually spent (the loop stops at the first verified sample).

It also evaluates the greedy drafts in one batched pass, which is what makes the sweep
cheap enough to run five times.

    python3 tools/abstention_eval.py --checkpoint /tmp/ultron-mixed --budgets 1,5,10,20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.selective import answer_with_guarantee, risk_coverage  # noqa: E402
from ultron_core.test_time import CallBudget  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_time_eval as harness  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--budgets", default="1,5,10,20")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--out", default="/tmp/ultron-abstention")
    args = parser.parse_args(argv)

    directory = Path(args.checkpoint)
    model, tokenizer = harness.load_model(directory)
    solve = harness.make_solver(model, tokenizer, seed=0)
    held = harness.held_out_sets(directory / "metrics.json")
    questions = [(task, question, reference) for task, items in held.items()
                 for question, reference in items]
    budgets = [int(value) for value in args.budgets.split(",") if value.strip()]

    started = time.monotonic()
    prompts = [tokenizer.encode(harness.CHAT.prompt_text(harness._Example(q, "")))
               for _, q, _ in questions]
    rows = model.generate_batch(prompts, max_new_tokens=6,
                                eos_token_id=tokenizer.special_id(harness.CHAT.end_tag))
    drafts = [tokenizer.decode(row, skip_special_tokens=True) for row in rows]
    print(f"{len(drafts)} greedy drafts in {time.monotonic() - started:.2f}s")

    report: dict[str, object] = {"checkpoint": str(directory), "budgets": budgets,
                                 "condition": {}}
    for budget in budgets:
        results = []
        began = time.monotonic()
        for (_, question, reference), draft in zip(questions, drafts):
            answer = answer_with_guarantee(question, solve, n=budget,
                                           temperature=args.temperature,
                                           budget=CallBudget(limit=budget), draft=draft)
            results.append((answer, reference))
        scores = risk_coverage(results)
        calls = sum(answer.calls for answer, _ in results) / len(results)
        report["condition"][str(budget)] = {**scores, "mean_calls": calls,
                                            "seconds": round(time.monotonic() - began, 2)}
        print(f"budget {budget:>3}: coverage {scores['coverage']:.3f} "
              f"precision {scores['precision']:.3f} "
              f"({scores['answered']}/{scores['total']} answered) "
              f"mean calls {calls:.2f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
