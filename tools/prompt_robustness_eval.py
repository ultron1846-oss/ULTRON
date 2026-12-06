"""Is the model adding, or answering the string it was trained on?

Runs the same 426 withheld questions through the same greedy decoder under four renderings of
the user turn and reports accuracy per arm, per task. The control arm must reproduce the
recorded accuracy before any drop in another arm means anything: if it does not, the harness
is wrong and the table stops.

    python3 tools/prompt_robustness_eval.py --checkpoint /tmp/ultron-mixed
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.prompt_variants import ARMS, PromptError, variants  # noqa: E402
from ultron_core.sft import exact_match  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_time_eval as harness  # noqa: E402


def run_arm(model, tokenizer, questions, arm: str) -> dict[str, object]:
    answers = []
    correct = 0
    per_task: dict[str, list[int]] = {}
    for task, question, reference in questions:
        text, _ = harness.greedy_with_ids(model, tokenizer, variants(question)[arm])
        hit = 1 if exact_match(text, reference) else 0
        correct += hit
        per_task.setdefault(task, []).append(hit)
        answers.append({"arm": arm, "task": task, "question": variants(question)[arm],
                        "answer": text.strip(), "reference": reference, "correct": hit})
    return {"questions": len(questions), "correct": correct,
            "accuracy": correct / len(questions) if questions else 0.0,
            "by_task": {task: {"questions": len(hits), "correct": sum(hits),
                               "accuracy": sum(hits) / len(hits)}
                        for task, hits in per_task.items()},
            "answers": answers}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--out", default="/tmp/ultron-prompt-robustness")
    parser.add_argument("--recorded", type=float, default=0.915,
                        help="the control accuracy this harness must reproduce")

    args = parser.parse_args(argv)

    directory = Path(args.checkpoint)
    model, tokenizer = harness.load_model(directory)
    held = harness.held_out_sets(directory / "metrics.json")
    questions = [(task, question, reference)
                 for task, items in held.items() for question, reference in items]

    started = time.monotonic()
    report: dict[str, object] = {"checkpoint": str(directory), "arms": {}}
    try:
        for arm in ARMS:
            report["arms"][arm] = run_arm(model, tokenizer, questions, arm)
    except PromptError as error:
        print(f"cannot build the arms: {error}")
        return 2
    elapsed = time.monotonic() - started

    control = report["arms"]["control"]["accuracy"]
    # Compared at the precision the recorded number was published at: 390/426 and 0.915 are
    # the same claim, and a harness that calls them different never prints anything.
    reproduces = round(control, 3) == round(args.recorded, 3)
    report["control_reproduces"] = reproduces
    report["recorded_control"] = args.recorded
    report["seconds"] = round(elapsed, 2)

    print(f"{'arm':<12}{'questions':>10}{'correct':>9}{'accuracy':>10}{'vs control':>12}")
    for arm in ARMS:
        row = report["arms"][arm]
        print(f"{arm:<12}{row['questions']:>10}{row['correct']:>9}{row['accuracy']:>10.3f}"
              f"{row['accuracy'] - control:>+12.3f}")
    print(f"\ncontrol {control:.3f} against recorded {args.recorded:.3f}: "
          f"{'reproduces' if reproduces else 'DOES NOT REPRODUCE - the table is not printable'}")

    for task in sorted(held):
        cells = "  ".join(f"{arm} {report['arms'][arm]['by_task'][task]['accuracy']:.2f}"
                          for arm in ARMS if task in report["arms"][arm]["by_task"])
        print(f"  {task:<10}{cells}")
    print(f"four arms over {len(questions)} questions in {elapsed:.1f}s")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0 if reproduces else 1


if __name__ == "__main__":
    raise SystemExit(main())
