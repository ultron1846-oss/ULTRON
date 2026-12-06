"""Speculative decoding on a real checkpoint: how many tokens a verification pass buys.

Two drafters, one target, all 426 withheld questions. Every arm must return the *same*
answers as plain greedy decoding - a speculation speedup that changes the output is a
different model with a better press release - so equality is a gate, not a footnote.

    python3 tools/speculative_bench.py --target /tmp/ultron-mixed --draft /tmp/ultron-draft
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
from ultron_core.drafters import ModelDrafter, PromptLookupDrafter  # noqa: E402


def run(model, tokenizer, questions, k: int, drafter_factory=None) -> dict[str, object]:
    stats = {"rounds": 0, "proposed": 0, "accepted": 0, "forwards": 0}
    produced = []
    started = time.monotonic()
    for _, question, _ in questions:
        prompt = harness.encode_prompt(tokenizer, question)
        budget = min(6, model.config.context - len(prompt))
        if drafter_factory is None:
            tokens = model.generate(prompt, max_new_tokens=budget,
                                    eos_token_id=tokenizer.special_id(harness.CHAT.end_tag))
        else:
            tokens = model.generate_speculative(
                prompt, drafter_factory(), k=k, max_new_tokens=budget,
                eos_token_id=tokenizer.special_id(harness.CHAT.end_tag), stats=stats)
        produced.append(tokens)
    elapsed = time.monotonic() - started
    return {"tokens": sum(len(row) for row in produced), "seconds": round(elapsed, 3),
            "answers": produced, "stats": stats}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", default="/tmp/ultron-mixed")
    parser.add_argument("--draft", default="/tmp/ultron-draft")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--questions", type=int, default=0, help="0 means all of them")
    parser.add_argument("--out", default="/tmp/ultron-speculative")
    args = parser.parse_args(argv)

    directory = Path(args.target)
    model, tokenizer = harness.load_model(directory)
    held = harness.held_out_sets(directory / "metrics.json")
    questions = [(task, question, reference)
                 for task, items in held.items() for question, reference in items]
    if args.questions:
        questions = questions[:args.questions]

    draft = None
    draft_path = Path(args.draft)
    if (draft_path / "checkpoint.pt").exists():
        draft_model, _ = harness.load_model(draft_path)
        draft = ModelDrafter(draft_model)

    baseline = run(model, tokenizer, questions, args.k)
    arms: dict[str, dict] = {"greedy": baseline}
    if draft is not None:
        arms["draft-model"] = run(model, tokenizer, questions, args.k, lambda: draft)
    arms["prompt-lookup"] = run(model, tokenizer, questions, args.k,
                                lambda: PromptLookupDrafter(max_ngram=3))

    report = {"target": str(directory), "draft": str(draft_path), "k": args.k,
              "questions": len(questions), "arms": {}}
    for name, result in arms.items():
        stats = result["stats"]
        identical = sum(1 for a, b in zip(result["answers"], baseline["answers"]) if a == b)
        rounds = stats["rounds"] or 1
        report["arms"][name] = {
            "seconds": result["seconds"],
            "tokens_per_second": round(result["tokens"] / result["seconds"], 1),
            "speedup": round(baseline["seconds"] / result["seconds"], 3),
            "identical_answers": identical,
            "rounds": stats["rounds"], "proposed": stats["proposed"],
            "accepted": stats["accepted"],
            "accepted_per_round": round(stats["accepted"] / rounds, 3),
            "acceptance_rate": round(stats["accepted"] / stats["proposed"], 3)
            if stats["proposed"] else None,
        }

    print(f"{'arm':<15}{'tok/s':>9}{'speedup':>9}{'acc/round':>11}{'accept':>8}{'same':>8}")
    for name, row in report["arms"].items():
        accept = f"{row['acceptance_rate']:.3f}" if row["acceptance_rate"] is not None else "  -"
        print(f"{name:<15}{row['tokens_per_second']:>9.0f}{row['speedup']:>9.2f}"
              f"{row['accepted_per_round']:>11.3f}{accept:>8}"
              f"{row['identical_answers']:>8}")
    print(f"{len(questions)} questions, k={args.k}")

    broken = [name for name, row in report["arms"].items()
              if row["identical_answers"] != len(questions)]
    if broken:
        print(f"NOT IDENTICAL: {broken}; the outputs are a different model's")
        return 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
