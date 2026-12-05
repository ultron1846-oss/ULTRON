"""Does a carry-chain scratchpad transfer to sums it was never taught?

`docs/INTERMEDIATE_STEPS.md` ended with the honest failure: a scratchpad taught on
`(a+b)*(c+d)` reproduced the *format* of the working on unseen two-digit operands while the
arithmetic inside it was wrong. The generation-8 question is whether a scratchpad whose
middle step is *required* - the tens column needs the carry from the units column - behaves
any differently.

Two styles are trained on the same 3,645 two-digit carrying sums:

* **direct** - the question, then the total;
* **carry** - the units column, the carry, the tens column, the total:
  ``7+5=12 c1; 4+8+1=13; 132``.

Then both are evaluated on three sets:

* **in distribution** - withheld carrying pairs;
* **unseen condition** - two-digit pairs that do *not* carry, a transcript shape that
  never appears in training (the working has no ``c1`` and the tens column has no ``+1``);
* **unseen shape** - three-digit operands, which need three columns where two were taught.

    python3 tools/carry_eval.py --steps 2000
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.arithmetic_tasks import (  # noqa: E402
    carry_working,
    examples as task_examples,
    final_integer,
    split,
)
from ultron_core.bpe import train_bpe  # noqa: E402
from ultron_core.lm import LMConfig, UltronLM, suggest_head_count  # noqa: E402
from ultron_core.pretrain import TrainConfig, Trainer, loss_improvement  # noqa: E402
from ultron_core.sft import (  # noqa: E402
    ChatFormat,
    InstructionExample,
    build_windows,
    evaluate_answers,
)

STYLES = {"direct": "carry", "carry": "carry-scratch"}


def odd_sets(held_out: int, seed: int) -> dict[str, list[InstructionExample]]:
    """Three evaluation sets: withheld, non-carrying, and three-digit."""
    carrying = task_examples("carry-scratch")
    _, withheld = split(carrying, held_out, seed)
    no_carry = [InstructionExample(f"What is {left} + {right}?", carry_working(left, right))
                for left in range(10, 100) for right in range(10, 100)
                if left % 10 + right % 10 < 10]
    generator = random.Random(seed)
    no_carry = generator.sample(no_carry, min(200, len(no_carry)))
    three_digit = [InstructionExample(f"What is {left} + {right}?", str(left + right))
                   for left, right in ((generator.randint(100, 999),
                                        generator.randint(100, 999)) for _ in range(200))]
    return {"in-distribution": withheld, "no-carry": no_carry, "three-digit": three_digit}


def transcript_facts(text: str) -> list[tuple[int, str, int, int]]:
    return [(int(a), op, int(b), int(r))
            for a, op, b, r in re.findall(r"(-?\d+)([+*])(-?\d+)=(-?\d+)", text)]


def train(style: str, *, steps: int, args, chat: ChatFormat,
          train_items: list[InstructionExample]):
    corpus = "".join(chat.prompt_text(item) + chat.answer_text(item) for item in train_items)
    tokenizer = train_bpe(corpus, vocab_size=args.vocab, specials=chat.specials())
    windows = build_windows(tokenizer, train_items, args.context, chat)
    heads = suggest_head_count(args.hidden)
    config = LMConfig(vocab_size=tokenizer.vocab_size, hidden_size=args.hidden,
                      num_layers=args.layers, num_heads=heads,
                      num_kv_heads=max(1, heads // 4), context=args.context)
    model = UltronLM(config, seed=args.seed)
    started = time.monotonic()
    trainer = Trainer(model, TrainConfig(steps=steps, batch_size=args.batch_size,
                                         learning_rate=args.learning_rate,
                                         warmup_steps=max(1, steps // 20), weight_decay=0.0,
                                         log_every=max(1, steps // 5), threads=args.threads,
                                         seed=args.seed), windows)
    history = trainer.run()
    return model, tokenizer, history, time.monotonic() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--held-out", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=320)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="/tmp/ultron-carry")
    args = parser.parse_args(argv)

    chat = ChatFormat()
    sets = odd_sets(args.held_out, args.seed)
    report: dict[str, object] = {"steps": args.steps, "sets": {name: len(items)
                                                               for name, items in sets.items()},
                                 "arms": {}}
    for style, task in STYLES.items():
        items = task_examples(task)
        train_items, _ = split(items, args.held_out, args.seed)
        model, tokenizer, history, seconds = train(style, steps=args.steps, args=args,
                                                   chat=chat, train_items=train_items)
        arm: dict[str, object] = {
            "parameters": model.parameter_count(), "train_examples": len(train_items),
            "loss": loss_improvement(history), "seconds": round(seconds, 1), "sets": {}}
        for name, evaluation in sets.items():
            # Three-digit prompts answer with a bare number; the two-digit sets are taught
            # the working, so scoring the final integer applies to every set equally.
            result = evaluate_answers(model, tokenizer, evaluation, chat,
                                      max_new_tokens=args.max_new_tokens,
                                      answer_extractor=final_integer)
            entry = {"accuracy": result["accuracy"], "correct": result["correct"],
                     "total": len(evaluation),
                     "sample": result["rows"][0]["prediction"] if result["rows"] else "",
                     "expected": evaluation[0].answer}
            if style == "carry" and name != "three-digit":
                entry["working_correct"] = sum(
                    1 for row, item in zip(result["rows"], evaluation)
                    if set(transcript_facts(str(row["prediction"])))
                    >= set(transcript_facts(item.answer)))
            arm["sets"][name] = entry
            print(f"{style:<7} {name:<16} {result['accuracy']:.3f} "
                  f"({result['correct']}/{len(evaluation)})")
        report["arms"][style] = arm

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
