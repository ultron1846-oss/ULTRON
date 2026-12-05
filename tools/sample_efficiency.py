"""Does showing the working buy sample efficiency?

Generation 7's criterion: accuracy at 10% of the data. The same 10,000 two-step
expressions are taught two ways - the result alone, or the working then the result - and
each way is trained at a fraction of the data with the number of steps held fixed. If the
scratchpad is process supervision rather than an extra format, it should reach with a tenth
of the data what the direct style needs all of it for.

Everything else is held identical: the tokenizer is built once per style from the full
training corpus and reused across fractions, the split is the same, the seed is the same,
and the 10% subset is a prefix of the 100% subset rather than an independent draw.

    python3 tools/sample_efficiency.py --steps 2000 --fractions 0.1,1.0
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.arithmetic_tasks import (  # noqa: E402
    examples as task_examples,
    final_integer,
    split,
)
from ultron_core.bpe import train_bpe  # noqa: E402
from ultron_core.lm import LMConfig, UltronLM, suggest_head_count  # noqa: E402
from ultron_core.pretrain import TrainConfig, Trainer, loss_improvement  # noqa: E402
from ultron_core.sft import ChatFormat, build_windows, evaluate_answers  # noqa: E402

STYLES = {"direct": "two-step", "scratchpad": "two-step-scratch"}
FACT = re.compile(r"(-?\d+)\s*([+*])\s*(-?\d+)\s*=\s*(-?\d+)")


def subset(items: list, fraction: float, seed: int) -> list:
    """A nested subset: every smaller draw is contained in the larger one.

    The draw is the first *k* items of the split's own deterministic permutation, returned
    in corpus order. So the 10% training set is a subset of the 100% one rather than an
    independent sample that could be easier by luck - but it is not a prefix of the
    returned list, and a test says so.
    """
    if not 0 < fraction <= 1:
        raise SystemExit(f"fraction {fraction} must be in (0, 1]")
    take = max(1, round(fraction * len(items)))
    # Holding out the complement leaves exactly the first ``take`` items of the same
    # deterministic permutation, so the 10% draw is a prefix of the 100% one.
    train, _ = split(items, len(items) - take, seed)
    return train


def working_facts(text: str) -> set[tuple[int, str, int, int]]:
    return {(int(a), op, int(b), int(result)) for a, op, b, result in FACT.findall(text)}


def train_one(style: str, fraction: float, *, steps: int, args, tokenizer, chat,
              train_all: list, validation: list) -> dict:
    chosen = subset(train_all, fraction, args.seed)
    windows = build_windows(tokenizer, chosen, args.context, chat)
    heads = suggest_head_count(args.hidden)
    config = LMConfig(vocab_size=tokenizer.vocab_size, hidden_size=args.hidden,
                      num_layers=args.layers, num_heads=heads,
                      num_kv_heads=max(1, heads // 4), context=args.context)
    model = UltronLM(config, seed=args.seed)
    started = time.monotonic()
    trainer = Trainer(model,
                      TrainConfig(steps=steps, batch_size=args.batch_size,
                                  learning_rate=args.learning_rate,
                                  warmup_steps=max(1, steps // 20), weight_decay=0.0,
                                  log_every=max(1, steps // 10), threads=args.threads,
                                  seed=args.seed),
                      windows)
    history = trainer.run()
    result = evaluate_answers(model, tokenizer, validation, chat,
                              max_new_tokens=args.max_new_tokens,
                              answer_extractor=final_integer)
    if style == "scratchpad":
        # Score the working itself: every "a + b = c" and "c * d = e" the task requires.
        exact = 0
        for row, item in zip(result["rows"], validation):
            required = set()
            numbers = [int(x) for x in re.findall(r"-?\d+", item.prompt)]
            a, b, c, d = numbers[:4]
            required = {(a, "+", b, a + b), (c, "+", d, c + d),
                        (a + b, "*", c + d, (a + b) * (c + d))}
            exact += working_facts(str(row["prediction"])) >= required
        result["working_correct"] = exact
    return {
        "style": style, "fraction": fraction, "train_examples": len(chosen),
        "steps": steps, "tokens": history.tokens,
        "tokens_per_second": round(history.tokens_per_second, 1),
        "loss": loss_improvement(history),
        "accuracy": result["accuracy"],
        "correct": result["correct"], "total": len(validation),
        "working_correct": result.get("working_correct"),
        "seconds": round(time.monotonic() - started, 1),
        "sample": result["rows"][0]["prediction"] if result["rows"] else "",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--fractions", default="0.1,1.0")
    parser.add_argument("--styles", default="direct,scratchpad")
    parser.add_argument("--held-out", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=320)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="/tmp/ultron-sample-efficiency")
    args = parser.parse_args(argv)

    chat = ChatFormat()
    fractions = [float(value) for value in args.fractions.split(",") if value.strip()]
    styles = [value.strip() for value in args.styles.split(",") if value.strip()]
    unknown = [style for style in styles if style not in STYLES]
    if unknown:
        raise SystemExit(f"unknown style(s) {unknown}; choose from {sorted(STYLES)}")

    report: dict[str, object] = {"steps": args.steps, "fractions": fractions,
                                 "held_out": args.held_out, "runs": []}
    for style in styles:
        task = STYLES[style]
        items = task_examples(task)
        train_all, validation = split(items, args.held_out, args.seed)
        corpus = "".join(chat.prompt_text(item) + chat.answer_text(item) for item in train_all)
        tokenizer = train_bpe(corpus, vocab_size=args.vocab, specials=chat.specials())
        for fraction in fractions:
            run = train_one(style, fraction, steps=args.steps, args=args,
                            tokenizer=tokenizer, chat=chat, train_all=train_all,
                            validation=validation)
            report["runs"].append(run)
            working = (f" working {run['working_correct']}/{run['total']}"
                       if run["working_correct"] is not None else "")
            print(f"{style:<11} {fraction:>5.0%} of {run['train_examples']:>5} examples  "
                  f"acc {run['accuracy']:.3f} ({run['correct']}/{run['total']}){working}  "
                  f"{run['seconds']}s")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
