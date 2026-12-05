"""Teach a tiny model to answer single-digit sums, and measure whether it did.

This is the smallest honest demonstration of supervised fine-tuning: 100 addition
questions with the answer pairs split so that the held-out ones are *unseen sums*, not
unseen wordings. A model that scores well on the held-out set has learned the mapping
from digits to the sum, not memorised the string.

The point is not that a 0.5M-parameter model can add single digits. It is that the SFT
machinery - chat format, prompt masking, answer-only loss, exact-match evaluation - is
wired to a real model and produces a real number, before and after training.

    python3 tools/sft_demo.py --steps 400 --out /tmp/ultron-sft
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.bpe import train_bpe  # noqa: E402
from ultron_core.pretrain import TrainConfig, Trainer, loss_improvement  # noqa: E402
from ultron_core.arithmetic_tasks import TASKS, final_integer, split_tasks  # noqa: E402
from ultron_core.lm import LMConfig, UltronLM, suggest_head_count  # noqa: E402
from ultron_core.sft import (  # noqa: E402
    ChatFormat,
    build_windows,
    evaluate_answers,
)

def score_tasks(model, tokenizer, validation: dict, chat, *, max_new_tokens: int = 6,
                extractor=None) -> dict:
    """Accuracy per task, plus the count-weighted overall figure."""
    by_task = {name: evaluate_answers(model, tokenizer, items, chat,
                                      max_new_tokens=max_new_tokens,
                                      answer_extractor=extractor)
               for name, items in validation.items() if items}
    correct = sum(result["correct"] for result in by_task.values())
    total = sum(len(items) for items in validation.values())
    return {"by_task": by_task,
            "overall": {"correct": correct, "total": total,
                        "accuracy": correct / total if total else 0.0}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Supervised fine-tuning demo")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--context", type=int, default=48)
    parser.add_argument("--vocab", type=int, default=320)
    parser.add_argument("--heads", type=int, default=None,
                        help="attention heads; derived from the width when omitted")
    parser.add_argument("--kv-heads", type=int, default=None,
                        help="key/value heads; a quarter of the query heads when omitted")
    parser.add_argument("--intermediate-size", type=int, default=None,
                        help="MLP width; the 8/3 rule when omitted")
    parser.add_argument("--rope-base", type=float, default=10_000.0)
    parser.add_argument("--max-new-tokens", type=int, default=6,
                        help="generation budget at evaluation; a scratchpad needs more")
    parser.add_argument("--score-by", choices=("exact", "final"), default="exact",
                        help="score the whole answer, or only its final number")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--held-out", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tasks", default="single",
                        help="comma-separated tasks from ultron_core.arithmetic_tasks: "
                             "single, no-carry, double, triple")
    parser.add_argument("--task", default=None,
                        help="deprecated alias for --tasks with a single name")
    parser.add_argument("--out", default="/tmp/ultron-sft")
    args = parser.parse_args(argv)

    chat = ChatFormat()
    names = [name.strip() for name in (args.task or args.tasks).split(",") if name.strip()]
    unknown = [name for name in names if name not in TASKS]
    if not names or unknown:
        raise SystemExit(f"unknown task(s) {unknown or names}; choose from {sorted(TASKS)}")
    description = ", ".join(TASKS[name].description for name in names)
    # One split across every task, so a question withheld for one shape is absent
    # from the training set of all of them.
    train, validation = split_tasks(names, args.held_out, args.seed)
    corpus = "".join(chat.prompt_text(pair) + chat.answer_text(pair) for pair in train)
    tokenizer = train_bpe(corpus, vocab_size=args.vocab, specials=chat.specials())

    windows = build_windows(tokenizer, train, args.context, chat)
    heads = args.heads if args.heads is not None else suggest_head_count(args.hidden)
    kv_heads = args.kv_heads if args.kv_heads is not None else max(1, heads // 4)
    config = LMConfig(vocab_size=tokenizer.vocab_size, hidden_size=args.hidden,
                      num_layers=args.layers, num_heads=heads, num_kv_heads=kv_heads,
                      intermediate_size=args.intermediate_size,
                      context=args.context, rope_base=args.rope_base)
    model = UltronLM(config, seed=args.seed)
    extractor = final_integer if args.score_by == "final" else None
    before = score_tasks(model, tokenizer, validation, chat,
                         max_new_tokens=args.max_new_tokens, extractor=extractor)

    trainer = Trainer(
        model,
        TrainConfig(steps=args.steps, batch_size=args.batch_size,
                    learning_rate=args.lr, warmup_steps=max(1, args.steps // 20),
                    weight_decay=0.0, log_every=max(1, args.steps // 10),
                    threads=args.threads, seed=args.seed),
        windows,
    )
    history = trainer.run()
    after = score_tasks(model, tokenizer, validation, chat,
                        max_new_tokens=args.max_new_tokens, extractor=extractor)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save(out / "tokenizer.json")
    checkpoint = trainer.save(out / "checkpoint.pt")
    metrics = {
        "task": f"{description}, answers held out by question",
        "tasks": names,
        "task_key": names[0] if len(names) == 1 else None,
        "train_examples": len(train),
        "held_out_examples": sum(len(items) for items in validation.values()),
        # Exactly which examples were withheld, per task, so an evaluation can score only
        # those instead of sampling pairs that may have been trained on.
        "held_out_by_task": {name: [{"prompt": item.prompt, "answer": item.answer}
                                    for item in items]
                             for name, items in validation.items()},
        "windows": len(windows),
        "answer_tokens": int(windows.tokens),
        "model": model.parameter_report(),
        "lm_config": {"vocab_size": config.vocab_size, "hidden_size": config.hidden_size,
                      "num_layers": config.num_layers, "num_heads": config.num_heads,
                      "num_kv_heads": config.num_kv_heads,
                      "intermediate_size": config.intermediate_size,
                      "context": config.context, "rope_base": config.rope_base},
        "steps": args.steps,
        "tokens": history.tokens,
        "tokens_per_second": history.tokens_per_second,
        "loss": {"first": history.first_loss, "last": history.last_loss,
                 "improvement": loss_improvement(history)},
        "accuracy_before": before["overall"]["accuracy"],
        "accuracy_after": after["overall"]["accuracy"],
        "accuracy_by_task": {name: after["by_task"][name]["accuracy"] for name in names},
        "correct_before": before["overall"]["correct"],
        "correct_after": after["overall"]["correct"],
        "held_out_by_task_size": {name: len(items) for name, items in validation.items()},
        "sample_rows": {name: after["by_task"][name]["rows"][:3] for name in names},
        "checkpoint": str(checkpoint),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({key: metrics[key] for key in
                      ("train_examples", "held_out_examples", "model", "tokens",
                       "tokens_per_second", "loss", "accuracy_before", "accuracy_after",
                       "accuracy_by_task")},
                     indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
