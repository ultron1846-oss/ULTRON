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

import torch  # noqa: E402

from ultron_core.bpe import train_bpe  # noqa: E402
from ultron_core.lm import LMConfig, UltronLM  # noqa: E402
from ultron_core.pretrain import TrainConfig, Trainer, loss_improvement  # noqa: E402
from ultron_core.sft import (  # noqa: E402
    ChatFormat,
    InstructionExample,
    build_windows,
    evaluate_answers,
)


def make_pairs() -> list[InstructionExample]:
    """Every ordered sum of two digits, as a prompt/answer pair."""
    return [
        InstructionExample(f"What is {left} + {right}?", str(left + right))
        for left in range(10) for right in range(10)
    ]


def split(pairs: list[InstructionExample], held_out: int, seed: int):
    """Split by example, so a held-out question is a question never trained on."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(pairs), generator=generator).tolist()
    chosen = set(order[:held_out])
    train = [pair for index, pair in enumerate(pairs) if index not in chosen]
    validation = [pairs[index] for index in sorted(chosen)]
    return train, validation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Supervised fine-tuning demo")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--context", type=int, default=48)
    parser.add_argument("--vocab", type=int, default=320)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--held-out", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default="/tmp/ultron-sft")
    args = parser.parse_args(argv)

    chat = ChatFormat()
    train, validation = split(make_pairs(), args.held_out, args.seed)
    corpus = "".join(chat.prompt_text(pair) + chat.answer_text(pair) for pair in train)
    tokenizer = train_bpe(corpus, vocab_size=args.vocab, specials=chat.specials())

    windows = build_windows(tokenizer, train, args.context, chat)
    model = UltronLM(
        LMConfig(vocab_size=tokenizer.vocab_size, hidden_size=args.hidden,
                 num_layers=args.layers, num_heads=4, num_kv_heads=1,
                 context=args.context),
        seed=args.seed,
    )
    before = evaluate_answers(model, tokenizer, validation, chat, max_new_tokens=4)

    trainer = Trainer(
        model,
        TrainConfig(steps=args.steps, batch_size=args.batch_size,
                    learning_rate=args.lr, warmup_steps=max(1, args.steps // 20),
                    weight_decay=0.0, log_every=max(1, args.steps // 10),
                    threads=args.threads, seed=args.seed),
        windows,
    )
    history = trainer.run()
    after = evaluate_answers(model, tokenizer, validation, chat, max_new_tokens=4)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer.save(out / "tokenizer.json")
    checkpoint = trainer.save(out / "checkpoint.pt")
    metrics = {
        "task": "single-digit addition, answers held out by pair",
        "train_examples": len(train),
        "held_out_examples": len(validation),
        # Exactly which examples were withheld, so an evaluation can score only those
        # instead of sampling pairs that may have been trained on.
        "held_out_set": [{"prompt": example.prompt, "answer": example.answer}
                         for example in validation],
        "windows": len(windows),
        "answer_tokens": int(windows.tokens),
        "model": model.parameter_report(),
        "steps": args.steps,
        "tokens": history.tokens,
        "tokens_per_second": history.tokens_per_second,
        "loss": {"first": history.first_loss, "last": history.last_loss,
                 "improvement": loss_improvement(history)},
        "accuracy_before": before["accuracy"],
        "accuracy_after": after["accuracy"],
        "correct_before": before["correct"],
        "correct_after": after["correct"],
        "sample_rows": after["rows"][:10],
        "checkpoint": str(checkpoint),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({key: metrics[key] for key in
                      ("train_examples", "held_out_examples", "held_out_set", "model", "tokens",
                       "tokens_per_second", "loss", "accuracy_before", "accuracy_after")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
