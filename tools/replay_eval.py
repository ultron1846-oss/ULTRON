"""Sequential training, with and without replay: does the earlier task survive?

Train on task A, then on task B. Measured immediately after A and again after B, so the
drop is forgetting rather than a failure to learn A in the first place. Two arms differ in
one thing only: whether a quarter of the B batches were drawn from A.

The acceptance criterion for this generation is that sequential training keeps at least
95% of the earlier task.

    python3 tools/replay_eval.py --a triple --b two-step --steps-a 1200 --steps-b 2000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.arithmetic_tasks import examples as task_examples, final_integer, split  # noqa: E402
from ultron_core.bpe import train_bpe  # noqa: E402
from ultron_core.lm import LMConfig, UltronLM, suggest_head_count  # noqa: E402
from ultron_core.pretrain import TrainConfig, Trainer  # noqa: E402
from ultron_core.sft import ChatFormat, build_windows, evaluate_answers  # noqa: E402


def interleave(primary: list, replay: list, fraction: float) -> list:
    """Put a replay example in every ``1 / fraction``-th slot, in a fixed order."""
    if not replay or fraction <= 0:
        return list(primary)
    step = max(1, round(1 / fraction))
    mixed = []
    for index, item in enumerate(primary):
        mixed.append(item)
        if index % step == step - 1:
            mixed.append(replay[(index // step) % len(replay)])
    return mixed


def accuracy(model, tokenizer, chat, items, max_new_tokens: int) -> float:
    result = evaluate_answers(model, tokenizer, items, chat,
                              max_new_tokens=max_new_tokens, answer_extractor=final_integer)
    return result["accuracy"]


def train(model, tokenizer, chat, items, *, steps: int, args, seed: int):
    windows = build_windows(tokenizer, items, model.config.context, chat)
    trainer = Trainer(model, TrainConfig(steps=steps, batch_size=args.batch_size,
                                         learning_rate=args.learning_rate,
                                         warmup_steps=max(1, steps // 20), weight_decay=0.0,
                                         log_every=max(1, steps // 5), threads=args.threads,
                                         seed=seed), windows)
    return trainer.run()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", default="triple", help="the earlier task")
    parser.add_argument("--b", default="two-step", help="the later task")
    parser.add_argument("--steps-a", type=int, default=1200)
    parser.add_argument("--steps-b", type=int, default=2000)
    parser.add_argument("--replay", type=float, default=0.25)
    parser.add_argument("--held-out-a", type=int, default=100)
    parser.add_argument("--held-out-b", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--vocab", type=int, default=320)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="/tmp/ultron-replay")
    args = parser.parse_args(argv)

    chat = ChatFormat()
    train_a, held_a = split(task_examples(args.a), args.held_out_a, args.seed)
    train_b, held_b = split(task_examples(args.b), args.held_out_b, args.seed + 1)
    corpus = "".join(chat.prompt_text(item) + chat.answer_text(item)
                     for item in train_a + train_b)
    tokenizer = train_bpe(corpus, vocab_size=args.vocab, specials=chat.specials())

    report: dict[str, object] = {"a": args.a, "b": args.b, "steps_a": args.steps_a,
                                 "steps_b": args.steps_b, "replay": args.replay,
                                 "arms": {}}
    for arm, fraction in (("no-replay", 0.0), ("replay", args.replay)):
        started = time.monotonic()
        heads = suggest_head_count(args.hidden)
        model = UltronLM(LMConfig(vocab_size=tokenizer.vocab_size, hidden_size=args.hidden,
                                  num_layers=args.layers, num_heads=heads,
                                  num_kv_heads=max(1, heads // 4), context=64), seed=args.seed)
        train(model, tokenizer, chat, train_a, steps=args.steps_a, args=args, seed=args.seed)
        before_a, before_b = (accuracy(model, tokenizer, chat, held_a, args.max_new_tokens),
                              accuracy(model, tokenizer, chat, held_b, args.max_new_tokens))
        phase_b = interleave(train_b, train_a, fraction)
        train(model, tokenizer, chat, phase_b, steps=args.steps_b, args=args,
              seed=args.seed + 1)
        after_a, after_b = (accuracy(model, tokenizer, chat, held_a, args.max_new_tokens),
                            accuracy(model, tokenizer, chat, held_b, args.max_new_tokens))
        retention = after_a / before_a if before_a else 0.0
        report["arms"][arm] = {
            "a_before": before_a, "a_after": after_a, "retention": retention,
            "b_before": before_b, "b_after": after_b,
            "phase_b_examples": len(phase_b), "seconds": round(time.monotonic() - started, 1)}
        print(f"{arm:<10} A {before_a:.3f} -> {after_a:.3f} (retained {retention:.1%})   "
              f"B {before_b:.3f} -> {after_b:.3f}")
        del model

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
