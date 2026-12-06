"""Train Ultron on grade-12 mathematics and grade it, topic by topic.

Ten topics, every answer an integer, every held-out item a prompt the model never saw. The
report is per topic because an average over a corpus where eight topics are easy hides the
two that are not - and the point of a grade-12 curriculum is which parts of it a model can
actually do.

    python3 tools/grade12_bench.py --per-topic 120 --steps 6000 --out /tmp/ultron-grade12
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from ultron_core.bpe import BPETokenizer, train_bpe  # noqa: E402
from ultron_core.grade12_math import TOPICS, capacity, split  # noqa: E402
from ultron_core.lm import LMConfig, UltronLM  # noqa: E402
from ultron_core.pretrain import TrainConfig, Trainer  # noqa: E402
from ultron_core.sft import ChatFormat, build_windows, evaluate_answers  # noqa: E402

CHAT = ChatFormat()


def corpus(args) -> tuple[dict[str, list], dict[str, list]]:
    train, held = {}, {}
    for name in TOPICS:
        count = min(args.per_topic, capacity(name))
        held_out = min(args.held_out, max(2, count // 5))
        train[name], held[name] = split(name, count=count, held_out=held_out, seed=args.seed)
    return train, held


def score(model, tokenizer, items) -> float:
    result = evaluate_answers(model, tokenizer, items, CHAT, max_new_tokens=8)
    return result["accuracy"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-topic", type=int, default=120)
    parser.add_argument("--held-out", type=int, default=20)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--vocab", type=int, default=320)
    parser.add_argument("--context", type=int, default=48)
    parser.add_argument("--checkpoint", default=None,
                        help="fine-tune this checkpoint instead of training from scratch")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default="/tmp/ultron-grade12")
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, held = corpus(args)

    if args.checkpoint:
        directory = Path(args.checkpoint)
        tokenizer = BPETokenizer.load(directory / "tokenizer.json")
        payload = torch.load(directory / "checkpoint.pt", map_location="cpu",
                             weights_only=False)
        model = UltronLM(LMConfig(**payload["lm_config"]))
        model.load_state_dict(payload["model"])
    else:
        text = " ".join(example.prompt + " " + example.answer
                        for items in train.values() for example in items)
        tokenizer = train_bpe(text + " " + text, vocab_size=args.vocab,
                              specials=CHAT.specials())
        model = UltronLM(LMConfig(vocab_size=args.vocab, context=args.context,
                                  hidden_size=args.hidden, num_layers=args.layers,
                                  num_heads=args.heads, num_kv_heads=1), seed=args.seed)

    before = {name: score(model, tokenizer, items) for name, items in held.items()}

    examples = [example for items in train.values() for example in items]
    random.Random(args.seed).shuffle(examples)
    model.train()
    started = time.monotonic()
    history = Trainer(model, TrainConfig(
        steps=args.steps, batch_size=args.batch_size, learning_rate=args.learning_rate,
        warmup_steps=max(1, args.steps // 20), weight_decay=0.0,
        log_every=max(1, args.steps // 4), threads=args.threads, seed=args.seed),
        build_windows(tokenizer, examples, model.config.context, CHAT)).run()
    seconds = time.monotonic() - started
    model.eval()

    after = {name: score(model, tokenizer, items) for name, items in held.items()}
    overall = sum(after.values()) / len(after)
    print(f"{'topic':15} {'before':>7} {'after':>7}  held out")
    print("-" * 42)
    for name in TOPICS:
        print(f"{name:15} {before[name]:>7.3f} {after[name]:>7.3f}  {len(held[name]):>3}")
    print("-" * 42)
    print(f"{'mean':15} {sum(before.values()) / len(before):>7.3f} {overall:>7.3f}")
    print(f"{args.steps} steps in {seconds:.0f}s, loss {history.last_loss:.3f}")

    (out / "metrics.json").write_text(json.dumps({
        "per_topic": args.per_topic, "steps": args.steps, "seconds": round(seconds, 1),
        "loss": history.last_loss, "model": model.config.__dict__,
        "before": before, "after": after, "mean_before": sum(before.values()) / len(before),
        "mean_after": overall,
        "held_out": {name: len(items) for name, items in held.items()},
    }, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
