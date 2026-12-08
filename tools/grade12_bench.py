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
from ultron_core.arithmetic_tasks import final_integer  # noqa: E402
from ultron_core.size_ladder import RUNGS  # noqa: E402
from ultron_core.grade12_math import (  # noqa: E402
    TOPICS,
    capacity,
    context_report,
    split,
    transfer_summary,
)
from ultron_core.lm import LMConfig, UltronLM  # noqa: E402
from ultron_core.pretrain import TrainConfig, Trainer  # noqa: E402
from ultron_core.sft import (  # noqa: E402
    ChatFormat,
    InstructionExample,
    build_windows,
    evaluate_answers,
)

CHAT = ChatFormat()


def load_held_out_arithmetic(directory: Path) -> list[InstructionExample]:
    """Load withheld arithmetic questions saved alongside a checkpoint, if present."""
    metrics_path = directory / "metrics.json"
    if not metrics_path.is_file():
        return []
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    held = payload.get("held_out_by_task")
    if not isinstance(held, dict):
        return []
    items: list[InstructionExample] = []
    for rows in held.values():
        for row in rows:
            items.append(InstructionExample(prompt=row["prompt"], answer=row["answer"]))
    return items


def score_arithmetic(model, tokenizer, items: list[InstructionExample]) -> dict[str, object]:
    """Greedy exact match on withheld arithmetic, using the 6-token budget from sft_demo."""
    result = evaluate_answers(model, tokenizer, items, CHAT, max_new_tokens=6)
    return {
        "examples": result["examples"],
        "correct": result["correct"],
        "accuracy": result["accuracy"],
    }


def shape_for(rung: str | None, hidden: int, layers: int, heads: int) -> tuple[int, int, int]:
    """Resolve a Generation 19 ladder rung, so capacity trials are comparable across runs."""
    if rung is None:
        return hidden, layers, heads
    match = next((item for item in RUNGS if item.name == rung), None)
    if match is None:
        raise SystemExit(f"unknown rung {rung!r}; choose from {[r.name for r in RUNGS]}")
    if (hidden, layers, heads) != (128, 4, 4):
        raise SystemExit("--rung and --hidden/--layers/--heads are mutually exclusive")
    return match.hidden_size, match.num_layers, match.num_heads


def corpus(args) -> tuple[dict[str, list], dict[str, list]]:
    train, held = {}, {}
    for name in TOPICS:
        count = min(args.per_topic, capacity(name))
        held_out = min(args.held_out, max(2, count // 5))
        train[name], held[name] = split(name, count=count, held_out=held_out,
                                        seed=args.seed, scratch=args.scratchpad)
    return train, held


def score(model, tokenizer, items, scratchpad: bool = False) -> float:
    result = evaluate_answers(model, tokenizer, items, CHAT,
                              max_new_tokens=24 if scratchpad else 8,
                              answer_extractor=final_integer if scratchpad else None)
    return result["accuracy"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-topic", type=int, default=120)
    parser.add_argument("--held-out", type=int, default=20)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--rung", default=None,
                        help="ladder rung from Generation 19: 796k, 5.7M or 27.7M")
    parser.add_argument("--scratchpad", action="store_true",
                        help="supervise the worked line, not just the final answer")
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--vocab", type=int, default=320)
    parser.add_argument("--context", type=int, default=48)
    parser.add_argument("--checkpoint", default=None,
                        help="fine-tune this checkpoint instead of training from scratch")
    parser.add_argument("--baseline-json", default=None,
                        help="optional metrics.json to compare per-topic after scores against")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default="/tmp/ultron-grade12")
    args = parser.parse_args(argv)

    hidden, layers, heads = shape_for(args.rung, args.hidden, args.layers, args.heads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, held = corpus(args)
    arithmetic_items: list[InstructionExample] = []

    if args.checkpoint:
        directory = Path(args.checkpoint)
        tokenizer = BPETokenizer.load(directory / "tokenizer.json")
        payload = torch.load(directory / "checkpoint.pt", map_location="cpu",
                             weights_only=False)
        model = UltronLM(LMConfig(**payload["lm_config"]))
        model.load_state_dict(payload["model"])
        arithmetic_items = load_held_out_arithmetic(directory)
    else:
        text = " ".join(example.prompt + " " + example.answer
                        for items in train.values() for example in items)
        tokenizer = train_bpe(text + " " + text, vocab_size=args.vocab,
                              specials=CHAT.specials())
        model = UltronLM(LMConfig(vocab_size=args.vocab, context=args.context,
                                  hidden_size=hidden, num_layers=layers,
                                  num_heads=heads, num_kv_heads=1), seed=args.seed)

    all_items = [e for items in train.values() for e in items] + [
        e for items in held.values() for e in items
    ]
    ctx = context_report(all_items, tokenizer, model.config.context, CHAT)
    if not ctx["fits_all"]:
        raise SystemExit(
            f"{ctx['over_context']} grade-12 items exceed context {model.config.context} "
            f"(max {ctx['max_total_tokens']} tokens)"
        )

    before = {name: score(model, tokenizer, items, args.scratchpad)
              for name, items in held.items()}
    arithmetic_before = (
        score_arithmetic(model, tokenizer, arithmetic_items) if arithmetic_items else None
    )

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

    after = {name: score(model, tokenizer, items, args.scratchpad)
             for name, items in held.items()}
    baseline_after = None
    if args.baseline_json:
        baseline_after = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))["after"]
    summary = transfer_summary(before, after, baseline=baseline_after)
    overall = summary["mean_after"]
    arithmetic_report = None
    if arithmetic_before is not None:
        arithmetic_after = score_arithmetic(model, tokenizer, arithmetic_items)
        base_acc = arithmetic_before["accuracy"]
        arithmetic_report = {
            "before": arithmetic_before,
            "after": arithmetic_after,
            "retention": arithmetic_after["accuracy"] / base_acc if base_acc > 0 else 0.0,
        }

    header = f"{'topic':15} {'before':>7} {'after':>7}  held out"
    if baseline_after is not None:
        header += f"  {'vs base':>7}"
    print(header)
    print("-" * len(header))
    for name in TOPICS:
        line = f"{name:15} {before[name]:>7.3f} {after[name]:>7.3f}  {len(held[name]):>3}"
        if baseline_after is not None:
            line += f"  {summary['vs_baseline'][name]:>+7.3f}"
        print(line)
    print("-" * len(header))
    print(f"{'mean':15} {summary['mean_before']:>7.3f} {overall:>7.3f}")
    print(f"{'computed (9)':15} {'':>7} {summary['computed_mean_after']:>7.3f}")
    print(f"context max {ctx['max_total_tokens']}/{ctx['context']} tokens "
          f"(mean prompt {ctx['mean_prompt_tokens']:.1f})")
    if arithmetic_report is not None:
        ab = arithmetic_report["before"]["accuracy"]
        aa = arithmetic_report["after"]["accuracy"]
        print(f"arithmetic retention: {ab:.3f} -> {aa:.3f} "
              f"({arithmetic_report['retention']:.1%}, "
              f"{arithmetic_report['after']['correct']}/{arithmetic_report['after']['examples']})")
    print(f"{args.steps} steps in {seconds:.0f}s, loss {history.last_loss:.3f}")

    payload_out = {
        "checkpoint": args.checkpoint,
        "learning_rate": args.learning_rate,
        "per_topic": args.per_topic,
        "train_examples": len(examples),
        "steps": args.steps,
        "seconds": round(seconds, 1),
        "loss": history.last_loss,
        "model": model.config.__dict__,
        "context_report": ctx,
        "before": before,
        "after": after,
        "deltas": summary["deltas"],
        "mean_before": summary["mean_before"],
        "mean_after": overall,
        "copyable_mean_after": summary["copyable_mean_after"],
        "computed_mean_after": summary["computed_mean_after"],
        "held_out": {name: len(items) for name, items in held.items()},
        "arithmetic": arithmetic_report,
    }
    if baseline_after is not None:
        payload_out["vs_baseline"] = summary["vs_baseline"]
    (out / "metrics.json").write_text(json.dumps(payload_out, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
