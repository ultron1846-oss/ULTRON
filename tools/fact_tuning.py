"""Put Ultron's own measurements into its parameters, and check what that costs.

The facts come from `ultron_core.self_facts`: parameter counts and context lengths computed
from the presets in `config/`, and the ladder's measured step times and throughputs. They are
taught by fine-tuning a checkpoint that has already learned arithmetic, so the question is not
"can it learn" but "what does learning this do to what it already knew".

Three evaluations, deliberately different:

* seen facts in seen wordings - memorisation, and the ceiling;
* seen facts in **held-out wordings** - the same stored number asked a way it never saw;
* **held-out facts** in every wording - a number it was never told.

Plus arithmetic retention on the 426 withheld questions, with and without replay. Without a
replay arm, "it learned the facts" and "it forgot how to add" would be reported as one number.

    python3 tools/fact_tuning.py --checkpoint /tmp/ultron-mixed --steps 1500
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from test_time_eval import load_model  # noqa: E402

from ultron_core.arithmetic_tasks import examples as task_examples  # noqa: E402
from ultron_core.pretrain import TrainConfig, Trainer  # noqa: E402
from ultron_core.self_facts import (  # noqa: E402
    fact_table,
    fits,
    question,
    split_facts,
    split_wordings,
    training_examples,
    wordings,
    wordings_for,
)
from ultron_core.sft import ChatFormat, InstructionExample, build_windows, evaluate_answers  # noqa: E402

REPLAY_TASKS = ("single", "no-carry", "double", "triple")


def interleave(primary: list, replay: list, fraction: float) -> list:
    """A replay example every ``1 / fraction``-th slot, in a fixed order."""
    if not replay or fraction <= 0:
        return list(primary)
    step = max(1, round(1 / fraction))
    mixed = []
    for index, item in enumerate(primary):
        mixed.append(item)
        if index % step == step - 1:
            mixed.append(replay[(index // step) % len(replay)])
    return mixed


def score(model, tokenizer, chat, examples, max_new_tokens: int) -> dict[str, object]:
    result = evaluate_answers(model, tokenizer, examples, chat, max_new_tokens=max_new_tokens)
    return {"examples": result["examples"], "correct": result["correct"],
            "accuracy": result["accuracy"]}


def consistency(model, tokenizer, chat, facts, max_new_tokens: int) -> dict[str, object]:
    """Ask each fact in every wording it has; count facts answered the same way each time."""
    stable = 0
    rows = []
    for fact in facts:
        answers = []
        for template in wordings(fact.family):
            example = InstructionExample(prompt=question(fact, template), answer=fact.answer)
            result = evaluate_answers(model, tokenizer, [example], chat,
                                      max_new_tokens=max_new_tokens)
            answers.append(result["rows"][0]["prediction"].strip())
        stable += len(set(answers)) == 1
        rows.append({"fact": fact.key, "answers": answers})
    return {"facts": len(facts), "stable": stable,
            "rate": stable / len(facts) if facts else 0.0, "rows": rows}


def train(model, tokenizer, chat, examples, *, steps: int, args) -> dict[str, object]:
    windows = build_windows(tokenizer, examples, model.config.context, chat)
    trainer = Trainer(model, TrainConfig(
        steps=steps, batch_size=args.batch_size, learning_rate=args.learning_rate,
        warmup_steps=max(1, steps // 20), weight_decay=0.0,
        log_every=max(1, steps // 5), threads=args.threads, seed=args.seed), windows)
    history = trainer.run()
    return {"steps": steps, "windows": len(windows), "loss": history.last_loss,
            "tokens_per_second": round(history.tokens_per_second, 1)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--replay", type=float, default=0.25)
    parser.add_argument("--replay-per-task", type=int, default=40)
    parser.add_argument("--held-out-facts", type=float, default=0.25)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arms", default="no-replay,replay",
                        help="which arms to run; the replay arm is the one that is saved")
    parser.add_argument("--save", action="store_true",
                        help="write the replayed model, so the facts are in its parameters")
    parser.add_argument("--ask", default=None,
                        help="ask a trained model one question instead of training")
    parser.add_argument("--model", default=None, help="checkpoint directory for --ask")
    parser.add_argument("--out", default="/tmp/ultron-facts")
    args = parser.parse_args(argv)

    chat = ChatFormat()

    if args.ask:
        if not args.model:
            parser.error("--ask needs --model")
        model, tokenizer = load_model(Path(args.model))
        # The answer is never rendered - `prompt_text` reads only the prompt - but an
        # empty one is refused, which is the format protecting itself.
        example = InstructionExample(prompt=args.ask, answer="-")
        tokens = model.generate(tokenizer.encode(chat.prompt_text(example)),
                                max_new_tokens=args.max_new_tokens,
                                eos_token_id=tokenizer.special_id(chat.end_tag))
        print(f"{args.ask}\n  -> {tokenizer.decode(tokens, skip_special_tokens=True).strip()}")
        return 0

    model, tokenizer = load_model(Path(args.checkpoint))
    context = model.config.context

    facts = fact_table()
    train_facts, unseen_facts = split_facts(facts, args.held_out_facts, args.seed)
    seen_wordings, unseen_wordings = split_wordings()

    # Two disjoint sets of examples: what is trained, and what is only ever asked.
    taught = [example for example in
              training_examples(train_facts, wordings_for(seen_wordings))
              if fits(example, tokenizer, context, chat)]
    dropped = len(training_examples(train_facts, wordings_for(seen_wordings))) - len(taught)

    held_out: dict[str, list[InstructionExample]] = {
        "seen_fact_seen_wording": [e for e in
                                   training_examples(train_facts, wordings_for(seen_wordings))
                                   if fits(e, tokenizer, context, chat)][:400],
        "seen_fact_unseen_wording": [e for e in
                                     training_examples(train_facts, wordings_for(unseen_wordings))
                                     if fits(e, tokenizer, context, chat)],
        "unseen_fact_unseen_wording": [e for e in
                                       training_examples(unseen_facts)
                                       if fits(e, tokenizer, context, chat)],
    }

    replay_pool: list[InstructionExample] = []
    for task in REPLAY_TASKS:
        replay_pool.extend(task_examples(task)[:args.replay_per_task])

    arithmetic = []
    checkpoint_metrics = Path(args.checkpoint) / "metrics.json"
    if checkpoint_metrics.is_file():
        payload = json.loads(checkpoint_metrics.read_text(encoding="utf-8"))
        for items in payload.get("held_out_by_task", {}).values():
            arithmetic.extend(InstructionExample(prompt=item["prompt"], answer=item["answer"])
                              for item in items)

    started = time.monotonic()
    before = {name: score(model, tokenizer, chat, items, args.max_new_tokens)
              for name, items in held_out.items()}
    arithmetic_before = (score(model, tokenizer, chat, arithmetic, args.max_new_tokens)
                         if arithmetic else None)

    wanted = [name.strip() for name in args.arms.split(",") if name.strip()]
    schedule = [(name, fraction) for name, fraction in
                (("no-replay", 0.0), ("replay", args.replay)) if name in wanted]
    if not schedule:
        parser.error("--arms needs at least one of no-replay, replay")

    arms = {}
    for name, replay_fraction in schedule:
        print(f"{name}: training {args.steps} steps on {len(taught)} fact examples"
              f"{f' with {replay_fraction:.0%} replay' if replay_fraction else ''}", flush=True)
        arm_model = copy.deepcopy(model)
        arm_model.train()
        mixed = interleave(taught, replay_pool, replay_fraction)
        history = train(arm_model, tokenizer, chat, mixed, steps=args.steps, args=args)
        arm_model.eval()
        arms[name] = {
            "training": history,
            "facts_taught": len(train_facts),
            "replay_fraction": replay_fraction,
            "recall": {key: score(arm_model, tokenizer, chat, items, args.max_new_tokens)
                       for key, items in held_out.items()},
            "arithmetic": (score(arm_model, tokenizer, chat, arithmetic, args.max_new_tokens)
                           if arithmetic else None),
            "consistency": consistency(arm_model, tokenizer, chat, train_facts,
                                       args.max_new_tokens),
        }
        if args.save and name == "replay":
            saved = Path(args.out) / "model"
            saved.mkdir(parents=True, exist_ok=True)
            torch.save({"model": arm_model.state_dict(),
                        "lm_config": arm_model.config.__dict__}, saved / "checkpoint.pt")
            tokenizer.save(saved / "tokenizer.json")
            arms[name]["saved"] = str(saved)
            print(f"  saved {saved}", flush=True)
        print(f"  seen fact, seen wording: "
              f"{arms[name]['recall']['seen_fact_seen_wording']['accuracy']:.3f}  "
              f"unseen wording: "
              f"{arms[name]['recall']['seen_fact_unseen_wording']['accuracy']:.3f}  "
              f"unseen fact: {arms[name]['recall']['unseen_fact_unseen_wording']['accuracy']:.3f}"
              f"  arithmetic: "
              f"{arms[name]['arithmetic']['accuracy'] if arms[name]['arithmetic'] else float('nan'):.3f}"
              f"  consistent: {arms[name]['consistency']['rate']:.3f}", flush=True)

    metrics = {
        "checkpoint": args.checkpoint,
        "steps": args.steps,
        "facts": len(facts), "facts_taught": len(train_facts),
        "unseen_facts": len(unseen_facts),
        "taught_examples": len(taught), "dropped_for_context": dropped,
        "replay_pool": len(replay_pool),
        "before": {"recall": before, "arithmetic": arithmetic_before},
        "arms": arms,
        "seconds": round(time.monotonic() - started, 1),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nwrote {out / 'metrics.json'} in {metrics['seconds']:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
