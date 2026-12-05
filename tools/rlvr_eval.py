"""Does reinforcement learning with a verifiable reward beat supervised fine-tuning?

Three arms, evaluated on the same questions the training run withheld:

* **baseline** - the checkpoint, untouched.
* **rlvr** - the checkpoint after ``steps`` policy-gradient steps on sampled answers,
  scored by exact number match.
* **sft control** - the checkpoint after ``steps`` supervised steps *at the same batch
  size*, on the same questions with their gold answers.

The control is the honest comparison. RL spends more compute per step (it samples, then
learns once), so beating the untouched checkpoint is not enough: the covered claim is only
that the reward signal is worth more than more of the same supervision at equal optimizer
budget. If the control wins, that is the finding.

    python3 tools/rlvr_eval.py --checkpoint /tmp/ultron-mixed --steps 150
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.arithmetic_tasks import TASKS, examples as task_examples, final_integer  # noqa: E402
from ultron_core.pretrain import TrainConfig, Trainer, loss_improvement  # noqa: E402
from ultron_core.rlvr import RLVRConfig, train_rlvr  # noqa: E402
from ultron_core.sft import (  # noqa: E402
    ChatFormat,
    InstructionExample,
    build_windows,
    evaluate_answers,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_time_eval as harness  # noqa: E402


def score(model, tokenizer, chat, held: dict[str, list[tuple[str, str]]],
          max_new_tokens: int) -> dict[str, object]:
    """Greedy accuracy per task on the recorded held-out questions."""
    by_task = {}
    for task, items in held.items():
        pairs = [InstructionExample(prompt, answer) for prompt, answer in items]
        by_task[task] = evaluate_answers(model, tokenizer, pairs, chat,
                                         max_new_tokens=max_new_tokens,
                                         answer_extractor=final_integer)
    correct = sum(result["correct"] for result in by_task.values())
    total = sum(len(items) for items in held.values())
    return {"by_task": {task: result["accuracy"] for task, result in by_task.items()},
            "correct": correct, "total": total, "accuracy": correct / total if total else 0.0}


def training_prompts(held: dict[str, list[tuple[str, str]]],
                     tasks: tuple[str, ...] | None = None) -> tuple[list[str], list[str]]:
    """Every question the run *did* train on: all examples minus the withheld ones.

    The withheld prompts are subtracted rather than trusting the original split arguments,
    so no arm can be trained on a question it is later scored on.
    """
    prompts: list[str] = []
    answers: list[str] = []
    seen: set[str] = set()
    for task in (tasks or TASKS):
        withheld = {prompt for prompt, _ in held.get(task, [])}
        for item in task_examples(task):
            if item.prompt in withheld or item.prompt in seen:
                continue
            seen.add(item.prompt)
            prompts.append(item.prompt)
            answers.append(item.answer)
    return prompts, answers


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--kl-coef", type=float, default=0.0,
                        help="penalty on divergence from the starting policy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--train-on", default="",
                        help="comma-separated tasks to train on; default all")
    parser.add_argument("--score", default="",
                        help="comma-separated tasks to score; default all recorded")
    parser.add_argument("--skip-control", action="store_true",
                        help="skip the matched SFT arm (for sweeps)")
    parser.add_argument("--out", default="/tmp/ultron-rlvr")
    args = parser.parse_args(argv)

    directory = Path(args.checkpoint)
    chat = ChatFormat()
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    held = harness.held_out_sets(directory / "metrics.json")
    model, tokenizer = harness.load_model(directory)
    chat.check(tokenizer)

    train_tasks = tuple(name for name in args.train_on.split(",") if name.strip()) or None
    score_tasks = tuple(name for name in args.score.split(",") if name.strip()) or None
    if score_tasks:
        missing = [name for name in score_tasks if name not in held]
        if missing:
            raise SystemExit(f"no withheld questions recorded for {missing}")
        held = {task: held[task] for task in score_tasks}
    prompts, answers = training_prompts(held if train_tasks else held, train_tasks)
    print(f"{len(prompts)} training questions, {sum(len(v) for v in held.values())} withheld")

    report: dict[str, object] = {
        "checkpoint": str(directory), "parameters": model.parameter_count(),
        "train_questions": len(prompts),
        "held_out": {task: len(items) for task, items in held.items()},
        "settings": {"steps": args.steps, "prompts_per_step": args.prompts_per_step,
                     "group_size": args.group_size, "temperature": args.temperature,
                     "max_new_tokens": args.max_new_tokens,
                     "learning_rate": args.learning_rate, "kl_coef": args.kl_coef},
        "checkpoint_accuracy": metrics.get("accuracy_after"),
    }

    started = time.monotonic()
    report["baseline"] = score(model, tokenizer, chat, held, args.max_new_tokens)
    print(f"baseline accuracy {report['baseline']['accuracy']:.4f}")

    config = RLVRConfig(prompts_per_step=args.prompts_per_step, group_size=args.group_size,
                        temperature=args.temperature, max_new_tokens=args.max_new_tokens,
                        learning_rate=args.learning_rate, steps=args.steps,
                        kl_coef=args.kl_coef, seed=args.seed,
                        log_every=max(1, args.steps // 6))
    history = train_rlvr(model, tokenizer, prompts, answers, config=config,
                         format=chat, extractor=final_integer,
                         on_log=lambda step, h: print(
                             f"  step {step:>4} reward {h.mean_rewards[-1]:.3f} "
                             f"correct {h.correct_rates[-1]:.3f} flat {h.flat_batches}"))
    report["rlvr"] = {"history": history.summary(),
                      "accuracy": score(model, tokenizer, chat, held, args.max_new_tokens)}
    print(f"rlvr accuracy     {report['rlvr']['accuracy']['accuracy']:.4f} "
          f"({history.summary()['seconds']}s)")

    if args.skip_control:
        report["seconds"] = round(time.monotonic() - started, 1)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {out / 'metrics.json'} (no control arm)")
        return 0

    # The control: the same number of optimiser steps and batch size, with gold labels.
    control_model, control_tokenizer = harness.load_model(directory)
    samples = [InstructionExample(prompt, answer) for prompt, answer in zip(prompts, answers)]
    windows = build_windows(control_tokenizer, samples, control_model.config.context, chat)
    trainer = Trainer(control_model,
                      TrainConfig(steps=args.steps, batch_size=args.prompts_per_step,
                                  learning_rate=args.learning_rate,
                                  warmup_steps=max(1, args.steps // 20), weight_decay=0.0,
                                  log_every=max(1, args.steps // 6), threads=args.threads,
                                  seed=args.seed),
                      windows)
    control_history = trainer.run()
    report["sft_control"] = {
        "steps": args.steps, "loss": loss_improvement(control_history),
        "accuracy": score(control_model, control_tokenizer, chat, held, args.max_new_tokens)}
    print(f"sft control       {report['sft_control']['accuracy']['accuracy']:.4f}")

    report["seconds"] = round(time.monotonic() - started, 1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"baseline": report["baseline"]["accuracy"],
                      "rlvr": report["rlvr"]["accuracy"]["accuracy"],
                      "sft_control": report["sft_control"]["accuracy"]["accuracy"],
                      "seconds": report["seconds"]}, indent=2))
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
