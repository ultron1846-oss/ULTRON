"""The size ladder: what each rung costs here, and what its accuracy costs to learn.

Cost is measured at every rung. Accuracy is measured only where a fixed step budget is
affordable, and the rungs that are skipped print the budget they would need instead of a
number. That is the whole point: a ladder nobody can climb to the top is still useful if it
says where the top is.

    python3 tools/size_ladder.py --train 796k,5.7M --steps 600
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultron_core.size_ladder import (  # noqa: E402
    RUNGS,
    ceiling,
    measure_rung,
    rung_from_preset,
)

TOOL = Path(__file__).resolve().parent / "sft_demo.py"


def train(rung_name: str, rung, args) -> dict[str, object]:
    """Train one rung through the repository's own trainer, with the same budget as the rest."""
    out = Path(args.out) / f"ladder-{rung_name}"
    command = [
        sys.executable, str(TOOL),
        "--steps", str(args.steps), "--batch-size", str(args.batch_size),
        "--hidden", str(rung.hidden_size), "--layers", str(rung.num_layers),
        "--heads", str(rung.num_heads), "--kv-heads", str(rung.num_kv_heads),
        "--context", str(args.context), "--vocab", str(args.vocab),
        "--lr", str(args.lr),
        "--held-out", str(args.held_out), "--tasks", "single,no-carry,double",
        "--out", str(out),
    ]
    started = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise SystemExit(f"{rung_name}: training failed\n{completed.stderr[-2000:]}")
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    return {
        "steps": args.steps,
        "train_seconds": round(elapsed, 1),
        "accuracy_after": metrics["accuracy_after"],
        "accuracy_by_task": metrics["accuracy_by_task"],
        "train_tokens_per_second": round(metrics["tokens_per_second"], 1),
        "final_loss": metrics["loss"]["last"],
        "learning_rate": args.lr,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=600, help="training budget per rung")
    parser.add_argument("--measure-steps", type=int, default=4, help="steps timed for cost")
    parser.add_argument("--lr", type=float, default=3e-3,
                        help="one learning rate for every rung, so size is the only variable")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context", type=int, default=48)
    parser.add_argument("--vocab", type=int, default=320)
    parser.add_argument("--train", default="", help="comma separated rungs to train")
    parser.add_argument("--held-out", type=int, default=40)
    parser.add_argument("--out", default="/tmp/ultron-ladder")
    parser.add_argument("--preset", default=None,
                        help="also measure a preset's own shape at its own vocab and context")
    parser.add_argument("--preset-steps", type=int, default=4)
    parser.add_argument("--step-budget", type=float, default=1.0,
                        help="seconds a step may cost and still count as affordable")
    parser.add_argument("--memory-gib", type=float, default=2.0,
                        help="state that must fit in RAM for a rung to count as feasible")
    parser.add_argument("--json", default=None)
    args = parser.parse_args(argv)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    wanted = {name.strip() for name in args.train.split(",") if name.strip()}
    unknown = wanted - {rung.name for rung in RUNGS}
    if unknown:
        parser.error(f"unknown rung(s): {', '.join(sorted(unknown))}")

    rows = []
    for rung in RUNGS:
        report = measure_rung(rung, args.vocab, args.context, args.batch_size,
                              max(args.measure_steps, 4),
                              on_progress=lambda line: print(line, flush=True))
        report["steps_per_hour"] = round(3600 / report["step_seconds"], 1)
        if rung.name in wanted:
            print(f"{rung.name}: training {args.steps} steps", flush=True)
            report["training"] = train(rung.name, rung, args)
        else:
            # What the skipped budget would cost, at the rate just measured.
            report["training"] = {"skipped": True,
                                  "would_take_seconds": round(args.steps * report["step_seconds"], 1)}
        rows.append(report)

    preset = None
    if args.preset:
        rung = rung_from_preset(args.preset)
        preset = measure_rung(rung, 1024, 512, 1, max(args.preset_steps, 4),
                              on_progress=lambda line: print(f"preset {line}", flush=True))
        preset["steps_per_hour"] = round(3600 / preset["step_seconds"], 1)
        rows.append(preset)

    header = (f"{'rung':>7} {'params':>10} {'s/step':>7} {'tok/s':>7} {'dec-tok/s':>10} "
              f"{'train GiB':>10} {'accuracy':>9}")
    print("\n" + header)
    print("-" * len(header))
    for row in rows:
        training = row.get("training", {"skipped": True, "would_take_seconds": float("nan")})
        accuracy = (f"{training['accuracy_after']:.3f}" if not training.get("skipped")
                    else (f"skip ({training['would_take_seconds'] / 60:.0f} min)"
                          if "would_take_seconds" in training else "cost only"))
        print(f"{row['name']:>7} {row['parameters']:>10,} {row['step_seconds']:>7.3f} "
              f"{row['training_tokens_per_second']:>7.0f} {row['inference_tokens_per_second']:>10.1f} "
              f"{row['bytes_training_total'] / 2**30:>10.2f} {accuracy:>12}")

    limits = ceiling(rows, args.step_budget, int(args.memory_gib * 2**30))
    print(f"\nwithin {args.memory_gib:g} GiB and {args.step_budget:g} s/step: "
          f"memory ceiling {limits['memory_ceiling_parameters']:,} parameters, "
          f"time ceiling {limits['time_ceiling_parameters']:,}; {limits['binding_limit']} binds")
    if limits["unaffordable"]:
        print(f"  too slow to count as affordable: {', '.join(limits['unaffordable'])}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"context": args.context, "vocab": args.vocab,
                                               "batch_size": args.batch_size,
                                               "preset": preset,
                                               "limits": limits,
                                               "rows": rows}, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
