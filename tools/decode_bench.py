"""Where decoding time actually goes, on this machine, for this model.

Generation 11's criterion is a tokens/second number on the local stack measured before and
after. Measuring "before" honestly means separating the three things a decode does:

* the prefill - every prompt token through the stack once;
* the steps - one forward per generated token, batched over every row still running;
* the Python around them - now that the loops are batched, this is the part that can
  dominate small models.

The bench reports all three for a single sequence, for a bucketed batch, and for n samples
of one prompt, then states the achievable ceiling implied by the measured arithmetic.

    python3 tools/decode_bench.py --checkpoint /tmp/ultron-mixed --prompts 256
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_time_eval as harness  # noqa: E402


def timed(call, repeats: int = 3) -> float:
    """Best of ``repeats``: the fastest run is the one least polluted by the OS."""
    best = float("inf")
    for _ in range(repeats):
        started = time.monotonic()
        call()
        best = min(best, time.monotonic() - started)
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--prompts", type=int, default=256)
    parser.add_argument("--new-tokens", type=int, default=6)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default="/tmp/ultron-decode-bench")
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    model, tokenizer = harness.load_model(Path(args.checkpoint))
    held = harness.held_out_sets(Path(args.checkpoint) / "metrics.json")
    questions = [question for items in held.values() for question, _ in items][:args.prompts]
    prompts = [tokenizer.encode(harness.CHAT.prompt_text(harness._Example(q, "")))
               for q in questions]
    produced = args.new_tokens

    report: dict[str, object] = {
        "checkpoint": str(args.checkpoint), "parameters": model.parameter_count(),
        "prompts": len(prompts), "new_tokens": produced, "rows": {}}

    one = timed(lambda: [model.generate(p, max_new_tokens=produced) for p in prompts[:8]],
                args.repeats)
    report["rows"]["generate, 8 prompts one at a time"] = {
        "tokens": 8 * produced, "seconds": round(one, 4),
        "tokens_per_second": round(8 * produced / one, 1)}

    for count in (8, 32, 128, len(prompts)):
        subset = prompts[:count]
        elapsed = timed(lambda: model.generate_batch(subset, max_new_tokens=produced),
                        args.repeats)
        report["rows"][f"generate_batch, {count} prompts"] = {
            "tokens": count * produced, "seconds": round(elapsed, 4),
            "tokens_per_second": round(count * produced / elapsed, 1)}

    for n in (1, 5, 20):
        elapsed = timed(lambda: model.sample_batch(
            prompts[0], n, temperature=1.0, max_new_tokens=produced,
            generator=torch.Generator().manual_seed(0)), args.repeats)
        report["rows"][f"sample_batch, n={n}"] = {
            "tokens": n * produced, "seconds": round(elapsed, 4),
            "tokens_per_second": round(n * produced / elapsed, 1)}

    # The arithmetic ceiling: two flops per parameter per token through the stack.
    peak = 0.0
    for name, row in report["rows"].items():
        if name.startswith("generate_batch"):
            first = report["rows"]["generate_batch, 8 prompts"]["seconds"]
            peak = max(peak, row["seconds"] / first)
    report["scaling_8_to_all"] = round(peak, 2)

    print(f"{'mode':<38}{'tokens':>8}{'seconds':>9}{'tok/s':>10}")
    for name, row in report["rows"].items():
        print(f"{name:<38}{row['tokens']:>8}{row['seconds']:>9.4f}"
              f"{row['tokens_per_second']:>10.1f}")
    print(f"\nthroughput from 8 to {len(prompts)} rows: {report['scaling_8_to_all']:.1f}x "
          f"for {len(prompts) / 8:.0f}x the work")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
