"""What an int8 KV cache costs in answers and saves in bytes.

Memory is easy to claim and hard to be right about: the cache holds int8 values *and* a scale
per position, and the saving depends on the head dimension. So this reports the measured
byte count, the compression ratio it implies, and - the part that decides whether the number
is worth having - how many of the 426 withheld questions still get the same answer.

    python3 tools/kv_memory_bench.py --checkpoint /tmp/ultron-mixed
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


def sequence_bytes(model, positions: int, quantized: bool) -> int:
    """Cache bytes for one sequence of ``positions`` tokens, measured from the caches."""
    caches = model.stack.new_caches(batch_size=1, max_sequence_length=model.config.context,
                                    quantized=quantized)
    shape = (1, model.config.num_kv_heads, positions,
             model.stack.blocks[0].attention.head_dim)
    for cache in caches:
        cache.append(torch.zeros(shape), torch.zeros(shape))
    if quantized:
        return sum(cache.nbytes() for cache in caches)
    return sum(cache.nbytes() for cache in caches)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", default="/tmp/ultron-mixed")
    parser.add_argument("--out", default="/tmp/ultron-kv-memory")
    args = parser.parse_args(argv)

    directory = Path(args.checkpoint)
    model, tokenizer = harness.load_model(directory)
    held = harness.held_out_sets(directory / "metrics.json")
    questions = [(task, question, reference)
                 for task, items in held.items() for question, reference in items]

    positions = model.config.context
    float_bytes = sequence_bytes(model, positions, quantized=False)
    int8_bytes = sequence_bytes(model, positions, quantized=True)
    per_token = model.cache_bytes_per_token(dtype_bytes=4)

    started = time.monotonic()
    identical = 0
    float_answers: list[str] = []
    int8_answers: list[str] = []
    for _, question, _ in questions:
        prompt = harness.encode_prompt(tokenizer, question)
        budget = min(6, model.config.context - len(prompt))
        reference = model.generate(prompt, max_new_tokens=budget,
                                   eos_token_id=tokenizer.special_id(harness.CHAT.end_tag))
        quantized = model.generate(prompt, max_new_tokens=budget,
                                   eos_token_id=tokenizer.special_id(harness.CHAT.end_tag),
                                   quantized_cache=True)
        float_answers.append(tokenizer.decode(reference, skip_special_tokens=True))
        int8_answers.append(tokenizer.decode(quantized, skip_special_tokens=True))
        identical += int(reference == quantized)
    elapsed = time.monotonic() - started

    report = {
        "checkpoint": str(directory),
        "context": model.config.context,
        "layers": model.config.num_layers,
        "head_dim": model.stack.blocks[0].attention.head_dim,
        "bytes_per_sequence": {"float32": float_bytes, "int8": int8_bytes},
        "compression_ratio": round(float_bytes / int8_bytes, 2),
        "bytes_per_token_float32_reference": per_token,
        "questions": len(questions),
        "identical_answers": identical,
        "agreement": identical / len(questions),
        "seconds": round(elapsed, 2),
    }

    print(f"{'cache':<8}{'bytes/sequence':>16}{'bytes/token':>13}")
    print(f"{'float32':<8}{float_bytes:>16}{float_bytes // positions:>13}")
    print(f"{'int8':<8}{int8_bytes:>16}{int8_bytes // positions:>13}")
    print(f"\n{report['compression_ratio']:.2f}x smaller at the model's head dimension "
          f"{report['head_dim']} ({model.config.num_layers} layers, context {positions})")
    print(f"identical answers: {identical}/{len(questions)} "
          f"({report['agreement']:.3f}) in {elapsed:.1f}s")
    if identical < len(questions):
        changed = [(float_answers[i], int8_answers[i]) for i in range(len(questions))
                   if float_answers[i] != int8_answers[i]]
        print(f"  first differences: {changed[:5]}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
