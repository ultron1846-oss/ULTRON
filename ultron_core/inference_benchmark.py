"""Reproducible CPU inference latency/context smoke benchmark (no training)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import platform
try:
    import resource
except ImportError:  # resource is unavailable on some platforms (for example Windows)
    resource = None
import statistics
import sys
import time
from pathlib import Path

import torch

from ultron_core.config import NeuroSparseConfig
from ultron_core.inference import ULTRONInferenceEngine
from ultron_core.math_tokenizer import MathTokenizer
from ultron_core.model import NeuroSparseModel


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def run_benchmark(*, warmup: int = 2, iterations: int = 8, num_threads: int = 1) -> dict:
    if isinstance(warmup, bool) or not isinstance(warmup, int) or not 0 <= warmup <= 20:
        raise ValueError("warmup must be an integer in [0, 20]")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or not 3 <= iterations <= 100:
        raise ValueError("iterations must be an integer in [3, 100]")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or not 1 <= num_threads <= 16:
        raise ValueError("num_threads must be an integer in [1, 16]")

    torch.manual_seed(20261130)
    torch.set_num_threads(num_threads)
    tokenizer = MathTokenizer()
    config = NeuroSparseConfig(
        vocab_size=len(tokenizer.vocabulary),
        hidden_size=32,
        num_layers=1,
        num_experts=4,
        top_k=2,
        expert_multiplier=2,
        max_refinements=1,
        fast_memory_slots=4,
        num_attention_heads=4,
        max_sequence_length=256,
        dropout=0.0,
    )
    model = NeuroSparseModel(config).cpu().eval()
    engine = ULTRONInferenceEngine(model, tokenizer)
    cases = []
    try:
        for prompt_chars in (16, 64, 192):
            prompt = "2" * prompt_chars
            for _ in range(warmup):
                engine.generate(prompt, max_new_tokens=8)
            samples_ms = []
            last_result = None
            for _ in range(iterations):
                start = time.perf_counter()
                last_result = engine.generate(prompt, max_new_tokens=8)
                samples_ms.append((time.perf_counter() - start) * 1000.0)
            if last_result is None or last_result["training_performed"]:
                raise RuntimeError("benchmark inference contract failed")
            cases.append({
                "prompt_characters": prompt_chars,
                "prompt_tokens": last_result["prompt_token_count"],
                "max_new_tokens": 8,
                "generated_tokens": last_result["generated_token_count"],
                "finish_reason": last_result["finish_reason"],
                "iterations": iterations,
                "warmup": warmup,
                "latency_ms_median": statistics.median(samples_ms),
                "latency_ms_p95": _percentile(samples_ms, 0.95),
                "latency_ms_min": min(samples_ms),
                "latency_ms_max": max(samples_ms),
            })
    finally:
        engine.close()

    usage = None if resource is None else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "schema_version": 1,
        "benchmark": "ultron-inference-fixture-cpu",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "os": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "not-reported",
            "python": sys.version,
            "torch": torch.__version__,
            "device": "cpu",
            "torch_num_threads": num_threads,
            "peak_rss_platform_units": usage,
            "peak_rss_unit": "unavailable" if resource is None else "KiB on Linux; platform-defined elsewhere",
            "rss_is_process_peak_not_inference_delta": True,
        },
        "model": {
            "scope": "small benchmark fixture",
            "random_initialized": True,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "config": asdict(config),
        },
        "training_performed": False,
        "optimizer_steps": 0,
        "trained_quality_evaluated": False,
        "physical_memory_enforced": False,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("inference-benchmark.json"))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--num-threads", type=int, default=1)
    args = parser.parse_args()
    result = run_benchmark(
        warmup=args.warmup,
        iterations=args.iterations,
        num_threads=args.num_threads,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
