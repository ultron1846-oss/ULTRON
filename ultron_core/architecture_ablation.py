"""Deterministic inference-only ablations for experimental model components.

The harness uses random-initialized smoke weights and synthetic token IDs.
It never writes memory through the model, creates an optimizer, or trains.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import platform
import statistics
import time
from typing import Any

import torch
from torch.nn import functional as F

from .benchmark import _preserve_benchmark_runtime, bootstrap_median_ci, percentile
from .config import NeuroSparseConfig, count_parameters, count_total_parameters
from .model import NeuroSparseModel


_VARIANTS = {
    "full": (True, True),
    "no_memory": (False, True),
    "no_refinement": (True, False),
    "neither": (False, False),
}


def _state_digest(model: NeuroSparseModel) -> str:
    """Hash state bytes without expanding tensors into corpus-sized Python lists."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        if tensor.numel():
            digest.update(
                ctypes.string_at(tensor.data_ptr(), tensor.numel() * tensor.element_size())
            )
    return digest.hexdigest()


def _prime_synthetic_memory(model: NeuroSparseModel, seed: int) -> None:
    """Seed read-only memory buffers without invoking the model's write path."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for block in model.blocks:
            memory = block.memory
            fast_weights = torch.randn(
                memory.fast_weights.shape, generator=generator, dtype=torch.float32
            ).mul_(0.002)
            episodic_keys = F.normalize(
                torch.randn(memory.episodic_keys.shape, generator=generator), dim=-1
            )
            episodic_values = torch.randn(
                memory.episodic_values.shape, generator=generator
            ).mul_(0.05)
            memory.fast_weights.copy_(fast_weights.to(memory.fast_weights.device, memory.fast_weights.dtype))
            memory.episodic_keys.copy_(episodic_keys.to(memory.episodic_keys.device, memory.episodic_keys.dtype))
            memory.episodic_values.copy_(episodic_values.to(memory.episodic_values.device, memory.episodic_values.dtype))
            memory.valid.fill_(True)
            memory.cursor.zero_()


def _component_parameter_count(model: NeuroSparseModel, component: str) -> dict[str, int]:
    modules = [
        getattr(block, component)
        for block in model.blocks
    ]
    total = sum(parameter.numel() for module in modules for parameter in module.parameters())
    trainable = sum(
        parameter.numel()
        for module in modules
        for parameter in module.parameters()
        if parameter.requires_grad
    )
    return {"total": total, "trainable": trainable, "fixed": total - trainable}


def _memory_buffer_bytes(model: NeuroSparseModel) -> dict[str, int]:
    per_block = [
        sum(buffer.numel() * buffer.element_size() for buffer in block.memory.buffers())
        for block in model.blocks
    ]
    return {
        "per_block": per_block[0] if per_block and len(set(per_block)) == 1 else -1,
        "total": sum(per_block),
    }


def _synchronize(target: torch.device) -> None:
    if target.type == "cuda":
        torch.cuda.synchronize(target)


def _run_architecture_ablation_impl(
    *,
    device: str = "cpu",
    batch: int = 2,
    sequence: int = 16,
    warmup: int = 3,
    iterations: int = 12,
    seed: int = 1729,
    num_threads: int | None = 1,
    config: NeuroSparseConfig | None = None,
    max_parameters: int = 5_000_000,
) -> dict[str, Any]:
    if isinstance(batch, bool) or not isinstance(batch, int) or batch <= 0:
        raise ValueError("batch must be a positive integer")
    if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence <= 0:
        raise ValueError("sequence must be a positive integer")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup must be a non-negative integer")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 3:
        raise ValueError("iterations must be an integer of at least three")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if isinstance(max_parameters, bool) or not isinstance(max_parameters, int) or max_parameters <= 0:
        raise ValueError("max_parameters must be a positive integer")
    if not isinstance(device, str) or device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    selected_config = NeuroSparseConfig() if config is None else config
    if not isinstance(selected_config, NeuroSparseConfig):
        raise TypeError("config must be NeuroSparseConfig")
    if sequence > selected_config.max_sequence_length:
        raise ValueError("sequence exceeds configured max_sequence_length")

    expected_total = count_total_parameters(selected_config)
    expected_trainable = count_parameters(selected_config)
    if expected_total > max_parameters:
        raise ValueError(
            f"model has {expected_total:,} parameters, exceeding the configured "
            f"max_parameters cap of {max_parameters:,}; raise the cap explicitly to allocate it"
        )

    model = NeuroSparseModel(selected_config).to(target).eval()
    actual_total = sum(parameter.numel() for parameter in model.parameters())
    actual_trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if (actual_total, actual_trainable) != (expected_total, expected_trainable):
        raise RuntimeError("instantiated model parameter count disagrees with config formula")

    input_generator = torch.Generator(device="cpu").manual_seed(seed)
    input_ids = torch.randint(
        1, selected_config.vocab_size, (batch, sequence),
        generator=input_generator, dtype=torch.long,
    ).to(target)

    # Empty read-only memory must be an exact no-op. This check prevents a
    # benchmark from attributing benefit to an empty/uninitialized memory bank.
    with torch.inference_mode():
        model.reset_memory()
        empty_memory_output = model(input_ids, use_memory=True, use_refinement=True)
        empty_memory_bypassed = model(input_ids, use_memory=False, use_refinement=True)
    empty_memory_max_delta = float(
        (empty_memory_output["logits"] - empty_memory_bypassed["logits"]).abs().max().item()
    )
    if empty_memory_max_delta != 0.0:
        raise RuntimeError("empty memory is expected to have exactly zero effect")

    # A separately named synthetic-state case measures the read path when the
    # associative/episodic buffers contain deterministic values. This is not
    # a training write and is not evidence of a learned memory benefit.
    _prime_synthetic_memory(model, seed + 1)
    state_before = _state_digest(model)
    outputs: dict[str, dict[str, torch.Tensor]] = {}
    with torch.inference_mode():
        for name, (use_memory, use_refinement) in _VARIANTS.items():
            outputs[name] = model(
                input_ids,
                write_memory=False,
                use_memory=use_memory,
                use_refinement=use_refinement,
            )
    if any(not bool(torch.isfinite(result["logits"]).all()) for result in outputs.values()):
        raise RuntimeError("an ablation variant produced non-finite logits")

    # The model is unchanged between variants: each is the same random
    # initialization, with only runtime component switches changed.
    state_after_forward = _state_digest(model)
    if state_after_forward != state_before:
        raise RuntimeError("inference ablation unexpectedly mutated model parameters or buffers")

    timings: dict[str, list[float]] = {name: [] for name in _VARIANTS}
    with torch.inference_mode():
        for _ in range(warmup):
            for name, (use_memory, use_refinement) in _VARIANTS.items():
                model(
                    input_ids, write_memory=False,
                    use_memory=use_memory, use_refinement=use_refinement,
                )
        _synchronize(target)
        if target.type == "cuda":
            torch.cuda.reset_peak_memory_stats(target)

        names = tuple(_VARIANTS)
        for iteration in range(iterations):
            # Rotate order to avoid consistently favoring one variant through
            # cache/warmup position effects.
            offset = iteration % len(names)
            order = names[offset:] + names[:offset]
            for name in order:
                use_memory, use_refinement = _VARIANTS[name]
                _synchronize(target)
                started = time.perf_counter()
                model(
                    input_ids, write_memory=False,
                    use_memory=use_memory, use_refinement=use_refinement,
                )
                _synchronize(target)
                timings[name].append(time.perf_counter() - started)

    latency_summary = {}
    for name, samples in timings.items():
        ci_low, ci_high = bootstrap_median_ci(samples, seed=seed + len(name))
        latency_summary[name] = {
            "median_seconds": statistics.median(samples),
            "mean_seconds": statistics.mean(samples),
            "stdev_seconds": statistics.stdev(samples),
            "p90_seconds": percentile(samples, 0.90),
            "p95_seconds": percentile(samples, 0.95),
            "bootstrap_median_ci_95_percent_seconds": [ci_low, ci_high],
            "samples_seconds": samples,
            "mean_refinement_steps": float(outputs[name]["refinement_steps"].item()),
            "prediction_error": float(outputs[name]["prediction_error"].item()),
        }

    reference_logits = outputs["neither"]["logits"]
    output_deltas = {}
    for name, result in outputs.items():
        delta = (result["logits"] - reference_logits).abs()
        output_deltas[name] = {
            "mean_absolute_logit_delta_vs_neither": float(delta.mean().item()),
            "max_absolute_logit_delta_vs_neither": float(delta.max().item()),
        }

    state_after = _state_digest(model)
    if state_after != state_before:
        raise RuntimeError("timed inference unexpectedly mutated model parameters or buffers")

    return {
        "schema_version": 1,
        "report_type": "ultron_architecture_component_ablation",
        "benchmark_kind": "inference_only_random_initialization_component_ablation",
        "model_config": selected_config.to_dict(),
        "parameter_count_formula": {
            "total": expected_total,
            "trainable": expected_trainable,
            "cap": max_parameters,
        },
        "component_parameter_counts": {
            "memory": _component_parameter_count(model, "memory"),
            "refinement": _component_parameter_count(model, "refiner"),
        },
        "memory_mutable_buffer_bytes": _memory_buffer_bytes(model),
        "device": str(target),
        "device_name": (
            torch.cuda.get_device_name(target)
            if target.type == "cuda" else platform.processor() or "CPU"
        ),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "seed": seed,
        "batch": batch,
        "sequence": sequence,
        "warmup_iterations_per_variant": warmup,
        "measured_iterations_per_variant": iterations,
        "variants": latency_summary,
        "logit_sensitivity_vs_neither": output_deltas,
        "empty_memory_control": {
            "max_absolute_logit_delta_when_enabled_vs_bypassed": empty_memory_max_delta,
            "is_exact_no_op": empty_memory_max_delta == 0.0,
        },
        "synthetic_memory_state": {
            "primed_directly_without_model_write_path": True,
            "memory_write_calls": 0,
            "production_or_external_data_used": False,
        },
        "integrity": {
            "model_state_sha256_before_inference": state_before,
            "model_state_sha256_after_inference": state_after,
            "model_parameters_and_buffers_unchanged": state_before == state_after,
        },
        "training_performed": False,
        "optimizer_steps": 0,
        "dataset_rows_generated": False,
        "external_data_used": False,
        "external_ai_api_used": False,
        "weights_randomly_initialized": True,
        "quality_evaluated": False,
        "interpretation_limits": [
            "Random-initialized smoke weights cannot establish whether memory or refinement improves learned mathematics.",
            "Synthetic token IDs and synthetic memory buffers are an engineering benchmark fixture, not a curriculum or evaluation dataset.",
            "Memory benefit is measured only for a deterministic prefilled read state; ordinary empty memory is verified to be an exact no-op.",
            "Latency and buffer-byte results apply only to the reported device, dtype, batch and sequence dimensions.",
            "Parameter counts include bypassed experimental modules; a permanent removal requires a separate capacity redesign and checkpoint compatibility review.",
        ],
    }


def run_architecture_ablation(
    *,
    device: str = "cpu",
    batch: int = 2,
    sequence: int = 16,
    warmup: int = 3,
    iterations: int = 12,
    seed: int = 1729,
    num_threads: int | None = 1,
    config: NeuroSparseConfig | None = None,
    max_parameters: int = 5_000_000,
) -> dict[str, Any]:
    """Run a bounded CPU/CUDA inference ablation without optimizer/model updates."""
    if not isinstance(device, str) or device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if num_threads is not None and (
        isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads <= 0
    ):
        raise ValueError("num_threads must be a positive integer or None")
    target = torch.device(device)
    with _preserve_benchmark_runtime(seed, num_threads, target):
        return _run_architecture_ablation_impl(
            device=device,
            batch=batch,
            sequence=sequence,
            warmup=warmup,
            iterations=iterations,
            seed=seed,
            num_threads=num_threads,
            config=config,
            max_parameters=max_parameters,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--sequence", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument(
        "--model-config", choices=("smoke", "foundation"), default="smoke",
        help="foundation explicitly allocates the >60M-parameter model; smoke is the small CI fixture",
    )
    parser.add_argument("--max-parameters", type=int, default=5_000_000)
    args = parser.parse_args()
    config = NeuroSparseConfig.foundation() if args.model_config == "foundation" else NeuroSparseConfig()
    report = run_architecture_ablation(
        device=args.device,
        batch=args.batch,
        sequence=args.sequence,
        warmup=args.warmup,
        iterations=args.iterations,
        seed=args.seed,
        num_threads=args.num_threads,
        config=config,
        max_parameters=args.max_parameters,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
