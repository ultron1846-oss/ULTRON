"""Profile ULTRON's full foundation model without training or optimizer steps.

This opt-in tool allocates the configured 60M+ model and measures CPU
initialization, inference, backward-only gradient validation, and checkpoint
save/load. It uses deterministic synthetic token IDs, never a dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
try:
    import resource
except ImportError:  # pragma: no cover - Windows compatibility
    resource = None
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from ultron_core.checkpoint import load_checkpoint, save_checkpoint
from ultron_core.config import NeuroSparseConfig, count_parameters, count_total_parameters
from ultron_core.model import NeuroSparseModel

SEED = 20261129
DEFAULT_MAX_PARAMETERS = 65_000_000


def _rss_bytes() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _peak_rss_bytes() -> int | None:
    if resource is None:
        return None
    try:
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (AttributeError, OSError):
        return None
    return int(value * (1024 if platform.system() != "Darwin" else 1))


def _timing(function, *, warmup: int = 1, repetitions: int = 3) -> dict:
    for _ in range(warmup):
        function()
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    median = statistics.median(samples)
    return {
        "warmup_iterations": warmup,
        "measured_iterations": repetitions,
        "samples_seconds": samples,
        "median_seconds": median,
        "mean_seconds": statistics.mean(samples),
        "p95_seconds": sorted(samples)[max(0, int(0.95 * len(samples) + 0.999) - 1)],
    }


def _parameter_fingerprint(model: NeuroSparseModel) -> str:
    import hashlib
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(bytes(parameter.detach().cpu().contiguous().view(torch.uint8).untyped_storage()))
    return digest.hexdigest()


def _model_and_counts():
    config = NeuroSparseConfig.foundation()
    expected_total = count_total_parameters(config)
    expected_trainable = count_parameters(config)
    if expected_total > DEFAULT_MAX_PARAMETERS:
        raise ValueError("foundation config exceeds this profiler's hard parameter cap")
    return config, expected_total, expected_trainable


def _worker_case(batch_size: int, sequence_length: int) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(SEED + batch_size * 100 + sequence_length)
    config, formula_total, formula_trainable = _model_and_counts()
    rss_before = _rss_bytes()
    peak_before = _peak_rss_bytes()
    init_start = time.perf_counter()
    model = NeuroSparseModel(config).cpu()
    initialization_seconds = time.perf_counter() - init_start
    parameters = list(model.parameters())
    total = sum(parameter.numel() for parameter in parameters)
    trainable = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    frozen = total - trainable
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in parameters)
    trainable_parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in parameters if parameter.requires_grad
    )
    if (total, trainable) != (formula_total, formula_trainable):
        raise AssertionError("actual module parameter enumeration disagrees with formulas")
    if total < 60_000_000 or trainable < 60_000_000:
        raise AssertionError("foundation model does not meet the 60M trainable floor")
    rss_after_init = _rss_bytes()
    peak_after_init = _peak_rss_bytes()

    generator = torch.Generator(device="cpu").manual_seed(SEED + batch_size + sequence_length)
    input_ids = torch.randint(
        3, config.vocab_size, (batch_size, sequence_length),
        generator=generator, dtype=torch.long,
    )
    model.eval()
    route_snapshots = []
    expert_rows = [[0 for _ in range(config.num_experts)] for _ in model.blocks]
    router_elapsed = [0.0 for _ in model.blocks]
    expert_elapsed = [[0.0 for _ in range(config.num_experts)] for _ in model.blocks]
    router_started = {}
    expert_started = {}
    route_hooks = []
    expert_hooks = []
    for block_index, block in enumerate(model.blocks):
        def router_pre_hook(module, inputs, current_block=block_index):
            router_started[current_block] = time.perf_counter()
        def router_hook(module, inputs, output, current_block=block_index):
            router_elapsed[current_block] += time.perf_counter() - router_started.pop(current_block)
            route_snapshots.append(
                (current_block, output[1].detach().clone(), output[2].detach().clone())
            )
        route_hooks.append(block.router.register_forward_pre_hook(router_pre_hook))
        route_hooks.append(block.router.register_forward_hook(router_hook))
        for expert_index, expert in enumerate(block.experts):
            def expert_pre_hook(module, inputs, current_block=block_index,
                                current_expert=expert_index):
                expert_started[(current_block, current_expert)] = time.perf_counter()
            def expert_hook(module, inputs, output, current_block=block_index,
                            current_expert=expert_index):
                expert_elapsed[current_block][current_expert] += (
                    time.perf_counter() - expert_started.pop((current_block, current_expert))
                )
                expert_rows[current_block][current_expert] += int(inputs[0].shape[0])
            expert_hooks.append(expert.register_forward_pre_hook(expert_pre_hook))
            expert_hooks.append(expert.register_forward_hook(expert_hook))

    reference_routes = None
    reference_logits = None
    last_routing_metrics = None

    def infer():
        nonlocal reference_routes, reference_logits, last_routing_metrics
        snapshot_start = len(route_snapshots)
        rows_before = [counts.copy() for counts in expert_rows]
        router_before = router_elapsed.copy()
        expert_time_before = [counts.copy() for counts in expert_elapsed]
        with torch.inference_mode():
            output = model(input_ids, write_memory=False)
            logits = output["logits"]
            if not torch.isfinite(logits).all():
                raise AssertionError("non-finite inference logits")
        current_routes = sorted(route_snapshots[snapshot_start:], key=lambda item: item[0])
        if len(current_routes) != config.num_layers:
            raise AssertionError("router hooks did not observe each model block")
        if reference_routes is None:
            reference_routes = [
                (weights.clone(), indices.clone())
                for _block_index, weights, indices in current_routes
            ]
            reference_logits = logits.detach().clone()
        else:
            if not torch.equal(logits, reference_logits):
                raise AssertionError("repeated inference output is not deterministic")
            for (_, weights, indices), (expected_weights, expected_indices) in zip(
                current_routes, reference_routes
            ):
                if not torch.equal(indices, expected_indices) or not torch.equal(weights, expected_weights):
                    raise AssertionError("repeated top-k routing is not deterministic")
        block_metrics = []
        for (block_index, weights, indices), previous_rows in zip(current_routes, rows_before):
            counts = torch.bincount(indices.reshape(-1), minlength=config.num_experts)
            observed_rows = [
                expert_rows[block_index][expert_id] - previous_rows[expert_id]
                for expert_id in range(config.num_experts)
            ]
            if observed_rows != counts.tolist():
                raise AssertionError("expert MLP rows do not match top-k router assignments")
            assignment_rows = batch_size * sequence_length * config.top_k
            if sum(observed_rows) != assignment_rows:
                raise AssertionError("router did not dispatch exactly top_k assignments per token")
            block_metrics.append({
                "block": block_index,
                "active_experts": int((counts > 0).sum()),
                "assignment_counts_per_expert": counts.tolist(),
                "max_assignments_to_one_expert": int(counts.max()),
                "expert_mlp_input_rows_observed": observed_rows,
                "expected_topk_assignment_rows": assignment_rows,
                "expert_dispatch_matches_topk": True,
                "router_module_forward_seconds": router_elapsed[block_index] - router_before[block_index],
                "expert_module_forward_seconds": sum(
                    expert_elapsed[block_index][expert_id] - expert_time_before[block_index][expert_id]
                    for expert_id in range(config.num_experts)
                ),
            })
        last_routing_metrics = {
            "deterministic_repeated_inference": True,
            "top_k": config.top_k,
            "expert_count": config.num_experts,
            "selected_expert_row_fraction_vs_dense_all_experts": config.top_k / config.num_experts,
            "capacity_policy": "none; every selected top-k assignment is processed, with no capacity factor or overflow/drop policy",
            "load_balance_loss": float(output["load_balance_loss"].detach()),
            "measured_router_module_seconds": sum(item["router_module_forward_seconds"] for item in block_metrics),
            "measured_expert_module_seconds": sum(item["expert_module_forward_seconds"] for item in block_metrics),
            "router_module_fraction_of_router_plus_expert_module_time": (
                sum(item["router_module_forward_seconds"] for item in block_metrics)
                / max(1e-12, sum(item["router_module_forward_seconds"] + item["expert_module_forward_seconds"] for item in block_metrics))
            ),
            "timing_scope": "module forward hooks only; excludes Python dispatch and attention/memory/refinement overhead",
            "blocks": block_metrics,
        }

    inference = _timing(infer)
    for hook in route_hooks + expert_hooks:
        hook.remove()
    rss_after_forward = _rss_bytes()
    peak_after_forward = _peak_rss_bytes()

    model.train()
    model.zero_grad(set_to_none=True)
    saved_tensor_bytes = 0
    largest_saved_tensor_bytes = 0

    def pack_saved_tensor(tensor):
        nonlocal saved_tensor_bytes, largest_saved_tensor_bytes
        size = tensor.numel() * tensor.element_size()
        saved_tensor_bytes += size
        largest_saved_tensor_bytes = max(largest_saved_tensor_bytes, size)
        return tensor

    def unpack_saved_tensor(tensor):
        return tensor

    parameter_versions = tuple(parameter._version for parameter in parameters)
    backward_start = time.perf_counter()
    with torch.autograd.graph.saved_tensors_hooks(pack_saved_tensor, unpack_saved_tensor):
        output = model(input_ids, write_memory=False)
        loss = output["logits"].float().square().mean()
        loss = loss + output["load_balance_loss"].float() + output["prediction_error"].float()
        loss.backward()
    backward_seconds = time.perf_counter() - backward_start
    if not torch.isfinite(loss):
        raise AssertionError("backward-only smoke produced a non-finite loss")
    for name in ("embedding.weight", "blocks.0.attention.in_proj_weight",
                 "blocks.0.attention.out_proj.weight", "final_norm.weight"):
        parameter = dict(model.named_parameters())[name]
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise AssertionError(f"required parameter gradient missing or non-finite: {name}")
    trainable_parameters = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    trainable_gradients_missing = [name for name, parameter in trainable_parameters if parameter.grad is None]
    nonfinite_gradients = [
        name for name, parameter in model.named_parameters()
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all()
    ]
    if nonfinite_gradients:
        raise AssertionError("non-finite gradients: " + ", ".join(nonfinite_gradients[:10]))
    if tuple(parameter._version for parameter in parameters) != parameter_versions:
        raise AssertionError("parameter version counters changed; backward-only profile must not update weights")
    rss_after_backward = _rss_bytes()
    peak_after_backward = _peak_rss_bytes()

    return {
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "initialization_seconds": initialization_seconds,
        "inference_latency": inference,
        "input_tokens_per_second_at_median": (
            batch_size * sequence_length / inference["median_seconds"]
        ),
        "backward_validation_seconds": backward_seconds,
        "routing": last_routing_metrics,
        "gradient_coverage": {
            "trainable_parameter_count": len(trainable_parameters),
            "trainable_parameters_with_gradients": len(trainable_parameters) - len(trainable_gradients_missing),
            "trainable_parameters_missing_gradients": trainable_gradients_missing,
            "missing_gradients_may_be_due_to_unselected_sparse_experts": True,
        },
        "autograd_saved_tensor_bytes_sum": saved_tensor_bytes,
        "largest_autograd_saved_tensor_bytes": largest_saved_tensor_bytes,
        "parameter_count": {
            "total": total, "trainable": trainable, "frozen": frozen,
            "formula_total": formula_total, "formula_trainable": formula_trainable,
        },
        "parameter_memory_bytes": parameter_bytes,
        "trainable_parameter_memory_bytes": trainable_parameter_bytes,
        "memory_observations": {
            "rss_before_model_bytes": rss_before,
            "rss_after_initialization_bytes": rss_after_init,
            "rss_after_forward_bytes": rss_after_forward,
            "rss_after_backward_bytes": rss_after_backward,
            "peak_rss_before_model_bytes": peak_before,
            "peak_rss_after_initialization_bytes": peak_after_init,
            "peak_rss_after_forward_bytes": peak_after_forward,
            "peak_rss_after_backward_bytes": peak_after_backward,
        },
        "optimizer_created": False,
        "optimizer_steps": 0,
        "model_weights_updated": False,
        "training_performed": False,
        "note": "Peak RSS is a process high-water mark; saved-tensor bytes are an autograd activation-storage proxy, not total peak device memory.",
    }


def _worker_checkpoint() -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    config, formula_total, formula_trainable = _model_and_counts()
    start_rss = _rss_bytes()
    start_peak = _peak_rss_bytes()
    init_start = time.perf_counter()
    model = NeuroSparseModel(config).cpu().eval()
    init_seconds = time.perf_counter() - init_start
    actual_total = sum(parameter.numel() for parameter in model.parameters())
    actual_trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if (actual_total, actual_trainable) != (formula_total, formula_trainable):
        raise AssertionError("checkpoint profile module count disagrees with formula")
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    fingerprint_before = _parameter_fingerprint(model)
    with tempfile.TemporaryDirectory(prefix="ultron-foundation-profile-") as directory:
        path = Path(directory) / "foundation-inference-only.pt"
        save_start = time.perf_counter()
        saved = save_checkpoint(path, model, config, step=0)
        save_seconds = time.perf_counter() - save_start
        checkpoint_bytes = path.stat().st_size
        load_start = time.perf_counter()
        metadata = load_checkpoint(path, model, map_location="cpu", restore_rng=False)
        load_seconds = time.perf_counter() - load_start
        if metadata["config"]["tokenizer_version"] != config.tokenizer_version:
            raise AssertionError("checkpoint tokenizer version was not preserved")
        fingerprint_after = _parameter_fingerprint(model)
        if fingerprint_after != fingerprint_before:
            raise AssertionError("checkpoint round-trip changed parameter values")
        return {
            "initialization_seconds": init_seconds,
            "checkpoint_save_seconds": save_seconds,
            "checkpoint_load_seconds": load_seconds,
            "checkpoint_bytes": checkpoint_bytes,
            "parameter_memory_bytes": parameter_bytes,
            "checkpoint_sha256": saved["sha256"],
            "parameter_fingerprint_before_and_after_matches": True,
            "restored_step": metadata["step"],
            "optimizer_state_present": metadata["optimizer_state_present"],
            "memory_observations": {
                "rss_before_model_bytes": start_rss,
                "peak_rss_before_model_bytes": start_peak,
                "rss_after_checkpoint_load_bytes": _rss_bytes(),
                "peak_rss_after_checkpoint_load_bytes": _peak_rss_bytes(),
            },
            "optimizer_created": False,
            "optimizer_steps": 0,
            "model_weights_updated": False,
            "training_performed": False,
        }


def _run_worker(mode: str, batch_size: int | None, sequence_length: int | None) -> dict:
    command = [
        sys.executable, "-m", "tools.profile_foundation_model",
        "--worker-mode", mode,
        "--allow-full-size",
    ]
    if batch_size is not None:
        command += ["--batch-size", str(batch_size)]
    if sequence_length is not None:
        command += ["--sequence-length", str(sequence_length)]
    try:
        result = subprocess.run(
            command, check=True, capture_output=True, text=True, timeout=1800
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"foundation profile worker failed (exit {exc.returncode})\\n"
            f"stdout:\\n{exc.stdout}\\nstderr:\\n{exc.stderr}"
        ) from exc
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def _run_parent(args) -> dict:
    config, formula_total, formula_trainable = _model_and_counts()
    if not args.allow_full_size:
        raise SystemExit("full foundation allocation requires --allow-full-size")
    if formula_total > args.max_parameters:
        raise SystemExit(
            f"foundation total {formula_total:,} exceeds --max-parameters {args.max_parameters:,}"
        )
    if any(size not in (1, 2) for size in args.batch_sizes):
        raise SystemExit("profile batch sizes are bounded to 1 or 2")
    if any(size not in (8, 16, 32) for size in args.sequence_lengths):
        raise SystemExit("profile sequence lengths are bounded to 8, 16, or 32")
    cases = [
        _run_worker("case", batch, sequence)
        for batch in args.batch_sizes
        for sequence in args.sequence_lengths
    ]
    checkpoint = _run_worker("checkpoint", None, None)
    return {
        "schema_version": 1,
        "profile": "ULTRON foundation 60M+ non-training resource profile",
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpu_model": platform.processor() or "unknown",
            "logical_cpu_count": os.cpu_count(),
            "torch_cpu_threads": 1,
            "device": "CPU",
        },
        "configuration": config.to_dict(),
        "parameter_count": {
            "formula_total": formula_total,
            "formula_trainable": formula_trainable,
            "formula_frozen": formula_total - formula_trainable,
            "minimum_trainable": 60_000_000,
        },
        "fp32_memory_estimates": {
            "weights_bytes": formula_total * 4,
            "trainable_gradient_bytes": formula_trainable * 4,
            "two_adamw_moment_bytes": formula_trainable * 8,
            "persistent_weights_gradients_and_moments_bytes": formula_total * 4 + formula_trainable * 12,
            "optimizer_state_is_estimated_not_allocated": True,
        },
        "case_profiles": cases,
        "checkpoint_profile": checkpoint,
        "safety": {
            "model_random_initialized": True,
            "synthetic_token_ids_only": True,
            "dataset_used": False,
            "optimizer_created": False,
            "optimizer_steps": 0,
            "model_weights_updated": False,
            "training_performed": False,
            "remote_training_started": False,
        },
        "limitations": [
            "Measurements are for the GitHub-hosted CPU runner, not the owner's iPad or a training target.",
            "No trained checkpoint or mathematical quality evaluation exists.",
            "Process RSS high-water marks include Python/PyTorch runtime and are not per-module memory measurements.",
            "The backward pass validates gradients but does not create an optimizer or update parameters.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-full-size", action="store_true")
    parser.add_argument("--max-parameters", type=int, default=DEFAULT_MAX_PARAMETERS)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--sequence-lengths", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--worker-mode", choices=("case", "checkpoint"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--sequence-length", type=int)
    args = parser.parse_args()

    if args.worker_mode in ("case", "checkpoint") and not args.allow_full_size:
        raise SystemExit("full foundation worker allocation requires --allow-full-size")
    if args.worker_mode == "case":
        if args.batch_size not in (1, 2) or args.sequence_length not in (8, 16, 32):
            raise SystemExit("worker case requires bounded batch/sequence arguments")
        result = _worker_case(args.batch_size, args.sequence_length)
        print(json.dumps(result, sort_keys=True))
        return 0
    if args.worker_mode == "checkpoint":
        result = _worker_checkpoint()
        print(json.dumps(result, sort_keys=True))
        return 0
    if args.output is None:
        raise SystemExit("--output is required for the parent profile")
    if isinstance(args.max_parameters, bool) or args.max_parameters <= 0:
        raise SystemExit("--max-parameters must be positive")
    report = _run_parent(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "parameter_count": report["parameter_count"],
        "cases": [
            {
                "batch_size": item["batch_size"],
                "sequence_length": item["sequence_length"],
                "median_inference_seconds": item["inference_latency"]["median_seconds"],
                "input_tokens_per_second": item["input_tokens_per_second_at_median"],
                "backward_validation_seconds": item["backward_validation_seconds"],
                "peak_rss_after_backward_bytes": item["memory_observations"]["peak_rss_after_backward_bytes"],
            }
            for item in report["case_profiles"]
        ],
        "checkpoint_bytes": report["checkpoint_profile"]["checkpoint_bytes"],
        "training_performed": False,
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
